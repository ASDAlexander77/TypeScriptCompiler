// Variable declaration/binding and identifier resolution methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"

#include <unordered_set>

namespace typescript
{
namespace mlirgen
{

    // Whether a function in `initializer` (a method, accessor, arrow or function expression) reads the name
    // `name` (`{ m() { return c.v; } }` of `const c: I = ...`). A property's own name (`o.c`, `{ c: 1 }`) is not
    // a read of it, and neither is a function that declares the name itself (a parameter, a local, its own name:
    // `xs.map(v => v + 1)` of `const v`), which reads its own.
    static bool functionInInitializerReadsName(Node initializer, const std::string &name)
    {
        auto found = false;
        auto functionDepth = 0;

        auto isName = [&](Node node) {
            return node == SyntaxKind::Identifier && MLIRHelper::getName(node.as<Identifier>()) == name;
        };

        // whether the function declares the name: a parameter, its own name, or a declaration anywhere in it
        // (a nested one too: telling the scopes apart is not worth it, the variable is then declared as before)
        auto declaresName = [&](Node functionNode) {
            auto declares = false;
            ts::FuncT<> visitDecl;
            ts::ArrayFuncT<> visitDeclArray;
            visitDecl = [&](Node node) -> Node {
                if (declares || !node)
                {
                    return undefined;
                }

                switch ((SyntaxKind)node)
                {
                case SyntaxKind::Parameter:
                    declares = declares || isName(node.as<ParameterDeclaration>()->name);
                    break;
                case SyntaxKind::VariableDeclaration:
                    declares = declares || isName(node.as<VariableDeclaration>()->name);
                    break;
                case SyntaxKind::BindingElement:
                    declares = declares || isName(node.as<BindingElement>()->name);
                    break;
                case SyntaxKind::FunctionDeclaration:
                case SyntaxKind::FunctionExpression:
                case SyntaxKind::ClassDeclaration:
                case SyntaxKind::ClassExpression:
                    declares = declares || isName(node.as<NamedDeclaration>()->name);
                    break;
                default:
                    break;
                }

                ts::forEachChild(node, visitDecl, visitDeclArray);
                return undefined;
            };
            visitDeclArray = [&](NodeArray<Node> array) -> Node {
                for (auto node : array)
                {
                    visitDecl(node);
                }

                return undefined;
            };

            visitDecl(functionNode);
            return declares;
        };

        ts::FuncT<> visitNode;
        ts::ArrayFuncT<> visitArray;

        visitNode = [&](Node node) -> Node {
            if (found || !node)
            {
                return undefined;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Identifier:
                if (functionDepth > 0 && isName(node))
                {
                    found = true;
                }

                return undefined;
            case SyntaxKind::PropertyAccessExpression:
                return visitNode(node.as<PropertyAccessExpression>()->expression);
            case SyntaxKind::PropertyAssignment:
                return visitNode(node.as<PropertyAssignment>()->initializer);
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
                if (declaresName(node))
                {
                    return undefined;
                }

                // what the function reads: its parameters' defaults and its body, not its own name
                functionDepth++;
                for (auto param : node.as<FunctionLikeDeclarationBase>()->parameters)
                {
                    visitNode(param->initializer);
                }

                visitNode(node.as<FunctionLikeDeclarationBase>()->body);
                functionDepth--;
                return undefined;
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
        return found;
    }

    // `[a, ...rest] = src`: rest is a new array holding src[index..] (#477) - built as
    //   let .rest_n = .rest_src.length - index; if (.rest_n < 0) .rest_n = 0;
    //   .rest = new array(.rest_n); for (let .rest_i = 0; .rest_i < .rest_n; ++.rest_i) .rest[.rest_i] = .rest_src[.rest_i + index];
    // the elements are written into the new array in place, so no second variable holds the same storage
    // (`first`: values the array begins with, before the slice)
    ValueOrLogicalResult MLIRGenImpl::mlirGenArrayRestCopy(mlir::Location location, mlir_ts::ArrayType arrayType, mlir::Value source,
                                                  int64_t index, const GenContext &genContext, mlir::ArrayRef<mlir::Value> first)
    {
        SymbolTableScopeT varScope(symbolTable);

        // (its elements may be of another type, which the loop below converts, #2751)
        auto srcVarDecl = std::make_shared<VariableDeclarationDOM>(".rest_src", source.getType(), location);
        DECLARE(srcVarDecl, source);

        NodeFactory nf(NodeFactoryFlags::None);
        auto _src = nf.createIdentifier(S(".rest_src"));
        auto _dst = nf.createIdentifier(S(".rest"));
        auto _n = nf.createIdentifier(S(".rest_n"));
        auto _i = nf.createIdentifier(S(".rest_i"));
        auto _index = [&]() { return nf.createNumericLiteral(stows(std::to_string(index))); };
        auto _zero = [&]() { return nf.createNumericLiteral(S("0")); };

        // let .rest_n = .rest_src.length - index; if (.rest_n < 0) .rest_n = 0;
        NodeArray<VariableDeclaration> countDeclarations;
        countDeclarations.push_back(nf.createVariableDeclaration(
            _n, undefined, undefined,
            nf.createBinaryExpression(nf.createPropertyAccessExpression(_src, nf.createIdentifier(S(LENGTH_FIELD_NAME))),
                                      nf.createToken(SyntaxKind::MinusToken), _index())));
        if (mlir::failed(mlirGen(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(countDeclarations, NodeFlags::Let)), genContext)))
        {
            return mlir::failure();
        }

        auto clamp = nf.createIfStatement(
            nf.createBinaryExpression(_n, nf.createToken(SyntaxKind::LessThanToken), _zero()),
            nf.createExpressionStatement(nf.createBinaryExpression(_n, nf.createToken(SyntaxKind::EqualsToken), _zero())), undefined);
        if (mlir::failed(mlirGen(clamp, genContext)))
        {
            return mlir::failure();
        }

        auto count = resolveIdentifier(location, ".rest_n", genContext);
        auto countAsIndex = cast(location, builder.getIndexType(), count, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(countAsIndex)

        mlir::Value size = countAsIndex;
        if (!first.empty())
        {
            auto firstCount = builder.create<mlir_ts::ConstantOp>(location, builder.getIndexType(), builder.getIndexAttr((int64_t)first.size()));
            size = builder.create<mlir_ts::ArithmeticBinaryOp>(location, builder.getIndexType(),
                                                               builder.getI32IntegerAttr((int)SyntaxKind::PlusToken), size, firstCount);
        }

        auto newArray = builder.create<mlir_ts::NewArrayOp>(location, arrayType, size);
        auto dstVarDecl = std::make_shared<VariableDeclarationDOM>(".rest", arrayType, location);
        DECLARE(dstVarDecl, newArray);

        for (auto [position, value] : llvm::enumerate(first))
        {
            auto name = ".rest_first" + std::to_string(position);
            auto firstVarDecl = std::make_shared<VariableDeclarationDOM>(name, value.getType(), location);
            DECLARE(firstVarDecl, value);
            auto store = nf.createExpressionStatement(nf.createBinaryExpression(
                nf.createElementAccessExpression(_dst, nf.createNumericLiteral(stows(std::to_string(position)))),
                nf.createToken(SyntaxKind::EqualsToken), nf.createIdentifier(stows(name))));
            if (mlir::failed(mlirGen(store, genContext)))
            {
                return mlir::failure();
            }
        }

        // for (let .rest_i = 0; .rest_i < .rest_n; ++.rest_i) .rest[.rest_i] = .rest_src[.rest_i + index];
        NodeArray<VariableDeclaration> declarations;
        declarations.push_back(nf.createVariableDeclaration(_i, undefined, undefined, _zero()));
        auto initVars = nf.createVariableDeclarationList(declarations, NodeFlags::Let);
        auto cond = nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::LessThanToken), _n);
        auto incr = nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::PlusPlusToken), _i);
        auto assign = nf.createExpressionStatement(nf.createBinaryExpression(
            nf.createElementAccessExpression(_dst, first.empty()
                ? _i.as<Expression>()
                : nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::PlusToken),
                                            nf.createNumericLiteral(stows(std::to_string(first.size())))).as<Expression>()),
            nf.createToken(SyntaxKind::EqualsToken),
            nf.createElementAccessExpression(_src, nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::PlusToken), _index()))));

        if (mlir::failed(mlirGen(nf.createForStatement(initVars, cond, incr, assign), genContext)))
        {
            return mlir::failure();
        }

        return V(newArray);
    }

    ValueOrLogicalResult MLIRGenImpl::registerVariableInThisContext(mlir::Location location, StringRef name, mlir::Type type,
                                                       const GenContext &genContext)
    {
        if (genContext.passResult)
        {

            // create new type with added field
            genContext.passResult->extraFieldsInThisContext.push_back(
                {MLIRHelper::TupleFieldName(name, builder.getContext()), type, false, mlir_ts::AccessLevel::Public});
            return mlir::Value();
        }

        // resolve object property

        NodeFactory nf(NodeFactoryFlags::None);
        // load this.<var name>
        auto _this = nf.createToken(SyntaxKind::ThisKeyword);
        auto _name = nf.createIdentifier(stows(std::string(name)));
        auto _this_name = nf.createPropertyAccessExpression(_this, _name);

        auto result = mlirGen(_this_name, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto thisVarValue = V(result);

        assert(thisVarValue);

        MLIRCodeLogic mcl(builder, compileOptions);
        auto thisVarValueRef = mcl.GetReferenceFromValue(location, thisVarValue);

        assert(thisVarValueRef);

        return V(thisVarValueRef);
    }

    // a module's variable that a function may assign: one of this file, or any of another program
    void MLIRGenImpl::noteAssignedByCalls(VariableDeclarationDOM::TypePtr variable, const VariableDeclarationInfo &info)
    {
        variable->setAssignedByCalls(variable->getReadWriteAccess()
                                     && (info.isExternal || info.isImport || !sourceFile || namesAssignedByFunctions().contains(info.variableName)));
    }

    // a module's `const` no other module reads, stored once (writtenOnceGlobals). Not a block's, which is a global in the
    // discovery pass only, and not a `using`, released at its scope's end
    void MLIRGenImpl::noteWrittenOnce(const VariableDeclarationInfo &info, const GenContext &genContext)
    {
        if (info.varClass.declaredConst && !info.isExport && !info.isImport && !info.isExternal
            && !info.varClass.isUsing && !genContext.parentBlockContext)
        {
            writtenOnceGlobals.insert(info.fullName);
        }
        else
        {
            writtenOnceGlobals.erase(info.fullName);
        }
    }

    mlir::LogicalResult MLIRGenImpl::registerVariableDeclaration(mlir::Location location, VariableDeclarationDOM::TypePtr variableDeclaration, struct VariableDeclarationInfo &variableDeclarationInfo, bool showWarnings, const GenContext &genContext)
    {
        if (variableDeclarationInfo.deleted)
        {
            return mlir::success();
        }

        if (!variableDeclarationInfo.isGlobal)
        {
            if (mlir::failed(declare(
                location, 
                variableDeclaration, 
                variableDeclarationInfo.storage 
                    ? variableDeclarationInfo.storage 
                    : variableDeclarationInfo.initial, 
                genContext, 
                showWarnings)))
            {
                return mlir::failure();
            }

            if (this->compileOptions.generateDebugInfo 
                && variableDeclarationInfo.initial 
                && !variableDeclarationInfo.storage
                && !isa<mlir_ts::NeverType>(variableDeclarationInfo.initial.getType())
                && !mth.isGenericType(variableDeclarationInfo.initial.getType())
                && !mth.isAnyFunctionType(variableDeclarationInfo.initial.getType())
                // a name of a class, an interface, a namespace or a type (`const k = Box<number>`) has no run-time
                // value to show: its reference has nothing to lower to (TSLANG 171, --di)
                && !variableDeclarationInfo.initial.getDefiningOp<mlir_ts::ClassRefOp>()
                && !variableDeclarationInfo.initial.getDefiningOp<mlir_ts::InterfaceRefOp>()
                && !variableDeclarationInfo.initial.getDefiningOp<mlir_ts::NamespaceRefOp>()
                && !variableDeclarationInfo.initial.getDefiningOp<mlir_ts::TypeRefOp>())
            {
                // to show const values
                MLIRDebugInfoHelper mti(builder, debugScope);
                auto namedLoc = mti.combineWithCurrentScopeAndName(location, variableDeclarationInfo.variableName);
                builder.create<mlir_ts::DebugVariableOp>(namedLoc, variableDeclarationInfo.initial);
            }
        }
        else if (noteAssignedByCalls(variableDeclaration, variableDeclarationInfo),
                 noteWrittenOnce(variableDeclarationInfo, genContext); variableDeclarationInfo.isFullName)
        {
            fullNameGlobalsMap.insert(variableDeclarationInfo.fullName, variableDeclaration);
            if (auto *unit = recordingImportUnit())
            {
                unit->globals.push_back({importKeySaver.save(variableDeclarationInfo.fullName), variableDeclaration});
            }
        }
        else if (genContext.moduleDiscovery)
        {
            // The discovery of a module runs the blocks of its code with no function around them, so a block's `let`
            // is a name of the namespace here: the next block's `let` of that name is the one its code reads. The
            // first one was kept, and `{ let t = as; ... } { let t = bs; const { title } = t[0]; }` read `title` of
            // an A (GitHub #1202: two `for (const { ... } of ...)` loops of the module, which declare `.a` each).
            // Generated, they are locals of the module's entry function.
            // (one of a block, `{ let q = 1; }`, is marked: generated, the name after the block is no global the
            // module defines - its use read a global never made, an LLVM error instead of "can't resolve name", #1924)
            if ((genContext.parentBlockContext || genContext.declaringCatchVariable)
                && variableDeclarationInfo.varClass.isOfBlock())
            {
                variableDeclaration->setModuleBlockLocal();

                // (`const run = <T>(x: T) => x`: a call of it is made for its types, so the name is the function itself)
                auto initial = variableDeclarationInfo.isConst ? variableDeclarationInfo.initial : mlir::Value();
                while (auto castOp = initial ? initial.getDefiningOp<mlir_ts::CastOp>() : mlir_ts::CastOp())
                {
                    initial = castOp.getIn();
                }

                if (auto symbolRefOp = initial ? initial.getDefiningOp<mlir_ts::SymbolRefOp>() : mlir_ts::SymbolRefOp();
                    symbolRefOp && symbolRefOp->hasAttr(GENERIC_ATTR_NAME))
                {
                    variableDeclaration->genericFunctionSymbol = symbolRefOp.getIdentifier().str();
                }
            }

            // (a file's variable of the name is itself again after the block: the functions read it, #2760)
            if (discoveryScopes > 0 && variableDeclarationInfo.varClass.isOfBlock())
            {
                auto &globals = getGlobalsMap();
                auto shadowed = globals.find(variableDeclarationInfo.variableName);
                shadowedInDiscovery.push_back({&globals, StringRef(variableDeclarationInfo.variableName).str(),
                                               shadowed != globals.end() ? shadowed->getValue() : VariableDeclarationDOM::TypePtr()});
            }

            getGlobalsMap().insert_or_assign(variableDeclarationInfo.variableName, variableDeclaration);
        }
        else
        {
            // (a global of the name over a block's local the discovery left - `const b = a; ... for (const b of arr)`)
            auto existing = getGlobalsMap().find(variableDeclarationInfo.variableName);
            if (existing != getGlobalsMap().end() && existing->getValue()->getModuleBlockLocal())
            {
                getGlobalsMap().insert_or_assign(variableDeclarationInfo.variableName, variableDeclaration);
            }
            else
            {
                getGlobalsMap().insert({variableDeclarationInfo.variableName, variableDeclaration});
            }
        }

        return mlir::success();
    }

    // A local that holds a heap reference becomes an owner of it: it takes a reference here and
    // gives it back at every exit from its scope (mlirGenReleaseOwned). Stated unconditionally
    // - `ts.RetainSlot`/`ts.ReleaseSlot` erase whole under a collector, so a collected build
    // sees no trace of this and cannot be broken by where the pair lands.
    //
    // The pair is balanced by construction, which is the property that makes this safe to add
    // before anything consumes a count: the reference an allocation is born with is never given
    // up here, so no release can outnumber its retains. It leaks rather than over-releases -
    // and under `-mm=rc` the collector is still what reclaims, so the leak is inert.
    //
    // Deliberately excluded, each because the frame borrows the reference rather than owning
    // it, and releasing one would drop a count nobody took:
    //  - globals, which outlive every scope;
    //  - parameters, owned by the caller - only variable declarations reach this;
    //  - captured variables held in the `this` context, whose slot belongs to the context;
    //  - const bindings with no storage, which have no slot to release from;
    //  - declarations with no initializer, whose slot holds nothing yet. A catch variable is
    //    the one that matters: it is declared here but written by the landing pad, so
    //    retaining at the declaration would read an uninitialized slot as a live reference.
    //    Consequently a `let s: string;` assigned later never becomes an owner - the
    //    assignment path below only fires on a slot this marked, so that stays balanced;
    //
    // A local declared in a catch or finally clause is owned like any other. It was not, while a
    // call inside an exception funclet was fragile (`catch (e: int) { new Res(); throw 2; }`
    // crashed, since fixed); a borrowing local there read freed memory under rc once its source
    // was given a new value (a fuzzer find, seed 920443).
    //
    // The test itself is localTakesOwnership, shared with the hoisting decision in
    // createLocalVariable so the two cannot disagree about which declarations these are.
    //
    // An excluded declaration is not finished with, though: it may still be captured, and a
    // captured variable's *cell* is the scope's to give back whoever owns the value in it. That
    // is trackPossibleCell below, and it is a different question with a different answer.
    void MLIRGenImpl::takeOwnershipOfLocal(mlir::Location location, struct VariableDeclarationInfo &variableDeclarationInfo,
                                           const GenContext &genContext)
    {
        if (!variableDeclarationInfo.storage || !localTakesOwnership(location, variableDeclarationInfo, genContext))
        {
            trackPossibleCell(variableDeclarationInfo, genContext);
            return;
        }

        auto varOp = variableDeclarationInfo.storage.getDefiningOp<mlir_ts::VariableOp>();
        if (!varOp)
        {
            return;
        }

        varOp->setAttr(OWNED_LOCAL_ATTR_NAME, builder.getUnitAttr());

        // When the initializer already carries a reference for its receiver - `let x = new C()`,
        // whose instance arrives owned (OWNED_RESULT_ATTR_NAME) - taking another would put
        // the slot one owner above the truth and nothing would ever be freed. Consume that
        // reference instead: no retain here, and the scope-exit release is what gives it back.
        // The pair stays balanced, so this cannot over-release; it is only the retain that moves.
        //
        // The attribute is what tells the verifier the release still has a partner, since there
        // is no `ts.RetainSlot` left to pair it with.
        if (producesOwnedReference(variableDeclarationInfo.initial))
        {
            varOp->setAttr(OWNED_LOCAL_CONSUMED_ATTR_NAME, builder.getUnitAttr());
            consumeOwnedReference(variableDeclarationInfo.initial);
        }
        else
        {
            builder.create<mlir_ts::RetainSlotOp>(location, variableDeclarationInfo.storage);
        }

        genContext.ownedVars->push_back(variableDeclarationInfo.storage);
        stampListed(variableDeclarationInfo.storage);
    }

    // A local that owns nothing still has to be listed, because it may yet become a cell.
    //
    // Whether a variable is captured is not known here: the closure that captures it is written
    // after the declaration, and marks the storage when it is generated. Scope exit is generated
    // after both, so that is where the question can be answered - all this does is make sure the
    // slot is there to be asked about. Nothing is emitted for one that never becomes a cell.
    //
    // One exclusion, about where the release would land rather than about the variable: a
    // declaration directly inside a try body has its release repeated in the cleanup region,
    // which cannot see storage declared in the body. One a closure names was hoisted in front of
    // the TryOp (isHoistedInFrontOfTry); one that was not never becomes a cell.
    void MLIRGenImpl::trackPossibleCell(struct VariableDeclarationInfo &variableDeclarationInfo,
                                        const GenContext &genContext)
    {
        if (genContext.ownedVars == nullptr ||
            (!variableDeclarationInfo.allocateOutsideOfOperation && isInHoistingTryBody(genContext)) ||
            variableDeclarationInfo.isGlobal || variableDeclarationInfo.deleted ||
            variableDeclarationInfo.allocateInContextThis)
        {
            return;
        }

        if (!variableDeclarationInfo.storage || !variableDeclarationInfo.storage.getDefiningOp<mlir_ts::VariableOp>())
        {
            return;
        }

        genContext.ownedVars->push_back(variableDeclarationInfo.storage);
        stampListed(variableDeclarationInfo.storage);
    }

    mlir::Type MLIRGenImpl::registerVariable(mlir::Location location, StringRef name, bool isFullName, VariableClass varClass,
                                TypeValueInitFuncType func, const GenContext &genContext, bool showWarnings, bool forceLocalVar)
    {
        struct VariableDeclarationInfo variableDeclarationInfo(
            compileOptions, func, [this](StringRef name) { return getGlobalsFullNamespaceName(name); });
        variableDeclarationInfo.classRefused = &anySharedElementsRefused;
        variableDeclarationInfo.writesThroughName = [&](StringRef constName) {
            return writesThroughConst(genContext.funcOp ? Node(genContext.functionBody) : Node(), constName);
        };

        variableDeclarationInfo.detectFlags(isFullName, varClass, forceLocalVar, genContext);
        variableDeclarationInfo.setName(name);
        if (variableDeclarationInfo.isGlobal && !isFullName && !variableDeclarationInfo.isExternal && isShadowingVariable(name))
        {
            variableDeclarationInfo.fullName = StringRef((".u." + name).str()).copy(stringAllocator);
        }

        if (declarationMode)
            variableDeclarationInfo.setExternal(true);

        if (!variableDeclarationInfo.isGlobal)
        {
            if (variableDeclarationInfo.isConst) {
                if (mlir::failed(variableDeclarationInfo.processConstRef(location, builder, genContext)))
                    return mlir::Type();

                // the closure is read by its name from here on (fewerParametersThunk)
                if (auto boundOp = variableDeclarationInfo.initial
                        ? variableDeclarationInfo.initial.getDefiningOp<mlir_ts::CreateBoundFunctionOp>() : mlir_ts::CreateBoundFunctionOp())
                {
                    boundOp->setAttr(NAMED_CLOSURE_ATTR_NAME, builder.getUnitAttr());
                }

                // finding what a function captures (passResult), a captured name reads the outer function's value
                // itself: a const of it folded to that value would be taken for an outer variable of its own name
                // (`() => { const b = a; use(b); }` captured a `b` the outer function has none of: "can't resolve
                // name: b"). It gets storage there, as a `let`; the function made for real reads its captures
                // inside, and folds as before.
                if (!variableDeclarationInfo.needsIdentityStorage && genContext.passResult && genContext.funcOp
                    && genContext.funcOp != tempFuncOp && variableDeclarationInfo.initial
                    && !(variableDeclarationInfo.varClass == VariableType::ConstRef))
                {
                    auto initialRegion = variableDeclarationInfo.initial.getParentRegion();
                    mlir_ts::FuncOp contextFuncOp = genContext.funcOp;
                    auto funcRegion = contextFuncOp.getCallableRegion();
                    if (initialRegion && funcRegion && !funcRegion->isAncestor(initialRegion))
                    {
                        variableDeclarationInfo.needsIdentityStorage = true;
                    }
                }

                // a const binding that turns out to need identity storage (see
                // processConstRef / hasBoundMethodField) falls through to the same
                // real-storage path as `let` instead of staying a bare SSA value.
                if (variableDeclarationInfo.needsIdentityStorage
                    && mlir::failed(createLocalVariable(location, variableDeclarationInfo, genContext)))
                    return mlir::Type();

                // Folded: from here the name *is* this value, so a receiver meeting it later
                // cannot know whether it is the last mention - see OWNED_RESULT_NAMED_ATTR_NAME.
                // A ConstRef's initial is a reference to storage and owns nothing of its own.
                if (!variableDeclarationInfo.needsIdentityStorage && compileOptions.tracksOwnership()
                    && variableDeclarationInfo.initial
                    && mth.ownsHeapMemory(location, variableDeclarationInfo.initial.getType()))
                {
                    if (auto *definingOp = variableDeclarationInfo.initial.getDefiningOp())
                    {
                        definingOp->setAttr(OWNED_RESULT_NAMED_ATTR_NAME, builder.getUnitAttr());
                    }
                }
            } else if (mlir::failed(createLocalVariable(location, variableDeclarationInfo, genContext)))
                return mlir::Type();
        }
        else
        {
            variableDeclarationInfo.isSpecialization = genContext.specialization;
            if (mlir::failed(createGlobalVariable(location, variableDeclarationInfo, genContext))) {
                // Not left half made: a class's members are made again until each is, and a static field calling a method
                // not made yet had two globals, the first with no value - "block with no terminator" for a generic
                // class met first by the real pass (#2656). (A dry run erases what it made itself.)
                if (auto globalOp = variableDeclarationInfo.globalOp; globalOp && !(genContext.dummyRun && genContext.cleanUpOps))
                {
                    forgetLastGlobalOf(globalOp->getParentOp());
                    forgetModuleSymbol(globalOp);
                    eraseGeneratedFunction(globalOp);
                    variableDeclarationInfo.globalOp = mlir_ts::GlobalOp();
                }

                return mlir::Type();
            }

            if (mlir::succeeded(isGlobalConstLambda(location, variableDeclarationInfo, genContext)))
            {
                forgetLastGlobalOf(variableDeclarationInfo.globalOp->getParentOp());
                forgetModuleSymbol(variableDeclarationInfo.globalOp);
                variableDeclarationInfo.globalOp->erase();
                variableDeclarationInfo.deleted = true;
            }
        }

        if (!variableDeclarationInfo.type)
        {
            emitError(location) << TSLANG_CODE(20745) << "type of variable '" << variableDeclarationInfo.variableName << "' is not valid";
            return variableDeclarationInfo.type;
        }

        // A method of a number, string or other primitive (`n.toFixed`, `let { toFixed } = 1`) is a call on its
        // value; only a local `const` names it (the name is the method with its value). Stored, the call through
        // the variable was dropped (a local) or failed in the lowering ("failed to legalize operation
        // 'ts.CreateExtensionFunction'", a module variable).
        if (isa<mlir_ts::ExtensionFunctionType>(variableDeclarationInfo.type)
            && (variableDeclarationInfo.isGlobal || !variableDeclarationInfo.isConst
                || variableDeclarationInfo.needsIdentityStorage))
        {
            emitError(location) << TSLANG_CODE(20746) << "a method of a primitive value can't be stored in '"
                                << variableDeclarationInfo.variableName
                                << "'; call it, keep it in a local 'const', or wrap it in an arrow function";
            return mlir::Type();
        }

        // A namespace is no run-time value (TSLANG 107): `var v = M` failed in the lowering ("failed to legalize
        // operation 'ts.NamespaceRef'"). A local `const` is a name for it, as an import alias is.
        if (isa<mlir_ts::NamespaceType>(variableDeclarationInfo.type)
            && variableDeclarationInfo.typeProvided != TypeProvided::Yes
            && (variableDeclarationInfo.isGlobal || !variableDeclarationInfo.isConst
                || variableDeclarationInfo.needsIdentityStorage))
        {
            emitError(location) << TSLANG_CODE(20747) << "a namespace is not a value and can't be stored in '"
                                << variableDeclarationInfo.variableName << "'; use 'import "
                                << variableDeclarationInfo.variableName << " = <namespace>' for another name of it";
            return mlir::Type();
        }

        if (variableDeclarationInfo.startsAtDefault && !variableDeclarationInfo.deleted && variableDeclarationInfo.storage)
        {
            if (auto varOp = variableDeclarationInfo.storage.getDefiningOp<mlir_ts::VariableOp>())
            {
                varOp->setAttr(UNINITIALIZED_LET_ATTR_NAME, builder.getUnitAttr());
            }
        }

        //LLVM_DEBUG(variableDeclarationInfo.printDebugInfo(););

        takeOwnershipOfLocal(location, variableDeclarationInfo, genContext);

        // A `using` is armed after its store: an exception thrown in the initializer - out of the constructor, most of
        // all - has to reach a cleanup that disposes nothing. And after its reference is taken: a move is told by the
        // two together (slotDeclarationStore, `using r = make()` was "a value takes a second reference", #2908)
        if (variableDeclarationInfo.disposeGuard && variableDeclarationInfo.initial)
        {
            auto live = builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(true));
            builder.create<mlir_ts::StoreOp>(location, live, variableDeclarationInfo.disposeGuard);
        }

        auto varDecl = variableDeclarationInfo.createVariableDeclaration(location, genContext);

        // A generator's variable is one field for all turns of a loop, and the closures made in the loop borrowed that field:
        // each saw the last turn's value (`for (const x of a) fs.push(() => x)`, #2682). One that nothing changes once it is
        // made is copied into the closure instead, and one that is assigned is in a box the closure takes (#2688).
        if (varDecl->getGeneratorField() && varDecl->getCaptureByReference() && !variableDeclarationInfo.needsIdentityStorage
            && (varDecl->getBoxType()
                || generatorCaptureOf(location, varDecl->getType(), variableDeclarationInfo.variableName, genContext) == GeneratorCapture::Value))
        {
            varDecl->setCaptureByValue();
        }
        varDecl->functionName = declaredConstFunction.name;
        varDecl->functionLength = declaredConstFunction.length;
        varDecl->rejectedPromise = !declaredRejectedPromise.empty() && declaredRejectedPromise == variableDeclarationInfo.variableName;
        varDecl->holdsTypeOf = !declaredTypeOf.empty() && declaredTypeOf == variableDeclarationInfo.variableName;
        if (variableDeclarationInfo.inferredFromIntegerLiteral)
        {
            varDecl->integerPlaces.push_back({std::string(),
                                              declaredPlacesKey.first == variableDeclarationInfo.variableName ? declaredPlacesKey.second : std::string(),
                                              std::string()});
        }
        else if (declaredIntegerPlaces.first == variableDeclarationInfo.variableName)
        {
            varDecl->integerPlaces = declaredIntegerPlaces.second;
        }

        if (genContext.usingVars != nullptr && varDecl->getUsing())
        {
            varDecl->setDisposeGuard(variableDeclarationInfo.disposeGuard);
            genContext.usingVars->push_back(varDecl);
        }

        registerVariableDeclaration(location, varDecl, variableDeclarationInfo, showWarnings, genContext);
        return varDecl->getType();
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenUnionTupleElement(mlir::Location location, mlir::Value unionValue,
                                                                              int index, const GenContext &genContext)
    {
        auto unionType = dyn_cast<mlir_ts::UnionType>(unionValue.getType());
        auto isTuple = [](mlir::Type type) { return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type); };
        mlir::Type baseType;
        if (!unionType || !llvm::any_of(unionType.getTypes(), isTuple) || !mth.isUnionTypeNeedsTag(location, unionType, baseType))
        {
            return std::nullopt;
        }

        // the members, an empty literal's (`pair || []`) last: its tag doesn't tell it, and it is what is left
        SmallVector<mlir::Type> members;
        mlir::Type emptyArray;
        llvm::SmallDenseSet<uint32_t> ids;
        for (auto member : unionType.getTypes())
        {
            if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(member); constArrayType && constArrayType.getSize() == 0 && !emptyArray)
            {
                emptyArray = member;
                continue;
            }

            auto id = TypeOfOpHelper::layoutIdOf(TypeOfOpHelper::typeOfBaseType(member));
            if (!(isTuple(member) || isa<mlir_ts::ArrayType>(member)) || !id || !ids.insert(id).second)
            {
                return std::nullopt;
            }

            // (an object has no length)
            if (index == UNION_TUPLE_LENGTH && isTuple(member) && !isTupleOfElements(member))
            {
                return std::nullopt;
            }

            members.push_back(member);
        }

        if (emptyArray)
        {
            members.push_back(emptyArray);
        }

        auto readsLength = index == UNION_TUPLE_LENGTH;

        // (an element past the end of a tuple is undefined, and an array may be shorter)
        SmallVector<mlir::Type> elementTypes;
        auto mayBeUndefined = false;
        for (auto member : members)
        {
            if (readsLength || member == emptyArray)
            {
                mayBeUndefined = !readsLength;
                continue;
            }

            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(member))
            {
                elementTypes.push_back(arrayType.getElementType());
                mayBeUndefined = true;
                continue;
            }

            SmallVector<mlir_ts::FieldInfo> fields;
            if (mlir::failed(mth.getFields(member, fields)))
            {
                return std::nullopt;
            }

            if (index < (int)fields.size())
            {
                elementTypes.push_back(mth.wideStorageType(fields[index].type));
            }
            else
            {
                mayBeUndefined = true;
            }
        }

        if (readsLength)
        {
            elementTypes.push_back(getNumberType());
        }
        else if (elementTypes.empty())
        {
            return ValueOrLogicalResult(V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType())));
        }

        mlir::Type resultType = elementTypes.front();
        for (auto type : llvm::ArrayRef<mlir::Type>(elementTypes).drop_front())
        {
            resultType = getUnionType(location, resultType, type);
        }

        resultType = mayBeUndefined && !isa<mlir_ts::OptionalType>(resultType) ? getOptionalType(resultType) : resultType;

        auto undefinedResult = [&]() -> ValueOrLogicalResult {
            return cast(location, resultType, builder.create<mlir_ts::UndefOp>(location, getUndefinedType()), genContext);
        };
        auto elementOf = [&](mlir::Type member) -> ValueOrLogicalResult {
            auto lengthOf = [&](size_t length) -> ValueOrLogicalResult {
                return V(builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(length)));
            };
            if (member == emptyArray)
            {
                return readsLength ? lengthOf(0) : undefinedResult();
            }

            if (readsLength && isTuple(member))
            {
                SmallVector<mlir_ts::FieldInfo> fields;
                return mlir::failed(mth.getFields(member, fields)) ? ValueOrLogicalResult(mlir::failure()) : lengthOf(fields.size());
            }

            auto value = builder.create<mlir_ts::GetValueFromUnionOp>(location, member, unionValue);
            if (isa<mlir_ts::ArrayType>(member))
            {
                auto length = builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), value);
                if (readsLength)
                {
                    return cast(location, resultType, length, genContext);
                }

                auto indexValue = builder.create<mlir_ts::ConstantOp>(location, mth.getIndexType(), mth.getIndexAttrValue(index));
                auto inBounds = builder.create<mlir_ts::LogicalBinaryOp>(
                    location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::GreaterThanToken), length, indexValue);
                return conditionalValue(location, inBounds,
                    [&]() -> ValueOrLogicalResult {
                        auto elementType = mlir::cast<mlir_ts::ArrayType>(member).getElementType();
                        auto constIndex = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), builder.getI32IntegerAttr(index));
                        auto elementRef = builder.create<mlir_ts::ElementRefOp>(location, mlir_ts::RefType::get(elementType), value, constIndex);
                        return cast(location, resultType, builder.create<mlir_ts::LoadOp>(location, elementType, elementRef), genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult { return undefinedResult(); });
            }

            SmallVector<mlir_ts::FieldInfo> fields;
            if (mlir::failed(mth.getFields(member, fields)) || index >= (int)fields.size())
            {
                return undefinedResult();
            }

            MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, value, builder.getI32IntegerAttr(index));
            auto tupleType = dyn_cast<mlir_ts::TupleType>(member);
            auto element = tupleType ? cl.Tuple(tupleType, true) : cl.Tuple(mlir::cast<mlir_ts::ConstTupleType>(member), true);
            return element ? cast(location, resultType, element, genContext) : ValueOrLogicalResult(mlir::failure());
        };

        std::function<ValueOrLogicalResult(size_t)> elementFrom = [&](size_t position) -> ValueOrLogicalResult {
            auto member = members[position];
            if (position + 1 == members.size())
            {
                return elementOf(member);
            }

            auto holds = mlirGenUnionHoldsOneOf(location, unionValue, {member});
            EXIT_IF_FAILED_OR_NO_VALUE(holds)
            return conditionalValue(location, V(holds), [&]() { return elementOf(member); },
                                    [&](mlir::Type) { return elementFrom(position + 1); });
        };
        return elementFrom(0);
    }

    ValueOrLogicalResult MLIRGenImpl::processDeclarationArrayBindingPatternSubPath(
        mlir::Location location, int index, mlir::Type type, mlir::Value init, 
        bool isDotDotDot, bool isIterator, bool isArrayLike, mlir::Value arrayLikeLengthValue, mlir::Type arrayLikeElementType,
        Expression defaultValue, bool bindsName, mlir::Value iteratorSource, const GenContext &genContext)
    {
        // An element's default (`const [a = mk(1), b = mk(2)] = [mk(i)]`) is its value where the element is missing - past
        // the end of the source, or undefined there - as in TypeScript. It was not applied: an element past the end of a
        // literal was undefined (the compiler crashed reading it) or the default of its type (`[a = 1, b = 2] = [5]` gave
        // b 0). `castTo`: the element type the value must have, where the other way gives one of that type.
        auto makeDefault = [&](mlir::Type castTo) -> mlir::Value {
            auto result = mlirGen(defaultValue, genContext);
            if (result.failed_or_no_value())
            {
                return mlir::Value();
            }

            auto value = V(result);
            if (castTo && value.getType() != castTo)
            {
                auto castResult = cast(location, castTo, value, genContext);
                if (castResult.failed_or_no_value())
                {
                    return mlir::Value();
                }

                value = V(castResult);
            }

            return value;
        };

        // An element read as an `any` (of `any[]`, or `any[] | string[]` - an untyped `[]` beside a typed array, `{ tags: [] }`)
        // is undefined past the end, or where it holds undefined: the default is taken there. It was left undefined (#1982)
        auto anyOrDefault = [&](mlir::Value elementValue) -> ValueOrLogicalResult {
            auto typeOfValue = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), elementValue);
            auto undefinedText = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr("undefined"));
            mlir::Value isUndefined = builder.create<mlir_ts::StringCompareOp>(
                location, getBooleanType(), typeOfValue, undefinedText, builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
            return conditionalValue(location, isUndefined,
                [&]() -> ValueOrLogicalResult {
                    auto value = makeDefault(getAnyType());
                    return value ? ValueOrLogicalResult(value) : ValueOrLogicalResult(mlir::failure());
                },
                [&](mlir::Type) -> ValueOrLogicalResult { return ValueOrLogicalResult(elementValue); });
        };

        // (its `...rest` is not read so: an array of no one type)
        if (isa<mlir_ts::UnionType>(type) && !isDotDotDot && !isIterator && !isArrayLike)
        {
            if (auto element = mlirGenUnionTupleElement(location, init, index, genContext))
            {
                EXIT_IF_FAILED_OR_NO_VALUE((*element))
                if (defaultValue && isa<mlir_ts::OptionalType>(V((*element)).getType()))
                {
                    return optionalValueOrDefault(location, mlir::cast<mlir_ts::OptionalType>(V((*element)).getType()).getElementType(),
                                                  V((*element)), defaultValue, genContext);
                }

                if (defaultValue && isa<mlir_ts::AnyType>(V((*element)).getType()))
                {
                    return anyOrDefault(V((*element)));
                }

                return *element;
            }
        }

        MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, init, builder.getI32IntegerAttr(index));
        mlir::Value subInit =
            mlir::TypeSwitch<mlir::Type, mlir::Value>(type)
                .template Case<mlir_ts::ConstTupleType>([&](auto constTupleType) { 
                    if (isDotDotDot)
                    {
                        SmallVector<mlir::Value> arrayValues;
                        SmallVector<mlir_ts::FieldInfo> fieldInfos;

                        SmallVector<mlir_ts::FieldInfo> srcFieldInfos;
                        if (mlir::failed(mth.getFields(constTupleType, srcFieldInfos)))
                        {
                            return mlir::Value();
                        }

                        for (auto indexSpread = index; indexSpread < srcFieldInfos.size(); indexSpread++)                        
                        {
                            MLIRPropertyAccessCodeLogic cl(
                                compileOptions, builder, location, init, builder.getI32IntegerAttr(indexSpread));
                            auto value = cl.Tuple(constTupleType, true);

                            // the field as it was read: `baz?: any` reads as `any | undefined`, which a field typed
                            // `any` took uncast, and lowering could not box it (no `typeof` name)
                            auto fieldInfo = srcFieldInfos[indexSpread];
                            fieldInfo.type = value.getType();
                            fieldInfos.push_back(fieldInfo);
                            arrayValues.push_back(value);
                        }
                
                        return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(fieldInfos), arrayValues));
                    }

                    // past the end of the tuple (`var [a, b, c] = [1, "x"]`, a literal taken as a tuple): undefined,
                    // as the element of an array is; read, it was no value and the statement failed with nothing said
                    if (index >= (int)constTupleType.size())
                    {
                        return defaultValue ? makeDefault(mlir::Type()) : V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
                    }

                    return cl.Tuple(constTupleType, true); 
                })
                .template Case<mlir_ts::TupleType>([&](auto tupleType) { 
                    // of a tuple ending in a rest element (`[name: string, ...nums: number[]]`, #2018): `...r` where it
                    // starts is that array; from before it, the elements and that array would have to be joined
                    auto restIndex = tupleType.size() > 0 && tupleType.getFieldInfo(tupleType.size() - 1).isRest
                        ? (int)tupleType.size() - 1 : -1;
                    if (isDotDotDot && restIndex >= 0)
                    {
                        if (index != restIndex)
                        {
                            emitError(location) << TSLANG_CODE(20881) << "a rest element of a tuple ending in one ('...r') can only start where that one does, at element " << restIndex;
                            return mlir::Value();
                        }

                        return cl.Tuple(tupleType, true);
                    }

                    if (!isDotDotDot && restIndex >= 0 && index >= restIndex)
                    {
                        emitError(location) << TSLANG_CODE(20881) << "element " << index << " of a tuple ending in a rest element is read by a rest element ('...r') at element " << restIndex;
                        return mlir::Value();
                    }

                    if (isDotDotDot)
                    {
                        SmallVector<mlir::Value> arrayValues;
                        SmallVector<mlir_ts::FieldInfo> fieldInfos;

                        SmallVector<mlir_ts::FieldInfo> srcFieldInfos;
                        if (mlir::failed(mth.getFields(tupleType, srcFieldInfos)))
                        {
                            return mlir::Value();
                        }

                        for (auto indexSpread = index; indexSpread < srcFieldInfos.size(); indexSpread++)                        
                        {
                            MLIRPropertyAccessCodeLogic cl(
                                compileOptions, builder, location, init, builder.getI32IntegerAttr(indexSpread));
                            auto value = cl.Tuple(tupleType, true);

                            // the field as it was read: `baz?: any` reads as `any | undefined`, which a field typed
                            // `any` took uncast, and lowering could not box it (no `typeof` name)
                            auto fieldInfo = srcFieldInfos[indexSpread];
                            fieldInfo.type = value.getType();
                            fieldInfos.push_back(fieldInfo);
                            arrayValues.push_back(value);
                        }
                
                        return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(fieldInfos), arrayValues));
                    }

                    // past the end of the tuple (`var [a, b, c] = [1, "x"]`, a literal taken as a tuple): undefined,
                    // as the element of an array is; read, it was no value and the statement failed with nothing said
                    if (index >= (int)tupleType.size())
                    {
                        return defaultValue ? makeDefault(mlir::Type()) : V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
                    }

                    return cl.Tuple(tupleType, true); 
                })
                .template Case<mlir_ts::ConstArrayType>([&](auto constArrayType) {
                    if (isDotDotDot)
                    {   
                        auto arrayType = mth.removeConstType(constArrayType);

                        auto arrayValue = cast(location, arrayType, init, genContext);
                        if (!arrayValue)
                        {
                            return mlir::Value();
                        }

                        // the cast copies the constant to the heap, born uncounted, and the rest copy only reads it
                        // (`const [a, ...r] = [1]`): nothing held it or gave it back under rc. Marked as arriving with
                        // a count, as an array builtin's receiver made the same way is, it is given back at the end of
                        // its block, after the copy's loop
                        if (auto castOp = V(arrayValue).getDefiningOp<mlir_ts::CastOp>();
                            castOp && compileOptions.tracksOwnership() && !castOp->hasAttr(OWNED_RESULT_ATTR_NAME))
                        {
                            builder.create<mlir_ts::RetainOp>(location, V(arrayValue));
                            castOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                        }

                        return V(mlirGenArrayRestCopy(location, mlir::cast<mlir_ts::ArrayType>(arrayType), arrayValue, index, genContext));
                    }

                    // past the end: the default of the element type, null for a reference (see below)
                    if (static_cast<unsigned>(index) >= constArrayType.getSize())
                    {
                        return defaultValue ? makeDefault(mlir::Type())
                                            : V(builder.create<mlir_ts::DefaultOp>(location, constArrayType.getElementType()));
                    }

                    // TODO: unify it with ElementAccess
                    auto constIndex = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(),
                                                                        builder.getI32IntegerAttr(index));
                    auto elemRef = builder.create<mlir_ts::ElementRefOp>(
                        location, mlir_ts::RefType::get(constArrayType.getElementType()), init, constIndex);
                    return V(builder.create<mlir_ts::LoadOp>(location, constArrayType.getElementType(), elemRef));
                })
                .template Case<mlir_ts::ArrayType>([&](auto arrayType) {

                    if (isDotDotDot)
                    {   
                        return V(mlirGenArrayRestCopy(location, arrayType, init, index, genContext));
                    }

                    // An element past the end of the array (`const [a, b, c] = pair`) is the default
                    // of its type - null for a reference, where TS has undefined - not whatever follows
                    // the array's data: a read of that was undefined behaviour, and under rc a count
                    // taken of it faulted.
                    auto lengthValue = builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), init);
                    auto indexValue = builder.create<mlir_ts::ConstantOp>(location, mth.getIndexType(),
                                                                          mth.getIndexAttrValue(index));
                    auto inBoundsValue = V(builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                        builder.getI32IntegerAttr((int)SyntaxKind::GreaterThanToken), lengthValue, indexValue));

                    // (a literal that has the element - `[[k = mk(1)] = []] = [[mk(i)]]` - always gives it: the default
                    // never applies, as for a constant array)
                    // (unless the element may be undefined: `[u = 3] = [undefined]`)
                    auto elementMayBeUndefined = [&](mlir::Type elementType) {
                        if (isa<mlir_ts::UndefinedType, mlir_ts::OptionalType, mlir_ts::AnyType, mlir_ts::UnknownType>(elementType))
                        {
                            return true;
                        }

                        auto unionType = dyn_cast<mlir_ts::UnionType>(elementType);
                        return unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type type) {
                                   return isa<mlir_ts::UndefinedType, mlir_ts::OptionalType>(type);
                               });
                    };
                    // (also an inner literal read out of an outer one: `[[b = mk(1)] = [mk(2)]] = [[mk(i)]]`)
                    auto literalOf = [](mlir::Value value) {
                        while (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
                        {
                            auto elementRefOp = loadOp.getReference().getDefiningOp<mlir_ts::ElementRefOp>();
                            auto outer = elementRefOp ? elementRefOp->getOperand(0).getDefiningOp<mlir_ts::CreateArrayOp>()
                                                      : mlir_ts::CreateArrayOp();
                            auto indexOp = elementRefOp ? elementRefOp->getOperand(1).getDefiningOp<mlir_ts::ConstantOp>()
                                                        : mlir_ts::ConstantOp();
                            auto indexAttr = indexOp ? dyn_cast<mlir::IntegerAttr>(indexOp.getValue()) : mlir::IntegerAttr();
                            if (!outer || !indexAttr || indexAttr.getInt() < 0 ||
                                indexAttr.getInt() >= (int64_t)outer->getNumOperands())
                            {
                                break;
                            }

                            value = outer->getOperand(indexAttr.getInt());
                        }

                        return value.getDefiningOp<mlir_ts::CreateArrayOp>();
                    };
                    if (auto createArrayOp = literalOf(init);
                        defaultValue && createArrayOp && static_cast<unsigned>(index) < createArrayOp->getNumOperands() &&
                        !elementMayBeUndefined(arrayType.getElementType()))
                    {
                        // the element, read as out of a constant array: no bounds test (an inner pattern reads it on)
                        auto constIndex = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(),
                                                                            builder.getI32IntegerAttr(index));
                        auto elemRef = builder.create<mlir_ts::ElementRefOp>(
                            location, mlir_ts::RefType::get(arrayType.getElementType()), init, constIndex);
                        return V(builder.create<mlir_ts::LoadOp>(location, arrayType.getElementType(), elemRef));
                    }

                    // (with a default of another type, `const [a, b = "q"] = numbers`, the element is of both)
                    mlir::Type valueType = arrayType.getElementType();
                    if (defaultValue)
                    {
                        if (auto defaultType = evaluate(defaultValue, genContext))
                        {
                            defaultType = mth.wideStorageType(defaultType);
                            llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
                            // (an array default of an array element - `[[k = mk(1)] = []]` - is of the element's type)
                            auto bothArrays = isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(defaultType) &&
                                              isa<mlir_ts::ArrayType>(valueType);
                            if (defaultType != valueType && !bothArrays &&
                                mth.extendsType(location, defaultType, valueType, typeParamsWithArgs) != ExtendsResult::True)
                            {
                                valueType = getUnionType(location, valueType, defaultType);
                            }
                        }
                    }

                    // (without a default, an element past the end is undefined: a name bound to an element of a reference
                    // type is `T | undefined` - readsUndefinedPastEnd; it read as null. Not where a literal has the element,
                    // nor for an inner pattern, which reads the element on)
                    // (so is a character past the end of a text)
                    auto createArrayOfInit = literalOf(init);
                    if (!defaultValue && !isDotDotDot && bindsName && (readsUndefinedPastEnd(valueType) || init == charactersOfText) &&
                        !(createArrayOfInit && static_cast<unsigned>(index) < createArrayOfInit->getNumOperands()))
                    {
                        valueType = mlir_ts::OptionalType::get(valueType);
                    }

                    // -mm=own: a default that makes a new value is held by a slot of the scope, as an object pattern's is
                    // (optionalValueOrDefault); the element read borrows the slot or the source's element. A new value
                    // merged with a borrow of the element had no owner: own refused the pattern.
                    auto defaultSlot = defaultValue ? ownPatternDefaultSlot(location, valueType, genContext) : mlir::Value();

                    auto result = conditionalValue(location, inBoundsValue,
                        [&]() {
                            // TODO: unify it with ElementAccess
                            auto constIndex = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(),
                                                                                builder.getI32IntegerAttr(index));
                            auto elemRef = builder.create<mlir_ts::ElementRefOp>(
                                location, mlir_ts::RefType::get(arrayType.getElementType()), init, constIndex);
                            mlir::Value element = V(builder.create<mlir_ts::LoadOp>(location, arrayType.getElementType(), elemRef));
                            if (element.getType() != valueType)
                            {
                                auto castResult = cast(location, valueType, element, genContext);
                                EXIT_IF_FAILED_OR_NO_VALUE(castResult)
                                element = V(castResult);
                            }

                            return ValueOrLogicalResult(element);
                        },
                        [&](mlir::Type elementType) {
                            if (defaultValue)
                            {
                                auto value = makeDefault(elementType);
                                if (!value)
                                {
                                    return ValueOrLogicalResult(mlir::failure());
                                }

                                // (kept only for a new value: settleOwnPatternDefaults)
                                if (defaultSlot && value.getType() == valueType)
                                {
                                    builder.create<mlir_ts::StoreOp>(location, value, defaultSlot);
                                    value = builder.create<mlir_ts::LoadOp>(location, valueType, defaultSlot);
                                }

                                return ValueOrLogicalResult(value);
                            }

                            if (isa<mlir_ts::OptionalType>(elementType))
                            {
                                return ValueOrLogicalResult(V(builder.create<mlir_ts::OptionalUndefOp>(location, elementType)));
                            }

                            return ValueOrLogicalResult(V(builder.create<mlir_ts::DefaultOp>(location, elementType)));
                        });
                    return result.failed_or_no_value() ? mlir::Value() : V(result);
                })
                .Default([&](auto type) { 

                    // `const [first, ...rest] = m.entries()`: the rest is an array of what the iterator gives from
                    // here on, made as `[...iterator]` is (the elements before took theirs with `next()` already)
                    if (isDotDotDot && isIterator && iteratorSource)
                    {
                        SmallVector<ArrayElement> values;
                        ArrayInfo arrayInfo;
                        if (mlir::failed(processArrayValuesSpreadElement(location, iteratorSource, values, arrayInfo, genContext)))
                        {
                            return mlir::Value();
                        }

                        arrayInfo.adjustArrayType(getAnyType());
                        arrayInfo.isConst = false;
                        auto restArray = createArrayFromArrayInfo(location, values, arrayInfo, genContext);
                        return restArray.failed_or_no_value() ? mlir::Value() : V(restArray);
                    }

                    // `const [head, ...tail] = "hello"`: of its characters, as `[...text]` gives them (#2278)
                    if (isDotDotDot && isa<mlir_ts::StringType>(mth.stripLiteralType(type)))
                    {
                        auto text = cast(location, getStringType(), init, genContext);
                        if (text.failed_or_no_value())
                        {
                            return mlir::Value();
                        }

                        auto chars = callInspectHelper(location, "utf8_chars", UTF8_CHARS_HELPER_SOURCE, {V(text)}, genContext);
                        if (chars.failed_or_no_value())
                        {
                            return mlir::Value();
                        }

                        return V(mlirGenArrayRestCopy(location, mlir::cast<mlir_ts::ArrayType>(V(chars).getType()), V(chars), index, genContext));
                    }

                    if (isDotDotDot)
                    {
                        emitError(location) << TSLANG_CODE(20748) << "Array Binding Pattern: spread is not implemented for type: " << to_print(type);
                        return mlir::Value();
                    }

                    if (isIterator)
                    {
                        // seems it is "iterator"
                        auto nextProperty = init;
                        auto result = callIteratorNext(location, nextProperty, nullptr, genContext);
                        return V(result);
                    }

                    // add array like access
                    if (isArrayLike)
                    {
                        auto valueFactory =
                        (isa<mlir_ts::AnyType>(arrayLikeElementType))
                            ? &MLIRGenImpl::anyOrUndefined
                            : &MLIRGenImpl::optionalValueOrUndefined;
            
                        auto indexVal = builder.create<mlir_ts::ConstantOp>(location, mth.getIndexType(),
                                                            mth.getIndexAttrValue(index));
        
                        // conditional expr: length > "spreadIndex" ? value[index] : undefined
                        auto inBoundsValue = V(builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(),
                            builder.getI32IntegerAttr((int)SyntaxKind::GreaterThanToken), 
                            arrayLikeLengthValue,
                            indexVal));
        
                        auto spreadValue = (this->*valueFactory)(location, inBoundsValue,
                            [&](auto genContext) {
                                auto result = mlirGenElementAccess(location, init, indexVal, false, genContext);
                                EXIT_IF_FAILED_OR_NO_VALUE(result)
                                return result;
                            }, genContext);
                        //EXIT_IF_FAILED_OR_NO_VALUE(spreadValue)
                        return V(spreadValue);
                    }

                    emitError(location) << TSLANG_CODE(20749) << "Array Binding Pattern: not implemented for type: " << to_print(type);
                    return mlir::Value(); 
                });

        if (!subInit)
        {
            return mlir::failure();
        }

        // ...and where the element read is undefined, or may be (`[a = 1] = [undefined]`, an optional element)
        if (defaultValue && !isDotDotDot)
        {
            if (isa<mlir_ts::UndefinedType>(subInit.getType()))
            {
                return makeDefault(mlir::Type());
            }

            if (isa<mlir_ts::AnyType>(subInit.getType()))
            {
                return anyOrDefault(subInit);
            }

            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(subInit.getType()))
            {
                auto result = optionalValueOrDefault(location, optionalType.getElementType(), subInit, defaultValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                return V(result);
            }
        }

        return subInit; 
    }

    mlir::LogicalResult MLIRGenImpl::processDeclarationArrayBindingPattern(mlir::Location location, ArrayBindingPattern arrayBindingPattern,
                                               VariableClass varClass,
                                               TypeValueInitFuncType func,
                                               const GenContext &genContext)
    {
        auto [typeRef, initRef, typeProvidedRef] = func(location, genContext);
        mlir::Type type = typeRef;
        mlir::Value init = initRef;
        //TypeProvided typeProvided = typeProvidedRef;

        if (!init)
        {
            return mlir::failure();
        }

        // an element read out of an iterable is `T | undefined` (past its end): a pattern of it reads T's value,
        // as an element access does (`const [[k, v]] = map`; TypeScript types the element T)
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(init.getType()))
        {
            typeRef = optType.getElementType();
            type = typeRef;
            init = builder.create<mlir_ts::ValueOp>(location, typeRef, init);
        }

        // `const [, year, month] = s.match(re)!`: of the array of what it matched, whose elements are strings (#1706)
        if (isMatchObjectOrNull(typeRef))
        {
            if (mlir::failed(matchAsArrayForPattern(location, init, genContext)))
            {
                return mlir::failure();
            }

            typeRef = init.getType();
            type = typeRef;
        }

        // `const [a, b] = "éx"`: its characters (#2966)
        MLIRValueGuard<mlir::Value> charactersGuard(charactersOfText, mlir::Value());
        {
            auto takesRest = llvm::any_of(arrayBindingPattern->elements, [](auto element) {
                return element == SyntaxKind::BindingElement && !!element.template as<BindingElement>()->dotDotDotToken; });
            auto characters = textAsCharacters(location, init, takesRest ? -1 : (int)arrayBindingPattern->elements.size(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(characters)
            if (V(characters) != init)
            {
                init = V(characters);
                typeRef = init.getType();
                type = typeRef;
                charactersOfText = init;
            }
        }

        mlir::Value arrayLikeLengthValue;
        mlir::Type arrayLikeElementType;
        auto isIterator = false;
        mlir::Value iteratorSource;
        auto isSourceArrayLike = false;
        auto isArrayOrTuple = isa<mlir_ts::ArrayType>(typeRef)
            || isa<mlir_ts::TupleType>(typeRef)
            || isa<mlir_ts::ConstArrayType>(typeRef)
            || isa<mlir_ts::ConstTupleType>(typeRef);
        // a union of arrays (the element of `[["a", 1], ["b", big()]]`, an `((string | s32)[] | (string | s64)[])[]`) is
        // read by index, each element by the array its tag says it holds: its iterator is the first member's, which
        // read the other arrays' elements with the first one's layout (undefined, or garbage, on wasm32)
        auto isUnionOfArrays = [&]() {
            auto unionType = dyn_cast<mlir_ts::UnionType>(typeRef);
            return unionType && llvm::all_of(unionType.getTypes(), [](mlir::Type member) {
                return isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(member);
            });
        }();
        // ...and a union with a tuple in it: each element out of the member it holds (mlirGenUnionTupleElement)
        auto isUnionWithTuple = !isArrayOrTuple && !isUnionOfArrays
            && llvm::none_of(arrayBindingPattern->elements, [](auto element) {
                   return element == SyntaxKind::BindingElement && !!element.template as<BindingElement>()->dotDotDotToken; })
            && isa<mlir_ts::UnionType>(typeRef) && mlirGenUnionTupleElement(location, init, 0, genContext).has_value();
        if (!isArrayOrTuple && !isUnionWithTuple)
        {
            if (isUnionOfArrays && isArrayLike(location, init, genContext))
            {
                auto lengthValue = mlirGenPropertyAccessExpression(location, init, LENGTH_FIELD_NAME, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(lengthValue)
                arrayLikeLengthValue = V(lengthValue);
                CAST(arrayLikeLengthValue, location, builder.getIndexType(), arrayLikeLengthValue, genContext);
                if (auto elementType = evaluateElementAccess(location, init, false, genContext))
                {
                    isSourceArrayLike = true;
                    arrayLikeElementType = elementType;
                }
            }
            else if (isa<mlir_ts::AnyType>(init.getType())
                     && llvm::none_of(arrayBindingPattern->elements, [](auto element) {
                            return element == SyntaxKind::BindingElement
                                && !!element.template as<BindingElement>()->dotDotDotToken; }))
            {
                if (canIterateAny(location, genContext))
                {
                    auto first = mlirGenFirstOfAny(location, init, arrayBindingPattern->elements.size(), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(first)
                    init = V(first);
                }

                // `const [d, n] = cur` of an `any`: the elements of the array it holds, read by index (#2211)
                // (one past its end is undefined, as `cur[n]` reads it)
                arrayLikeLengthValue = builder.create<mlir_ts::ConstantOp>(
                    location, builder.getIndexType(), builder.getIndexAttr(std::numeric_limits<int32_t>::max()));
                isSourceArrayLike = true;
                arrayLikeElementType = getAnyType();
            }
            else if (auto iteratorType = evaluateProperty(location, init, SYMBOL_ITERATOR, genContext))
            {
                if (auto iteratorResult = mlirGenCallThisMethod(location, init, SYMBOL_ITERATOR, undefined, undefined, genContext))
                {
                    auto iteratorValue = V(iteratorResult);

                    // request iterator
                    auto nextProperty = mlirGenPropertyAccessExpression(
                        location, iteratorValue, ITERATOR_NEXT, false, genContext);
                    if (nextProperty)
                    {
                        iteratorSource = iteratorValue;
                        init = V(nextProperty);
                        isIterator = true;
                    }
                }
            }
            else if (hasIterator(location, init, genContext))
            {
                // request iterator
                auto nextProperty = mlirGenPropertyAccessExpression(
                    location, init, ITERATOR_NEXT, false, genContext);
                if (nextProperty)
                {
                    iteratorSource = init;
                    init = V(nextProperty);
                    isIterator = true;
                }
            }
            else if (isArrayLike(location, init, genContext))
            {
                auto lengthValue = mlirGenPropertyAccessExpression(location, init, LENGTH_FIELD_NAME, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(lengthValue)
                arrayLikeLengthValue = V(lengthValue);
                CAST(arrayLikeLengthValue, location, builder.getIndexType(), arrayLikeLengthValue, genContext);
                auto elementType = evaluateElementAccess(location, init, false, genContext);
                if (elementType)
                {
                    isSourceArrayLike = true;
                    arrayLikeElementType = elementType;
                }
            }            
            else
            {
                emitError(location) << TSLANG_CODE(20750) << "an array pattern ('[a, b] = ...') of a value of type '" << to_print(init.getType())
                                    << "' is not supported: give it an array, a tuple or an iterable";
                return mlir::failure();
            }
        }        

        MLIRValueGuard<mlir::Value> doneGuard(lastIteratorDone, mlir::Value());
        MLIRValueGuard<mlir::Value> resultGuard(lastIteratorResult, mlir::Value());
        mlir::Value patternDone;
        mlir::Value patternResult;
        // `const [key, value] = ["k" + 1, item]` under -mm=own: each name takes its element itself. Out of the tuple, which is
        // made for nothing else, an object in it would have a second owner
        SmallVector<mlir::Value> ownElements;
        auto takesOwnElements = false;
        if (auto tuple = init.getDefiningOp<mlir_ts::CreateTupleOp>();
            tuple && tuple->hasAttr(TAKEN_APART_ATTR_NAME) && tuple->use_empty() && tuple->getBlock() == builder.getInsertionBlock()
            && namesTakeOwnElements(arrayBindingPattern))
        {
            takesOwnElements = true;
            llvm::append_range(ownElements, tuple.getItems());
            tuple->erase();
            init = mlir::Value();
        }

        auto takesRest = false;
        for (auto [index, element] : enumerate(arrayBindingPattern->elements))
        {
            if (element == SyntaxKind::OmittedExpression)
            {
                // (a hole takes its value too: `const [x, , z] = iterable` gave z the second one, #2097)
                if (isIterator && mlir::failed(callIteratorNext(location, init, nullptr, genContext).result))
                {
                    return mlir::failure();
                }

                patternDone = lastIteratorDone;
                patternResult = lastIteratorResult;
                continue;
            }

            if (element != SyntaxKind::BindingElement)
            {
                emitError(location) << TSLANG_CODE(20751) << "Array Binding Pattern: unsupported element";
                return mlir::failure();
            }

            auto arrayBindingElement = element.as<BindingElement>();

            auto subValueFunc = [&, index = index](mlir::Location location, const GenContext &genContext) { 
                if (takesOwnElements)
                {
                    mlir::Value value = index < ownElements.size()
                        ? ownElements[index] : V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
                    return std::make_tuple(value.getType(), value, TypeProvided::No);
                }

                auto result = processDeclarationArrayBindingPatternSubPath(
                    location, index, type, init, !!arrayBindingElement->dotDotDotToken, isIterator, isSourceArrayLike, arrayLikeLengthValue, arrayLikeElementType,
                    arrayBindingElement->initializer, arrayBindingElement->name == SyntaxKind::Identifier, iteratorSource, genContext);
                // (a pattern nested in it reads an iterator of its own)
                patternDone = lastIteratorDone;
                patternResult = lastIteratorResult;
                takesRest |= !!arrayBindingElement->dotDotDotToken;
                if (result.failed_or_no_value()) 
                {
                    return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No); 
                }

                auto value = V(result);
                return std::make_tuple(value.getType(), value, TypeProvided::No); 
            };

            if (mlir::failed(processDeclaration(
                    arrayBindingElement, varClass, subValueFunc, genContext)))
            {
                return mlir::failure();
            }
        }

        if (isIterator && iteratorSource && patternDone && !takesRest)
        {
            lastIteratorDone = patternDone;
            lastIteratorResult = patternResult;
            return closeDestructuredIterator(location, iteratorSource, genContext);
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::closeDestructuredIterator(mlir::Location location, mlir::Value iterator, const GenContext &genContext)
    {
        // (a generator under -mm=own has a method of its own for it, #2106)
        std::string closeName = compileOptions.memoryModel == MemoryModelOwn
                && evaluateProperty(location, iterator, GENERATOR_CLOSE_NAME, genContext)
            ? GENERATOR_CLOSE_NAME : "return";
        auto returnType = evaluateProperty(location, iterator, closeName, genContext);
        if (!returnType || keepsValueOfReturn(location, returnType) || lastIteratorDone.getParentBlock() != builder.getInsertionBlock())
        {
            return mlir::success();
        }

        SymbolTableScopeT varScope(symbolTable);
        for (auto [name, value] : {std::make_pair(".closed_it", iterator), std::make_pair(".closed_done", lastIteratorDone),
                                   std::make_pair(".closed_result", lastIteratorResult)})
        {
            auto varDecl = std::make_shared<VariableDeclarationDOM>(name, value.getType(), location);
            varDecl->setIgnoreCapturing();
            GenContext declareGenContext(genContext);
            declareGenContext.switchCasesScope = nullptr;
            declareGenContext.declareIntoScope = nullptr;
            if (mlir::failed(declare(location, varDecl, value, declareGenContext)))
            {
                return mlir::failure();
            }
        }

        // `if (!done) it.return?.(value)`, as mlirGenES2015 closes the iterator of a loop left early
        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> returnArgs;
        auto returnFuncType = mth.stripOptionalType(returnType);
        auto returnParams = mth.getParamsFromFuncRef(returnFuncType);
        auto returnParamsCount = returnParams.size()
            - (!returnParams.empty()
                       && (isa<mlir_ts::BoundFunctionType>(returnFuncType) || isa<mlir_ts::OpaqueType>(returnParams.front()))
                   ? 1 : 0);
        if (!mth.isAnyFunctionType(returnFuncType) || returnParamsCount > 0)
        {
            returnArgs.push_back(nf.createPropertyAccessExpression(nf.createIdentifier(S(".closed_result")), nf.createIdentifier(S("value"))));
        }

        auto returnAccess = nf.createPropertyAccessExpression(nf.createIdentifier(S(".closed_it")), nf.createIdentifier(stows(closeName)));
        auto close = nf.createExpressionStatement(
            isa<mlir_ts::OptionalType>(returnType)
                ? (Expression)nf.createCallChain(returnAccess, nf.createToken(SyntaxKind::QuestionDotToken), undefined, returnArgs)
                : (Expression)nf.createCallExpression(returnAccess, undefined, returnArgs));
        auto closing = nf.createIfStatement(
            nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::ExclamationToken), nf.createIdentifier(S(".closed_done"))), close,
            undefined);
        MLIRLocationGuard vgLoc(overwriteLoc);
        overwriteLoc = location;
        return mlirGen(closing.as<Statement>(), genContext);
    }

    // The type a narrowing gave the field a binding element reads, where the pattern destructures a variable's
    // initializer (`const { bar } = o` in `if (o.bar)`): the narrowing is kept by the text of the access, `o.bar`
    // (addSafeCastStatement). Null when the field is not narrowed there.
    NarrowedPlaceType MLIRGenImpl::narrowedFieldOfBindingSource(BindingElement objectBindingElement, mlir::Value init,
                                                         mlir::Attribute fieldName)
    {
        auto fieldNameAttr = dyn_cast_or_null<mlir::StringAttr>(fieldName);
        if (!fieldNameAttr)
        {
            return NarrowedPlaceType();
        }

        // the path from the declaration's value to the field, through the patterns nested in it (`const { nested: {
        // b } } = o` reads `o.nested.b`)
        std::string path = "." + fieldNameAttr.getValue().str();
        Node element = objectBindingElement;
        Node declaration;
        for (auto depth = 0; depth < 16; depth++)
        {
            Node pattern = element->parent;
            if (!pattern || pattern != SyntaxKind::ObjectBindingPattern)
            {
                return NarrowedPlaceType();
            }

            Node owner = pattern->parent;
            if (owner && owner == SyntaxKind::VariableDeclaration)
            {
                declaration = owner;
                break;
            }

            if (!owner || owner != SyntaxKind::BindingElement)
            {
                return NarrowedPlaceType();
            }

            auto ownerField = dyn_cast_or_null<mlir::StringAttr>(getFieldNameFromBindingElement(owner.as<BindingElement>()));
            if (!ownerField)
            {
                return NarrowedPlaceType();
            }

            path = "." + ownerField.getValue().str() + path;
            element = owner;
        }

        if (!declaration)
        {
            return NarrowedPlaceType();
        }

        auto initializer = declaration.as<VariableDeclaration>()->initializer;
        if (!initializer
            || (initializer != SyntaxKind::Identifier && initializer != SyntaxKind::PropertyAccessExpression
                && initializer != SyntaxKind::ThisKeyword))
        {
            return NarrowedPlaceType();
        }

        auto accessText = print(initializer) + path;
        auto accessTextRef = mlir::StringRef(accessText).copy(stringAllocator);
        return safeTypesMap.lookup({init.getType(), accessTextRef});
    }

    ValueOrLogicalResult MLIRGenImpl::processDeclarationObjectBindingPatternSubPath(
        mlir::Location location, BindingElement objectBindingElement, mlir::Type type, mlir::Value init, const GenContext &genContext)
    {
        mlir::Attribute fieldName;
        mlir::Value value;

        // `const { [itemId]: item } = items`: the key is the computed name's, not the binding's (it read `items.item`).
        // A constant one is a field name as any other; one known at run time reads the element (`items[itemId]`)
        if (objectBindingElement->propertyName == SyntaxKind::ComputedPropertyName)
        {
            auto keyExpression = objectBindingElement->propertyName.as<ComputedPropertyName>()->expression;
            auto keyResult = mlirGen(keyExpression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(keyResult)
            auto keyValue = V(keyResult);
            // (for the pattern's `...rest`, which leaves the key out: processDeclarationObjectBindingPatternSubPathSpread)
            computedBindingKeys[objectBindingElement->propertyName->pos] = keyValue;
            MLIRCodeLogic mcl(builder, compileOptions);
            auto constant = mcl.ExtractAttr(keyValue);
            if (!constant)
            {
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(keyValue.getType()))
                {
                    constant = literalType.getValue();
                }
            }

            if (auto stringKey = dyn_cast_or_null<mlir::StringAttr>(constant))
            {
                fieldName = MLIRHelper::TupleFieldName(stringKey.getValue(), builder.getContext());
            }
            else if (isa_and_nonnull<mlir::IntegerAttr>(constant))
            {
                fieldName = constant;
            }
            else
            {
                auto result = mlirGenElementAccess(location, init, keyValue, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                value = V(result);
            }
        }
        else
        {
            fieldName = getFieldNameFromBindingElement(objectBindingElement);
        }

        // (`m.groups!` of a RegExp's match stays a dictionary that may be undefined, #2099)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(init.getType());
            optionalType && dictionaryClassInfoOf(optionalType.getElementType(), genContext))
        {
            init = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), init);
        }

        // a dictionary's entries are no fields: `const { a } = dict` reads `dict["a"]`
        if (!value && isa_and_nonnull<mlir::StringAttr>(fieldName) && dictionaryClassInfoOf(init.getType(), genContext))
        {
            auto keyValue = builder.create<mlir_ts::ConstantOp>(location, getStringType(), fieldName);
            auto result = mlirGenElementAccess(location, init, keyValue, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            value = V(result);
        }

        auto isNumericAccess = isa_and_nonnull<mlir::IntegerAttr>(fieldName);

        LLVM_DEBUG(llvm::dbgs() << "ObjectBindingPattern:\n\t" << init << "\n\tprop: " << fieldName << "\n");

        mlir::Value subInit;
        mlir::Type subInitType;

        if (value)
        {
            // read by its run-time key above
        }
        else if (isNumericAccess)
        {
            MLIRPropertyAccessCodeLogic cl(compileOptions, builder, location, init, fieldName);
            // an index past a tuple's elements (`const { 3: d } = t` of a `[boolean, string, number]`) failed without
            // an error
            auto checkIndex = [&](auto tupleType) {
                // (a literal key is an `si32` constant: getInt() asserts on a signed type, getValue() reads any)
                auto index = mlir::cast<mlir::IntegerAttr>(fieldName).getValue().getSExtValue();
                if (tupleType.getIndex(fieldName) < 0 && (index < 0 || static_cast<size_t>(index) >= tupleType.size()))
                {
                    emitError(location) << TSLANG_CODE(20597) << "a tuple of type '" << to_print(type) << "' has no element at index "
                                        << index;
                    return false;
                }

                return true;
            };

            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                if (!checkIndex(tupleType))
                {
                    return mlir::failure();
                }

                value = cl.Tuple(tupleType, true);
            }
            else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
            {
                if (!checkIndex(constTupleType))
                {
                    return mlir::failure();
                }

                value = cl.Tuple(constTupleType, true);
            }
            else if (isa<mlir_ts::ArrayType>(type) || isa<mlir_ts::ConstArrayType>(type))
            {
                // `const { 0: a } = [0, 1, 2]` reads the element, as `[0, 1, 2][0]`
                auto indexValue = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), fieldName);
                auto result = mlirGenElementAccess(location, init, indexValue, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                value = V(result);
            }
            // `const { 0: first } = "hello"`: the character there, a string as `s[0]` is (#1966)
            else if (isa<mlir_ts::StringType>(mth.stripLiteralType(type)))
            {
                auto indexValue = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), fieldName);
                auto result = mlirGenElementAccess(location, init, indexValue, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                value = V(result);
                if (isa<mlir_ts::CharType>(value.getType()))
                {
                    CAST(value, location, getStringType(), value, genContext);
                }
            }
            // `let { 0: a } = { 0: 10 }` of a literal boxed as an object (object-literal references): its field named 0
            else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type); objectType
                     && isa<mlir_ts::TupleType>(objectType.getStorageType()))
            {
                auto result = mlirGenPropertyAccessExpression(location, init, fieldName, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                value = V(result);
            }
            else
            {
                emitError(location) << TSLANG_CODE(20752) << "a numeric property name can't be read from a value of type '" << to_print(type)
                                    << "'";
                return mlir::failure();
            }
        }
        else
        {
            auto result = mlirGenPropertyAccessExpression(location, init, fieldName, false, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            value = V(result);

            // a field narrowed where it is read (`if (o.bar) { const { bar } = o; }`) is what `o.bar` is there
            // (it was the field's declared type, `string | undefined`)
            if (auto narrowed = narrowedFieldOfBindingSource(objectBindingElement, init, fieldName);
                narrowed.type && !narrowed.presentOnly && value.getType() != narrowed.type)
            {
                auto narrowedType = narrowed.type;
                if (mlir::failed(checkStillNarrowed(location, value, narrowed, genContext)))
                {
                    return mlir::failure();
                }

                auto castValue = castToNarrowedType(location, value, narrowedType, genContext);
                if (!castValue)
                {
                    return mlir::failure();
                }

                value = builder.create<mlir_ts::SafeCastOp>(location, narrowedType, castValue, value);
            }
        }

        if (!value)
        {
            return mlir::failure();
        }

        // the default applies to a field that may be missing; one the source always has (`var { x = 500 } = { x: 20 }`,
        // a const tuple) keeps its value, as in TypeScript, where the default is then never used
        mlir_ts::OptionalType optionalFieldType = dyn_cast<mlir_ts::OptionalType>(value.getType());
        if (!optionalFieldType && fieldName)
        {
            if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
            {
                auto index = tupleType.getIndex(fieldName);
                if (index >= 0)
                {
                    optionalFieldType = dyn_cast<mlir_ts::OptionalType>(tupleType.getFieldInfo(index).type);
                }
            }
        }

        // a member of an `any` (`function f({ x = g() }: any = {})`): the default when it is undefined, as for any value
        // (it was never taken: x was undefined, #1911)
        if (objectBindingElement->initializer && !optionalFieldType && isa<mlir_ts::AnyType>(value.getType()))
        {
            auto typeOfValue = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), value);
            auto undefinedName = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(UNDEFINED_NAME));
            auto isUndefined = builder.create<mlir_ts::StringCompareOp>(location, getBooleanType(), typeOfValue, undefinedName,
                                                                        builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
            auto anyValue = value;
            auto res = conditionalValue(location, isUndefined,
                [&]() -> ValueOrLogicalResult {
                    auto result = mlirGen(objectBindingElement->initializer, genContext);
                    EXIT_IF_FAILED(result)
                    mlir::Value defaultValue = result.value ? V(result)
                                                            : builder.create<mlir_ts::UndefOp>(location, getUndefinedType()).getResult();
                    if (!isa<mlir_ts::AnyType>(defaultValue.getType()))
                    {
                        CAST(defaultValue, location, getAnyType(), defaultValue, genContext);
                    }

                    return defaultValue;
                },
                [&](mlir::Type) -> ValueOrLogicalResult { return anyValue; });
            EXIT_IF_FAILED_OR_NO_VALUE(res)
            return V(res);
        }

        if (objectBindingElement->initializer && optionalFieldType)
        {
            auto subType = optionalFieldType.getElementType();
            // a function of an interface (`{ cb = (x) => ... }: Opts`), read bound to the object: a function without `this`,
            // as the default is (#1598)
            auto plainType = functionTypeWithoutThis(subType);
            if (auto boundType = dyn_cast<mlir_ts::BoundFunctionType>(subType); boundType && boundType.getNumInputs() > 0
                && isa<mlir_ts::OpaqueType>(boundType.getInput(0)))
            {
                plainType = mlir_ts::HybridFunctionType::get(builder.getContext(), boundType.getInputs().drop_front(),
                                                             boundType.getResults(), boundType.isVarArg());
            }

            if (plainType != subType)
            {
                CAST_A(plainValue, location, getOptionalType(plainType), value, genContext);
                value = plainValue;
                subType = plainType;
            }

            auto res = optionalValueOrDefault(location, subType, value, objectBindingElement->initializer, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(res)
            subInit = V(res);
            subInitType = subInit.getType();
        }
        else
        {
            subInit = value;
            subInitType = subInit.getType();
        }

        assert(subInit);

        return subInit; 
    }

    // `const { [id]: x, b, ...rest } = dict`: a copy of the dictionary without the keys the pattern names (its class's own
    // fields were taken for the rest: "Property 'index' is private", #2098). A function made here from source, one for
    // each number of keys.
    ValueOrLogicalResult MLIRGenImpl::mlirGenRestOfDictionary(mlir::Location location, ObjectBindingPattern objectBindingPattern,
                                                              mlir::Value dictionary, const GenContext &genContext)
    {
        SmallVector<mlir::Value, 4> operands{dictionary};
        for (auto objectBindingElement : objectBindingPattern->elements)
        {
            if (objectBindingElement->dotDotDotToken)
            {
                continue;
            }

            mlir::Value key;
            if (objectBindingElement->propertyName == SyntaxKind::ComputedPropertyName)
            {
                key = computedBindingKeys.lookup(objectBindingElement->propertyName->pos);
            }
            else if (auto fieldName = getFieldNameFromBindingElement(objectBindingElement))
            {
                auto nameAttr = dyn_cast<mlir::StringAttr>(fieldName);
                auto indexAttr = dyn_cast<mlir::IntegerAttr>(fieldName);
                if (nameAttr || indexAttr)
                {
                    key = builder.create<mlir_ts::ConstantOp>(
                        location, getStringType(),
                        nameAttr ? nameAttr : builder.getStringAttr(std::to_string(indexAttr.getValue().getSExtValue())));
                }
            }

            if (!key)
            {
                emitError(location) << TSLANG_CODE(20886) << "the rest of a dictionary can't be taken: a key of the pattern is not known";
                return mlir::failure();
            }

            CAST(key, location, getStringType(), key, genContext);
            operands.push_back(key);
        }

        auto count = std::to_string(operands.size() - 1);
        // ("_" in front of "__", as the scanner puts it)
        auto ofAny = isa<mlir_ts::AnyType>(dictionary.getType());
        auto restName = (ofAny ? ".any_rest" : ".dictionary_rest") + count;
        auto rest = resolveIdentifier(location, restName, genContext);
        if (!rest)
        {
            std::string dictionaryOfT = std::string(OBJECT_DICTIONARY_CLASS_NAME) + "<T>";
            std::string src = "function __" + restName.substr(1) + "<T>(source: " + (ofAny ? std::string("T") : dictionaryOfT);
            for (size_t index = 1; index < operands.size(); index++)
            {
                src += ", k" + std::to_string(index) + ": string";
            }

            src += std::string(")") + (ofAny ? ": any" : "") + " {\nconst rest = new " + dictionaryOfT + "();\nfor (const k in source) {\n";
            for (size_t index = 1; index < operands.size(); index++)
            {
                src += "if (k == k" + std::to_string(index) + ") continue;\n";
            }

            src += std::string("rest[k] = source[k];\n}\nreturn ") + (ofAny ? "<any>rest" : "rest") + ";\n}\n";
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(src))))
            {
                return mlir::failure();
            }

            rest = resolveIdentifier(location, restName, genContext);
            if (!rest)
            {
                return mlir::failure();
            }
        }

        return mlirGenCallExpression(location, rest, {}, operands, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::processDeclarationObjectBindingPatternSubPathSpread(
        mlir::Location location, ObjectBindingPattern objectBindingPattern, mlir::Type type, mlir::Value init, const GenContext &genContext)
    {
        mlir::Value subInit;
        mlir::Type subInitType;

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(init.getType());
            optionalType && dictionaryClassInfoOf(optionalType.getElementType(), genContext))
        {
            init = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), init);
        }

        if (dictionaryClassInfoOf(init.getType(), genContext))
        {
            return mlirGenRestOfDictionary(location, objectBindingPattern, init, genContext);
        }

        // the rest of an array is an object of its other indices and `length`; nothing here makes one
        // (it was cast to an empty tuple, with an "invalid cast" warning)
        if (isa<mlir_ts::ArrayType>(init.getType()) || isa<mlir_ts::ConstArrayType>(init.getType()))
        {
            emitError(location) << TSLANG_CODE(20753) << "the rest element of an object pattern can't take the rest of an array: "
                                << "use an array pattern, `[a, ...b]`";
            return mlir::failure();
        }

        // the rest of an `any`: the keys it has at run time and the pattern does not name, an `any` (#2238). Not under
        // -mm=own, which reads no `any` by key, nor without the default library, which has the dictionary it is
        if (isa<mlir_ts::AnyType>(init.getType()) && compileOptions.memoryModel != MemoryModelOwn
            && getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME))
        {
            return mlirGenRestOfDictionary(location, objectBindingPattern, init, genContext);
        }

        // which fields an `any` or an `unknown` has is known at run time only (`catch ({ ...rest })`: the rest was an
        // empty object)
        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(init.getType()))
        {
            emitError(location) << TSLANG_CODE(20754) << "the rest of a value of type '" << to_print(init.getType())
                                << "' can't be taken: its fields are known at run time only; cast it to an object type first";
            return mlir::failure();
        }

        // the rest of a `T | undefined` (`var { ...rest } = maybe`): T's fields - with their defaults where it has no
        // value, as `{ ...maybe }` spreads it (a field "can't be found in tuple" of the optional's own)
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(init.getType()))
        {
            auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), init);
            auto restType = objectTypesAsTuples(optType.getElementType());
            auto ifOp = builder.create<mlir_ts::IfOp>(location, restType, hasValue, true);
            {
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                mlir::Value value = builder.create<mlir_ts::ValueOp>(location, optType.getElementType(), init);
                // (an object's fields as a tuple: an object's default is no object, whose fields were read; object-literal references)
                if (value.getType() != restType)
                {
                    auto asTuple = cast(location, restType, value, genContext);
                    if (asTuple.failed_or_no_value())
                    {
                        return mlir::failure();
                    }

                    value = V(asTuple);

                    // (under -mm=own the rest's strings are copies, as the rest of a value that is no optional takes them:
                    // read out of the object they are its own, borrowed)
                    auto restTuple = dyn_cast<mlir_ts::TupleType>(restType);
                    if (compileOptions.memoryModel == MemoryModelOwn && restTuple
                        && ownCanCopyFields(location, restTuple, restTuple))
                    {
                        auto whole = value;
                        auto fields = ownCopyFields(location, restTuple, restTuple, [&](unsigned index, mlir::Type fieldType) -> mlir::Value {
                            return builder.create<mlir_ts::ExtractPropertyOp>(location, fieldType, whole,
                                                                              builder.getDenseI64ArrayAttr({(int64_t)index}));
                        });
                        value = ownTupleOfFields(location, restTuple, fields);
                    }
                }

                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{value});

                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                auto defaultValue = builder.create<mlir_ts::DefaultOp>(location, restType);
                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{defaultValue});
            }

            init = ifOp.getResult(0);
        }

        // ...and of a `T | null`: T's, as the pattern's other names read T's fields (destructuring a null throws in
        // JavaScript). It was "the rest of a value of type 'null | T' can't be taken".
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(init.getType()))
        {
            auto nonNullish = getNonNullishType(unionType);
            // (read as T, as a field of it is - a cast is refused in strict null mode: one pointer as it is, the
            // member's value out of a tagged union)
            if (nonNullish != init.getType() && !isa<mlir_ts::UnionType>(nonNullish))
            {
                mlir::Type actualType;
                init = mth.isUnionTypeNeedsTag(location, unionType, actualType)
                    ? mlir::Value(builder.create<mlir_ts::GetValueFromUnionOp>(location, nonNullish, init))
                    : mlir::Value(builder.create<mlir_ts::CastOp>(location, nonNullish, init));
            }
        }

        SmallVector<mlir::Attribute> names;

        // take all used fields
        for (auto objectBindingElement : objectBindingPattern->elements)
        {
            auto isSpreadBinding = !!objectBindingElement->dotDotDotToken;
            if (isSpreadBinding)
            {
                continue;
            }

            auto fieldId = getFieldNameFromBindingElement(objectBindingElement);
            names.push_back(fieldId);
        }                

        // of a union (`const { kind, ...rest } = shape`): the rest of the member it holds, a union of them (it was empty, with
        // nothing said)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(init.getType()))
        {
            auto restTypeOf = [&](mlir::Type member) -> mlir::Type {
                auto tupleType = dyn_cast<mlir_ts::TupleType>(objectTypesAsTuples(member));
                if (!tupleType)
                {
                    return mlir::Type();
                }

                llvm::SmallVector<mlir_ts::FieldInfo> restFields;
                for (auto &field : tupleType.getFields())
                {
                    if (!llvm::is_contained(names, field.id))
                    {
                        restFields.push_back(field);
                    }
                }

                return getTupleType(restFields);
            };

            mlir::Type restUnion;
            for (auto member : unionType.getTypes())
            {
                auto restType = restTypeOf(member);
                if (!restType || !isUnionToldApartByTag(location, unionType))
                {
                    emitError(location) << TSLANG_CODE(20755) << "the rest of a value of type '" << to_print(unionType)
                                        << "' can't be taken: narrow it to one of its types first";
                    return mlir::failure();
                }

                restUnion = restUnion ? getUnionType(location, restUnion, restType) : restType;
            }

            return mlirGenOfUnionMember(location, restUnion, init, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                auto rest = cast(location, restTypeOf(memberValue.getType()), memberValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(rest)
                return V(builder.create<mlir_ts::CastOp>(location, restUnion, V(rest)));
            }, genContext);
        }

        // filter all fields
        llvm::SmallVector<mlir_ts::FieldInfo> tupleFields;
        llvm::SmallVector<mlir_ts::FieldInfo> destTupleFields;
        if (mlir::succeeded(mth.getFields(init.getType(), tupleFields)))
        {
            for (auto fieldInfo : tupleFields)
            {
                if (std::find_if(names.begin(), names.end(), [&] (auto& item) { return item == fieldInfo.id; }) == names.end())
                {
                    // filter;
                    // (an interface's `a?: string` is stored so its absence is kept: read as a string, an absent one was a
                    // null field of the rest, a key of it, #2105)
                    if (isa<mlir_ts::InterfaceType>(init.getType()) && fieldInfo.isConditional
                        && !isa<mlir_ts::OptionalType, mlir_ts::AnyType>(fieldInfo.type))
                    {
                        fieldInfo.type = mlir_ts::OptionalType::get(fieldInfo.type);
                    }

                    destTupleFields.push_back(fieldInfo);
                }
            }
        }

        // an accessor is read, as a spread reads it (#2272: the rest kept it, `b: [Getter]`)
        auto accessorKey = [&](const mlir_ts::FieldInfo &field) -> StringRef {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            auto isAccessor = name && name.getValue().size() > 4
                && (name.getValue().starts_with("get_") || name.getValue().starts_with("set_"))
                && isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(field.type);
            return isAccessor ? name.getValue().substr(4) : StringRef();
        };
        // (and the methods of an interface: each is read, bound to the object it is of. Cast to a tuple of them, the interface was
        // refused, "can't cast", #2326)
        auto isMethodOfInterface = [&](const mlir_ts::FieldInfo &field) {
            return isa<mlir_ts::InterfaceType>(init.getType()) && field.type && mth.isAnyFunctionType(mth.stripOptionalType(field.type));
        };
        // (a class's object: the keys it has, its bases' too. Its layout was taken for them: `{ b, ...rest } = new C()` had a
        // `.vtbl` in the rest, and a base's fields under the name of the base, #2891)
        if (auto classType = dyn_cast<mlir_ts::ClassType>(init.getType()))
        {
            SmallVector<std::string> keys;
            forInFieldKeys(classType, keys);
            llvm::SmallVector<mlir_ts::FieldInfo> restFields;
            SmallVector<mlir::Value> restValues;
            for (auto &key : keys)
            {
                auto id = MLIRHelper::TupleFieldName(key, builder.getContext());
                if (llvm::is_contained(names, id))
                {
                    continue;
                }

                auto fieldValue = mlirGenPropertyAccessExpression(location, init, id, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                restFields.push_back({id, V(fieldValue).getType(), false, mlir_ts::AccessLevel::Public});
                restValues.push_back(V(fieldValue));
            }

            return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(restFields), restValues));
        }

        if (llvm::any_of(destTupleFields, isMethodOfInterface)
            || (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(init.getType())
                && llvm::any_of(tupleFields, [&](auto &field) { return !accessorKey(field).empty(); })))
        {
            llvm::SmallVector<mlir_ts::FieldInfo> restFields;
            SmallVector<mlir::Value> restValues;
            for (auto &field : destTupleFields)
            {
                auto fieldName = dyn_cast_or_null<mlir::StringAttr>(field.id);
                auto key = accessorKey(field);
                if (!fieldName || (!key.empty() && fieldName.getValue().starts_with("set_")) || fieldName.getValue() == CAPTURED_NAME)
                {
                    continue;
                }

                auto id = key.empty() ? field.id : MLIRHelper::TupleFieldName(key, builder.getContext());
                if (llvm::is_contained(names, id))
                {
                    continue;
                }

                auto fieldValue = mlirGenPropertyAccessExpression(location, init, id, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(fieldValue)
                restFields.push_back({id, V(fieldValue).getType(), false, mlir_ts::AccessLevel::Public});
                restValues.push_back(V(fieldValue));
                if (field.isConditional || isDeclaredOptionalField(field.id, field.type))
                {
                    declareOptionalField(id, V(fieldValue).getType());
                }
            }

            return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(restFields), restValues));
        }

        // create object
        subInitType = getTupleType(destTupleFields);
        CAST(subInit, location, subInitType, init, genContext);

        assert(subInit);

        return subInit; 
    }

    mlir::LogicalResult MLIRGenImpl::processDeclarationObjectBindingPattern(mlir::Location location, ObjectBindingPattern objectBindingPattern,
                                                VariableClass varClass,
                                                TypeValueInitFuncType func,
                                                const GenContext &genContext)
    {
        auto [typeRef, initRef, typeProvidedRef] = func(location, genContext);
        mlir::Type type = typeRef;
        mlir::Value init = initRef;
        //TypeProvided typeProvided = typeProvidedRef;

        // the value failed: its error is out already (each field read from no value crashed)
        if (!init)
        {
            return mlir::failure();
        }

        // a `T | undefined` of an object type (object-literal references): T's fields as a tuple, their defaults where it
        // has no value - as for a tuple's optional, whose empty value is a zeroed tuple; read through the object, a field
        // was read from no object
        if (auto optType = dyn_cast<mlir_ts::OptionalType>(init.getType()))
        {
            auto restType = objectTypesAsTuples(optType.getElementType());
            if (restType != optType.getElementType())
            {
                auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), init);
                auto ifOp = builder.create<mlir_ts::IfOp>(location, restType, hasValue, true);
                {
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                    mlir::Value value = builder.create<mlir_ts::ValueOp>(location, optType.getElementType(), init);
                    // (under -mm=own its fields read one by one out of the object, the strings copied - read out of the
                    // object they are its own, borrowed - into a tuple made as a literal is)
                    auto restTuple = dyn_cast<mlir_ts::TupleType>(restType);
                    auto objectType = dyn_cast<mlir_ts::ObjectType>(value.getType());
                    auto storageTuple = objectType ? dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
                    mlir::Value fieldsValue;
                    if (compileOptions.memoryModel == MemoryModelOwn && restTuple && storageTuple
                        && ownCanCopyFields(location, storageTuple, storageTuple)
                        && objectTypesAsTuples(storageTuple) == restTuple)
                    {
                        auto ref = builder.create<mlir_ts::CastOp>(location, mlir_ts::RefType::get(storageTuple), value);
                        auto fields = ownCopyFields(location, storageTuple, storageTuple, [&](unsigned index, mlir::Type fieldType) -> mlir::Value {
                            auto fieldRef = builder.create<mlir_ts::PropertyRefOp>(location, mlir_ts::RefType::get(fieldType), ref,
                                                                                    builder.getI32IntegerAttr(index));
                            return builder.create<mlir_ts::LoadOp>(location, fieldType, fieldRef);
                        });
                        fieldsValue = ownTupleOfFields(location, restTuple, fields);
                    }
                    else
                    {
                        auto asTuple = cast(location, restType, value, genContext);
                        if (asTuple.failed_or_no_value())
                        {
                            return mlir::failure();
                        }

                        fieldsValue = V(asTuple);
                    }

                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{fieldsValue});
                    builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                    auto defaultValue = builder.create<mlir_ts::DefaultOp>(location, restType);
                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{defaultValue});
                }

                if (type == init.getType())
                {
                    type = restType;
                }

                init = ifOp.getResult(0);
            }
        }

        for (auto objectBindingElement : objectBindingPattern->elements)
        {
            // (the parser sets no parents below a statement: narrowedFieldOfBindingSource walks up from the element)
            objectBindingElement->parent = objectBindingPattern;
            auto subValueFunc = [&] (mlir::Location location, const GenContext &genContext) {

                auto isSpreadBinding = !!objectBindingElement->dotDotDotToken;
                auto result = isSpreadBinding 
                    ? processDeclarationObjectBindingPatternSubPathSpread(location, objectBindingPattern, type, init, genContext)
                    : processDeclarationObjectBindingPatternSubPath(location, objectBindingElement, type, init, genContext);
                if (result.failed_or_no_value()) 
                {
                    return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No); 
                }                    

                auto value = V(result);
                return std::make_tuple(value.getType(), value, TypeProvided::No); 
            };

            // nested obj, objectBindingElement->propertyName -> name
            if (objectBindingElement->name == SyntaxKind::ObjectBindingPattern)
            {
                // the elements after it are declared too (`const { a: { x }, b } = o` declared no `b`)
                auto nestedPattern = objectBindingElement->name.as<ObjectBindingPattern>();
                if (mlir::failed(processDeclarationObjectBindingPattern(
                        location, nestedPattern, varClass, subValueFunc, genContext)))
                {
                    return mlir::failure();
                }

                continue;
            }

            if (mlir::failed(processDeclaration(
                    objectBindingElement, varClass, subValueFunc, genContext)))
            { 
                return mlir::failure();
            }
        }

        return mlir::success();;
    }

    // `const { C } = M` outside a function, where C is a class of the namespace or the module M: C is another name for it, as
    // `import C = M.C` makes it, and is left out of the pattern. (A global can't hold a class's name: "failed to legalize
    // operation 'ts.ClassRef'"; in a function the constant is the class already.)
    void MLIRGenImpl::bindClassesOfNamespace(VariableDeclaration item, VariableClass varClass)
    {
        if (varClass.type != VariableType::Const || varClass.isExport || item->name != SyntaxKind::ObjectBindingPattern
            || !item->initializer || item->initializer != SyntaxKind::Identifier)
        {
            return;
        }

        auto lookup = [&](StringRef name, auto &&find) {
            auto found = find(name);
            return found ? found : searchModules(name, find);
        };

        NamespaceInfo::TypePtr namespaceInfo;
        {
            MLIRNamespaceGuard outward(currentNamespace);
            auto name = MLIRHelper::getName(item->initializer.as<Identifier>());
            for (; currentNamespace && !namespaceInfo; currentNamespace = currentNamespace->parentNamespace)
            {
                namespaceInfo = lookup(name, [&](StringRef name) {
                    return getNamespaceMap().count(name) ? getNamespaceMap().lookup(name) : NamespaceInfo::TypePtr();
                });
            }
        }

        if (!namespaceInfo)
        {
            return;
        }

        auto pattern = item->name.as<ObjectBindingPattern>();
        NodeArray<BindingElement> others;
        for (auto element : pattern->elements)
        {
            ClassInfo::TypePtr classInfo;
            if (!element->dotDotDotToken && !element->initializer && element->name == SyntaxKind::Identifier
                && (!element->propertyName || element->propertyName == SyntaxKind::Identifier))
            {
                MLIRNamespaceGuard inNamespace(currentNamespace);
                currentNamespace = namespaceInfo;
                classInfo = lookup(element->propertyName ? MLIRHelper::getName(element->propertyName) : MLIRHelper::getName(element->name),
                                   [&](StringRef name) {
                                       return getClassesMap().count(name) ? getClassesMap().lookup(name) : ClassInfo::TypePtr();
                                   });
            }

            if (!classInfo)
            {
                others.push_back(element);
                continue;
            }

            getImportEqualsMap()[MLIRHelper::getName(element->name, stringAllocator)] = classInfo->fullName;
        }

        pattern->elements = others;
    }

    mlir::LogicalResult MLIRGenImpl::processDeclarationName(DeclarationName name, VariableClass varClass,
                            TypeValueInitFuncType func, const GenContext &genContext, bool showWarnings)
    {
        auto location = loc(name);

        if (name == SyntaxKind::ArrayBindingPattern)
        {
            auto arrayBindingPattern = name.as<ArrayBindingPattern>();
            return processDeclarationArrayBindingPattern(location, arrayBindingPattern, varClass, func, genContext);
        }
        else if (name == SyntaxKind::ObjectBindingPattern)
        {
            auto objectBindingPattern = name.as<ObjectBindingPattern>();
            return processDeclarationObjectBindingPattern(location, objectBindingPattern, varClass, func, genContext);
        }
        else
        {
            // name
            auto nameStr = MLIRHelper::getName(name);

            // `let { x } = { x: 1 }; x = 0.5;` (checkStoredInWholeNumber)
            Node element = name->parent;
            std::string elementKey;
            if (element && element == SyntaxKind::BindingElement)
            {
                elementKey = wholeNumberKey(element);
            }

            MLIRValueGuard<std::pair<std::string, std::string>> placesKeyGuard(
                declaredPlacesKey, elementKey.empty() ? declaredPlacesKey : std::make_pair(std::string(nameStr), elementKey));
            auto valueOf = func;
            if (!elementKey.empty() && wholeNumberPlaces->count({elementKey, std::string()}))
            {
                func = [&](mlir::Location location, const GenContext &genContext) {
                    auto [type, value, typeProvided] = valueOf(location, genContext);
                    if (value && isa<mlir::IntegerType, mlir::IndexType>(mth.stripLiteralType(value.getType())))
                    {
                        value = V(cast(location, getNumberType(), value, genContext));
                        type = getNumberType();
                    }

                    return std::make_tuple(type, value, typeProvided);
                };
            }

            // register
            auto varType = registerVariable(location, nameStr, false, varClass, func, genContext, showWarnings);
            if (!varType)
            {
                return mlir::failure();
            }

            if (varClass.isExport)
            {
                auto isConst = varClass.type == VariableType::Const || varClass.type == VariableType::ConstRef;
                addVariableDeclarationToExport(nameStr, currentNamespace, varType, isConst, varClass.dllName);
            }

            return mlir::success();
        }

        return mlir::failure();       
    }

    mlir::LogicalResult MLIRGenImpl::processDeclaration(NamedDeclaration item, VariableClass varClass,
                            TypeValueInitFuncType func, const GenContext &genContext, bool showWarnings)
    {
        if (item == SyntaxKind::OmittedExpression)
        {
            return mlir::success();
        }

        item->name->parent = item;
        return processDeclarationName(item->name, varClass, func, genContext, showWarnings);
    }

    // With strict null checks, `let v: number[] | string;` read before it is definitely assigned is TypeScript's
    // error TS2454 (USER RULING 2026-12-01: on the read; the declaration stays legal), for a union that owns heap
    // memory - the slot starts as its type's default (adjustLocalVariableType), which strict code may not see.
    // Other types keep reading what they did.
    mlir::LogicalResult MLIRGenImpl::checkUnionLetReadsBeforeAssignment(VariableDeclaration item, mlir::Type type)
    {
        auto found = unassignedLetReads.find(static_cast<void *>(item.instance.get()));
        if (found == unassignedLetReads.end() || found->second.reads.empty() || !isa<mlir_ts::UnionType>(type) ||
            !mth.ownsHeapMemory(loc(item), mth.wideStorageType(type)))
        {
            return mlir::success();
        }

        auto name = MLIRHelper::getName(item->name);
        for (auto read : found->second.reads)
        {
            emitError(loc(read)) << TSLANG_CODE(20756) << "variable '" << name << "' is used before being assigned";
        }

        return mlir::failure();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(VariableDeclaration item, VariableClass varClass, const GenContext &genContext)
    {
        // a local of the function generated, in a generator's next() too (InternalFlags::StackLocal)
        if ((item->internalFlags & InternalFlags::StackLocal) == InternalFlags::StackLocal && genContext.allocateVarsInContextThis)
        {
            GenContext localGenContext(genContext);
            localGenContext.allocateVarsInContextThis = false;
            return mlirGen(item, varClass, localGenContext);
        }

        if (auto taken = mlirGenRestOfFreshArray(item, varClass, genContext))
        {
            return *taken;
        }

        // `let x: any = 0; ... x = x + 1` (#2489): an `any` that only ever holds numbers is a `number`
        if (anyLocalHoldsNumbers(item, varClass, genContext))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto number = nf.createToken(SyntaxKind::NumberKeyword);
            number->pos = item->type->pos;
            number->_end = item->type->_end;
            item->type = number.as<TypeNode>();
        }

        // `let x: C;` written as a statement, with no value (not a local the compiler makes, nor one a destructuring
        // or a loop's head declares): -mm=own owns a class's or a string's (adjustLocalVariableType), and a union
        // that owns heap memory starts as its type's default in every model
        if (!genContext.declaringLetWithoutValue && !item->initializer &&
            item->type && varClass.type == VariableType::Let && item->name == SyntaxKind::Identifier && item->parent &&
            item->parent->parent && item->parent->parent == SyntaxKind::VariableStatement)
        {
            GenContext localGenContext(genContext);
            localGenContext.declaringLetWithoutValue = true;
            auto noted = unassignedLetReads.find(static_cast<void *>(item.instance.get()));
            localGenContext.letAssignedByLoopHead = noted != unassignedLetReads.end() && noted->second.assignedByLoopHead;
            return mlirGen(item, varClass, localGenContext);
        }

        auto location = loc(item);

        if (genContext.declaringLetWithoutValue && !genContext.dummyRun)
        {
            if (auto type = getType(item->type, genContext))
            {
                if (mlir::failed(checkUnionLetReadsBeforeAssignment(item, type)))
                {
                    return mlir::failure();
                }
            }
        }

        // `declare var { a, b: c } : Foo;`: an ambient pattern has no value to take apart; it declares each name, of
        // the type its field has (`Foo["a"]`), as `declare var a: Foo["a"]` would. A rest element (`...x`) or a
        // nested pattern declares nothing. It failed with "failed statement" alone.
        if (item->name == SyntaxKind::ObjectBindingPattern && !item->initializer && item->type
            && (varClass == VariableType::External || declarationMode))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            for (auto element : item->name.as<ObjectBindingPattern>()->elements)
            {
                if (element->dotDotDotToken || element->name != SyntaxKind::Identifier)
                {
                    continue;
                }

                Node keyNode = element->propertyName ? element->propertyName : element->name;
                std::string key;
                if (keyNode == SyntaxKind::Identifier)
                {
                    key = MLIRHelper::getName(keyNode.as<Identifier>());
                }
                else if (keyNode == SyntaxKind::StringLiteral)
                {
                    key = convertWideToUTF8(keyNode.as<ts::StringLiteral>()->text);
                }
                else
                {
                    continue;
                }

                Node keyLiteral = nf.createStringLiteral(convertUTF8toWide(key));
                auto fieldType = nf.createIndexedAccessTypeNode(item->type, nf.createLiteralTypeNode(keyLiteral));
                auto declaration = nf.createVariableDeclaration(element->name, undefined, fieldType, undefined);
                declaration->pos = element->pos;
                declaration->_end = element->_end;
                declaration->parent = item->parent;
                declaration->internalFlags = item->internalFlags;
                if (mlir::failed(mlirGen(declaration, varClass, genContext)))
                {
                    return mlir::failure();
                }
            }

            return mlir::success();
        }

        // `var [a], { b };` takes apart no value (TypeScript: "A destructuring declaration must have an initializer");
        // it failed with "failed statement" alone. A `for (const [k, v] of m)` declaration is given its value by the
        // loop, and is no statement's.
        if ((item->name == SyntaxKind::ObjectBindingPattern || item->name == SyntaxKind::ArrayBindingPattern)
            && !item->initializer && !(varClass == VariableType::External) && !declarationMode && item->parent
            && item->parent->parent && item->parent->parent == SyntaxKind::VariableStatement)
        {
            emitError(location) << TSLANG_CODE(20757) << "a destructuring declaration must have an initializer";
            return mlir::failure();
        }

#ifndef ANY_AS_DEFAULT
        auto isExternal = varClass == VariableType::External;
        if (declarationMode)
        {
            isExternal = true;
        }

        if (mth.isNoneType(item->type) && !item->initializer && !isExternal)
        {
            auto name = MLIRHelper::getName(item->name);
            emitError(loc(item)) << TSLANG_CODE(20758) << "type of variable '" << name
                                 << "' is not provided, variable must have type or initializer";
            return mlir::failure();
        }
#endif

        // `declare const c: any = 0`: an ambient variable is defined elsewhere, and code for its initializer had no
        // function to go in - it went into the module itself, and LLVM's translation crashed on it. tsc allows only
        // a string or numeric literal or a literal enum reference, with no type (TS1039, TS1254).
        if (varClass == VariableType::External && item->initializer)
        {
            auto initializer = item->initializer;
            auto isNumericOrStringLiteral = [](Expression expr) {
                if (expr == SyntaxKind::PrefixUnaryExpression
                    && expr.as<PrefixUnaryExpression>()->_operator == SyntaxKind::MinusToken)
                {
                    expr = expr.as<PrefixUnaryExpression>()->operand;
                }

                // ... or a literal enum member reference (`Bar.a`, `Bar['b']`)
                return expr == SyntaxKind::NumericLiteral || expr == SyntaxKind::StringLiteral
                    || expr == SyntaxKind::NoSubstitutionTemplateLiteral || expr == SyntaxKind::BigIntLiteral
                    || expr == SyntaxKind::PropertyAccessExpression || expr == SyntaxKind::ElementAccessExpression;
            };

            if (item->type || !isNumericOrStringLiteral(initializer))
            {
                emitError(loc(initializer)) << TSLANG_CODE(20759) << "initializers are not allowed in ambient contexts, except a string or "
                                               "numeric literal of a 'const' with no type";
                return mlir::failure();
            }
        }

        auto isConstVariable = varClass.type == VariableType::Const || varClass.type == VariableType::ConstRef
            || (item->internalFlags & InternalFlags::ForceConst) == InternalFlags::ForceConst
            || (item->internalFlags & InternalFlags::ForceConstRef) == InternalFlags::ForceConstRef;
        if (!item->type && item->initializer == SyntaxKind::ObjectLiteralExpression)
        {
            item->initializer->internalFlags |= InternalFlags::UntypedVariableInitializer;
        }

        if (!item->type && item->initializer && inferredPlacesHoldClosures())
        {
            auto initializer = stripParentheses(item->initializer);
            auto isFunction = initializer == SyntaxKind::ArrowFunction || initializer == SyntaxKind::FunctionExpression;
            markUntypedLiterals(item->initializer, !isFunction || !(isConstVariable || varClass.declaredConst || varClass.writtenOnce));
        }

        // `let total = 0` a `number` is written into is one, as if it said so (USER RULING 2026-12-31)
        std::pair<std::string, std::string> placesKey;
        if (!item->type && item->initializer && item->name == SyntaxKind::Identifier)
        {
            makeNumbers(item, item->initializer, item->type, genContext);
            placesKey = {MLIRHelper::getName(item->name.as<Identifier>()), wholeNumberKey(item)};
        }

        MLIRValueGuard<std::pair<std::string, std::string>> placesKeyGuard(declaredPlacesKey, placesKey);
        // (a variable declared inside the initializer has its own, or none)
        MLIRValueGuard<WrittenFunction> functionGuard(declaredConstFunction, isConstVariable ? writtenFunctionOf(item) : WrittenFunction());
        MLIRValueGuard<std::string> rejectedGuard(declaredRejectedPromise, rejectedPromises.contains(item.operator->())
            ? MLIRHelper::getName(item->name.as<Identifier>()) : std::string());
        MLIRValueGuard<std::string> typeOfGuard(declaredTypeOf,
            isConstVariable && item->initializer && item->name == SyntaxKind::Identifier
                    && stripParentheses(item->initializer) == SyntaxKind::TypeOfExpression
                ? MLIRHelper::getName(item->name.as<Identifier>()) : std::string());
        std::pair<std::string, std::vector<VariableDeclarationDOM::IntegerPlace>> integerPlaces;
        // (`for (const row of rows)`: an element of `rows`)
        Node elementOf = sourceFile ? usesOfSourceFile().elementOf.lookup(item.operator->()) : Node();
        if (!item->type && (!!item->initializer || !!elementOf) && item->name == SyntaxKind::Identifier)
        {
            integerPlaces.first = MLIRHelper::getName(item->name.as<Identifier>());
            integerPlaces.second = integerPlacesOfValue(elementOf ? elementOf : Node(item->initializer), wholeNumberKey(item));
            if (elementOf)
            {
                integerPlaces.second = placesWithin(integerPlaces.second, "[]");
            }
        }

        MLIRValueGuard<std::pair<std::string, std::vector<VariableDeclarationDOM::IntegerPlace>>> placesGuard(declaredIntegerPlaces, integerPlaces);
        // (asked before the variable is declared: in `let x = x0` the name of another one)
        auto wideningLiterals = [&]() -> unsigned {
            return !item->type && item->initializer && item->name == SyntaxKind::Identifier
                ? wideningLiteralsOf(item->initializer) : NoLiterals;
        };

        auto initFunc = [&](mlir::Location location, const GenContext &genContext) {
            // A module imported as source only declares what it defines, so a module-level
            // variable gets its type and no initializer code. Not a local: a function body is only
            // walked here to infer types (a dummy run, see mlirGenFunctionBody) and its IR is
            // discarded, so its initializers may produce real values - and must. A `const` binds
            // its name to that value, and a destructuring pattern reads its elements from it:
            // without one, reading the const failed with "can't resolve name" and destructuring
            // with "failed statement" or a crash.
            if (declarationMode && !genContext.funcOp)
            {
                auto [t, b, p] = evaluateTypeAndInit(item, genContext);
                // `export var y;` - no type, no value - is an `any`, as where the module is compiled itself (its
                // importer failed with "failed statement", TSLANG 191)
                if (!t && !item->type && !item->initializer)
                {
                    t = getAnyType();
                }

                // `export let g = null`: an `any`, as where the module is compiled itself (#1197)
                if (t && !p && isa<mlir_ts::NullType, mlir_ts::UndefinedType>(t)
                    && varClass.type != VariableType::Const && varClass.type != VariableType::ConstRef)
                {
                    t = getAnyType();
                }

                if (t && !p && !isConstVariable)
                {
                    t = widenLiterals(location, t, wideningLiterals());
                }

                return std::make_tuple(t, mlir::Value(), p ? TypeProvided::Yes : TypeProvided::No);
            }

            auto typeAndInit = getTypeAndInit(item, genContext);

            // A generic function value can only stay generic in a `const`, which binds the name to the
            // function itself. A `let`/`var` holds one function, instantiated with `any`. Kept generic,
            // a module variable named a function that was never instantiated (TSLANG 106) and a local
            // one crashed.
            // (a module's `const` too: it is a global, which holds one function - called through it, the generic
            // function's call was left with its type parameters, "failed to legalize 'ts.CallInternal'", #1922)
            // (an alias only, `const alias = check`: a generic written there, `const f = <T>(x: T) => x`, is the generic itself)
            auto moduleLevel = (!genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp)
                && item->initializer && stripParentheses(item->initializer) == SyntaxKind::Identifier;
            if (auto initValue = std::get<1>(typeAndInit);
                initValue && std::get<2>(typeAndInit) == TypeProvided::No
                && ((varClass.type != VariableType::Const && varClass.type != VariableType::ConstRef) || moduleLevel)
                && (item->internalFlags & InternalFlags::ForceConst) != InternalFlags::ForceConst
                && (item->internalFlags & InternalFlags::ForceConstRef) != InternalFlags::ForceConstRef
                && isGenericFunctionReference(initValue))
            {
                auto instantiated = instantiateGenericFunctionWithAny(location, initValue, genContext);
                if (instantiated.failed_or_no_value())
                {
                    return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No);
                }

                auto instantiatedValue = V(instantiated);
                return std::make_tuple(instantiatedValue.getType(), instantiatedValue, TypeProvided::No);
            }

            // `let k = C`: the class's value (a local `const` keeps the name of the class itself; a module one is a
            // global, which a class's name can't be stored in: "failed to legalize operation 'ts.ClassRef'",
            // TSLANG 172)
            auto isLocalConst = genContext.funcOp
                && (varClass.type == VariableType::Const || varClass.type == VariableType::ConstRef
                    || (item->internalFlags & InternalFlags::ForceConst) == InternalFlags::ForceConst
                    || (item->internalFlags & InternalFlags::ForceConstRef) == InternalFlags::ForceConstRef);
            if (auto initValue = std::get<1>(typeAndInit);
                initValue && std::get<2>(typeAndInit) == TypeProvided::No && !isLocalConst
                && varClass.type != VariableType::External && !declarationMode
                && initValue.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                auto classValue = classRefAsClassValue(location, initValue, genContext);
                if (classValue.failed_or_no_value())
                {
                    return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No);
                }

                return std::make_tuple(V(classValue).getType(), V(classValue), TypeProvided::No);
            }

            // `let x = null` / `let x = undefined`: TypeScript declares an `any` (an implicit, evolving any), so a later
            // `x = 5` holds a number (#1197). Typed `null`, the variable could hold nothing else: `x = 5` was refused
            // naming 'string', and into an `undefined` it was dropped. A `const` keeps its type: it holds that value.
            if (auto initValue = std::get<1>(typeAndInit);
                initValue && std::get<2>(typeAndInit) == TypeProvided::No && !declarationMode
                && varClass.type != VariableType::Const && varClass.type != VariableType::ConstRef
                && varClass.type != VariableType::External
                && (item->internalFlags & InternalFlags::ForceConst) != InternalFlags::ForceConst
                && (item->internalFlags & InternalFlags::ForceConstRef) != InternalFlags::ForceConstRef
                && isa<mlir_ts::NullType, mlir_ts::UndefinedType>(initValue.getType()))
            {
                auto anyValue = cast(location, getAnyType(), initValue, genContext);
                if (anyValue.failed_or_no_value())
                {
                    return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No);
                }

                return std::make_tuple(mlir::Type(getAnyType()), V(anyValue), TypeProvided::No);
            }

            // `let x = b ? 1.25 : 2.1` is a number, as `let x = 1.25` is: no type is written, so the values it starts as
            // are no restriction (#1763). It was `1.25 | 2.1`, and `x += 0.5` was refused
            if (auto initValue = std::get<1>(typeAndInit);
                initValue && std::get<2>(typeAndInit) == TypeProvided::No
                && (!isConstVariable || compileOptions.memoryModel != MemoryModelOwn
                                            && isa<mlir_ts::ArrayType>(initValue.getType()) && item->initializer
                                            && stripParentheses(item->initializer) == SyntaxKind::CallExpression))
            {
                // (a `const` of a call that makes an array: its elements are written later, `const g = Array.from(...)`.
                // Not under -mm=own, which takes the cast array for a second holder of it)
                auto widened = widenLiterals(location, initValue.getType(), wideningLiterals());
                // (`let n = a.length; n *= 1000000`)
                if (auto wide = widerThanLength(widened); wide && !isConstVariable)
                {
                    widened = wide;
                }

                if (widened != initValue.getType())
                {
                    auto widenedValue = cast(location, widened, initValue, genContext);
                    if (widenedValue.failed_or_no_value())
                    {
                        return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No);
                    }

                    return std::make_tuple(widened, V(widenedValue), TypeProvided::No);
                }
            }

            // `const K = Foo` of `type Foo = number` in a module: a type has no value for a global to hold (it was
            // "failed to legalize operation 'ts.TypeRef'"). `export default Foo` of an imported type exports no
            // value, as TypeScript emits none: its default is undefined
            if (auto initValue = std::get<1>(typeAndInit);
                initValue && std::get<2>(typeAndInit) == TypeProvided::No && !isLocalConst
                && varClass.type != VariableType::External && !declarationMode
                && initValue.getDefiningOp<mlir_ts::TypeRefOp>())
            {
                if ((item->internalFlags & InternalFlags::DefaultExport) == InternalFlags::DefaultExport)
                {
                    auto undefValue = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
                    return std::make_tuple(undefValue.getType(), V(undefValue), TypeProvided::No);
                }

                emitError(location) << TSLANG_CODE(20760) << "the type '" << to_print(initValue.getType()) << "' is not a value: it can't be stored in '"
                                    << MLIRHelper::getName(item->name) << "'";
                return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No);
            }

            if (varClass.isDynamicImport)
            {
                auto nameStr = varClass.dllName.empty()
                    ? concatFullNamespaceName(MLIRHelper::getName(item->name))
                    : varClass.dllName.str();
                auto fieldType = std::get<0>(typeAndInit);
                if (fieldType)
                {
                    auto dllVarName = V(mlirGenStringValue(location, nameStr, true));
                    auto referenceToStaticFieldOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(
                        location, getOpaqueType(), dllVarName);

                    // The variable is the library's own: the global holds its address, and every
                    // read and write goes through it (createVariableDeclaration makes the name
                    // indirect, globalVariableAccess loads through it). A copy loaded here was a
                    // snapshot of its value when the program started, which never saw what the
                    // library assigned to it later.
                    auto storageType = fieldType;
                    if (varClass.isBoxed)
                    {
                        // the library's storage is a single boxed pointer (ObjectType lowers to
                        // `ptr`) to the real data, not the data inline. See DeclarationPrinter.cpp's
                        // @boxed emission.
                        storageType = getObjectType(fieldType);
                    }
                    else if (auto funcType = dyn_cast<mlir_ts::FunctionType>(fieldType); funcType && !funcType.isCVarArg())
                    {
                        // an exported global holds a function as a hybrid one (adjustGlobalVariableType)
                        storageType = mlir_ts::HybridFunctionType::get(builder.getContext(), funcType);
                    }

                    auto refToStorage = cast(location, mlir_ts::RefType::get(storageType), referenceToStaticFieldOpaque, genContext);
                    if (refToStorage.failed_or_no_value())
                    {
                        return std::make_tuple(mlir::Type(), mlir::Value(), TypeProvided::No);
                    }

                    return std::make_tuple(V(refToStorage).getType(), V(refToStorage), TypeProvided::Yes);
                }
            }

            return typeAndInit;
        };

        auto valClassItem = varClass;
        if ((item->internalFlags & InternalFlags::ForceConst) == InternalFlags::ForceConst)
        {
            valClassItem = VariableType::Const;
        }

        if ((item->internalFlags & InternalFlags::ForceConstRef) == InternalFlags::ForceConstRef)
        {
            valClassItem = VariableType::ConstRef;
        }

        // a `const` function of the module, beside top-level code too, where the module's variables are made in the function
        // of that code: it is the function of its name, which the module's other functions call. As a local that reads
        // itself it was a variable of that code (`const g = (n: number): number => n ? g(n - 1) : 0`, #1715)
        auto isModuleFunctionConst = varClass.type == VariableType::Const && item->initializer
            && (item->initializer == SyntaxKind::ArrowFunction || item->initializer == SyntaxKind::FunctionExpression)
            && (!genContext.funcOp || genContext.rootFunctionConst && genContext.funcOp == genContext.rootStatementsFuncOp);

        auto isObjectPattern = !genContext.funcOp && item->name == SyntaxKind::ObjectBindingPattern;
        auto hadNames = isObjectPattern && item->name.as<ObjectBindingPattern>()->elements.size() > 0;
        if (isObjectPattern)
        {
            bindClassesOfNamespace(item, varClass);
        }

        if (hadNames && item->name.as<ObjectBindingPattern>()->elements.empty())
        {
            // every one a class of the namespace
            return mlir::success();
        }

        if (!genContext.funcOp && (item->name == SyntaxKind::ObjectBindingPattern || item->name == SyntaxKind::ArrayBindingPattern))
        {
            auto name = MLIRHelper::getAnonymousName(location, ".gc", "");
            auto fullInitGlobalFuncName = getFullNamespaceName(name);

            {
                mlir::OpBuilder::InsertionGuard insertGuard(builder);

                // create global construct
                valClassItem = VariableType::Var;
                valClassItem.blockScoped = varClass.isOfBlock();

                auto funcType = getFunctionType({}, {}, false);

                if (mlir::failed(mlirGenFunctionBody(location, name, fullInitGlobalFuncName, funcType,
                    [&](mlir::Location location, const GenContext &genContext) {
                        return processDeclaration(item, valClassItem, initFunc, genContext, true);
                    }, genContext)))
                {
                    return mlir::failure();
                }

                addGlobalConstructor(location, fullInitGlobalFuncName, /*afterGlobals=*/true);
            }
        }
        else if (mlir::Type selfReadType;
                 genContext.funcOp && !isModuleFunctionConst && !declarationMode && item->initializer
                 && item->name == SyntaxKind::Identifier
                 && (varClass.type == VariableType::Const || varClass.type == VariableType::Let
                     || varClass.type == VariableType::Var)
                 // (an untyped local's initializer is walked only when it is a function with its signature written:
                 // the walk recurses, and a long expression - `0 + 1 + ... + 999` - overflowed the stack)
                 && (!!item->type || !!(selfReadType = inferTypeOfInitializerReadingItself(item, varClass, genContext)))
                 && functionInInitializerReadsName(item->initializer, MLIRHelper::getName(item->name)))
        {
            // a local with a type written whose initializer has a function reading it (`const c: I = { m() {
            // return c.v; } }`, TSLANG 148): it is declared first, as a `let` of that type, and then given the
            // initializer, so the function captures the variable, not a value it does not have yet. With no type
            // written, a function's written signature is that type (`const f = (n: number): number => ... f(n - 1)`):
            // "can't resolve name: f" before (#1468)
            auto writtenType = item->type ? getType(item->type, genContext) : selfReadType;
            if (!writtenType)
            {
                return mlir::failure();
            }

            // a `const` arrow's name in its body is the arrow that runs, not this variable (declareSelf)
            if (namesOnlyItself(item, varClass, writtenType))
            {
                selfNamedArrows[item->initializer.operator->()] = {MLIRHelper::getName(item->name), writtenType};
                auto declared = processDeclaration(item, valClassItem, initFunc, genContext, true);
                selfNamedArrows.erase(item->initializer.operator->());
                if (mlir::failed(declared))
                {
                    return mlir::failure();
                }

                narrowByInitializer(location, item, genContext);
                return mlir::success();
            }

            auto declareOnly = [&](mlir::Location, const GenContext &) {
                return std::make_tuple(writtenType, mlir::Value(), TypeProvided::Yes);
            };

            VariableClass declaredFirstClass = varClass;
            declaredFirstClass.type = VariableType::Let;
            if (mlir::failed(processDeclaration(item, declaredFirstClass, declareOnly, genContext, true)))
            {
                return mlir::failure();
            }

            NodeFactory nf(NodeFactoryFlags::None);
            auto assignment = nf.createBinaryExpression(item->name, nf.createToken(SyntaxKind::EqualsToken), item->initializer);
            auto result = mlirGen(assignment, genContext);
            EXIT_IF_FAILED(result)

            // a `const` is assigned only here
            if (varClass.type == VariableType::Const)
            {
                if (auto declared = symbolTable.lookup(MLIRHelper::getName(item->name)); declared.second)
                {
                    declared.second->setConstAssignedOnce();
                }
            }
        }
        else
        {
            // a module variable with a type written is that type in its own initializer: a function there may
            // read it (`const a: { m(): number } = { m() { return a.v; } }`, TSLANG 148)
            GenContext declarationGenContext(genContext);
            declarationGenContext.globalWrittenType = mlir::Type();
            if (!genContext.funcOp && !declarationMode && item->type && item->initializer
                && item->name == SyntaxKind::Identifier)
            {
                declarationGenContext.globalWrittenType = getType(item->type, genContext);
            }
            // ...and one with no type written, an object literal with methods reading it, the type its methods take
            // for `this` (`const counter = { n: 0, inc() { counter.n++; ... } }`, #1468)
            else if ((!genContext.funcOp || isModuleFunctionConst) && !declarationMode && !item->type && item->initializer
                     && item->name == SyntaxKind::Identifier)
            {
                if (auto selfReadType = inferTypeOfInitializerReadingItself(item, varClass, genContext);
                    // (or a function whose signature is written, read by one in it: `const sum = (t: Tree): number => ...
                    // t.children.reduce((a, c) => a + sum(c), 0)`, #1608)
                    selfReadType
                    && functionInInitializerReadsName(item->initializer, MLIRHelper::getName(item->name)))
                {
                    // (a `const` function is the function of that name: it is known by it while its body is found, as one
                    // declared `function` is)
                    if (varClass.type == VariableType::Const
                        && (item->initializer == SyntaxKind::ArrowFunction || item->initializer == SyntaxKind::FunctionExpression))
                    {
                        item->initializer->internalFlags |= InternalFlags::NamesItselfInFunction;
                    }
                    else
                    {
                        declarationGenContext.globalWrittenType = selfReadType;
                    }
                }
            }

            auto constLiterals = isConstVariable ? wideningLiterals() : NoLiterals;
            if (mlir::failed(processDeclaration(item, valClassItem, initFunc, declarationGenContext, true)))
            {
                return mlir::failure();
            }

            // `const y = b ? 1.25 : 2.1; let x = y;`: x is a number too
            if (constLiterals != NoLiterals)
            {
                if (auto declaration = declarationOfVariable(MLIRHelper::getName(item->name)))
                {
                    declaration->setWideningLiterals(constLiterals);
                }
            }
        }

        narrowByInitializer(location, item, genContext);
        return mlir::success();
    }

    // `const [head, ...rows] = lines.map(l => l.split(","))` under -mm=own: the rest is an array of its own, which would
    // hold elements the first one owns ("a value that borrows an element cannot be stored", #2079). The first is made
    // for the pattern alone, so the rest is moved out of it: `const .all = ...; const rows = .all.splice(1, .all.length);
    // const [head] = .all;`. Only of an array's own `map` and `flatMap`, whose result is a new array: what another call
    // returns may be a borrow (`getItems()` of a field), which the splice would empty.
    std::optional<mlir::LogicalResult> MLIRGenImpl::mlirGenRestOfFreshArray(VariableDeclaration item, VariableClass varClass,
                                                                           const GenContext &genContext)
    {
        if (compileOptions.memoryModel != MemoryModelOwn || !genContext.funcOp || declarationMode || item->type || !item->initializer
            || item->name != SyntaxKind::ArrayBindingPattern)
        {
            return std::nullopt;
        }

        auto elements = item->name.as<ArrayBindingPattern>()->elements;
        if (elements.empty() || elements.back() != SyntaxKind::BindingElement)
        {
            return std::nullopt;
        }

        auto rest = elements.back().as<BindingElement>();
        auto initializer = stripParentheses(item->initializer);
        if (!rest->dotDotDotToken || rest->name != SyntaxKind::Identifier || initializer != SyntaxKind::CallExpression)
        {
            return std::nullopt;
        }

        auto callee = stripParentheses(initializer.as<CallExpression>()->expression);
        if (callee != SyntaxKind::PropertyAccessExpression)
        {
            return std::nullopt;
        }

        auto access = callee.as<PropertyAccessExpression>();
        auto method = MLIRHelper::getName(access->name);
        if ((method != "map" && method != "flatMap")
            || !isa_and_nonnull<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(evaluate(access->expression, genContext)))
        {
            return std::nullopt;
        }

        // (elements that are copied, a string's too, need no moving)
        auto arrayType = dyn_cast_if_present<mlir_ts::ArrayType>(evaluate(initializer, genContext));
        if (!arrayType
            || !isa<mlir_ts::ArrayType, mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(arrayType.getElementType()))
        {
            return std::nullopt;
        }

        auto location = loc(item);
        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = item->pos;
            node->_end = item->_end;
            return node;
        };
        auto arrayName = [&, name = stows(MLIRHelper::getAnonymousName(location, ".all", ""))]() {
            return placed(nf.createIdentifier(name));
        };
        auto declare = [&](BindingName name, Expression value) {
            auto declaration = placed(nf.createVariableDeclaration(name, undefined, undefined, value));
            declaration->parent = item->parent;
            return declaration;
        };

        if (mlir::failed(mlirGen(declare(arrayName().template as<BindingName>(), item->initializer), VariableType::Const, genContext)))
        {
            return mlir::failure();
        }

        NodeArray<Expression> arguments;
        arguments.push_back(placed(nf.createNumericLiteral(std::to_wstring(elements.size() - 1))));
        arguments.push_back(placed(nf.createPropertyAccessExpression(arrayName(), placed(nf.createIdentifier(S(LENGTH_FIELD_NAME))))));
        auto spliced = placed(nf.createCallExpression(
            placed(nf.createPropertyAccessExpression(arrayName(), placed(nf.createIdentifier(S("splice"))))), undefined, arguments));
        if (mlir::failed(mlirGen(declare(rest->name, spliced), varClass, genContext)))
        {
            return mlir::failure();
        }

        NodeArray<ArrayBindingElement> leading;
        for (size_t index = 0; index + 1 < elements.size(); index++)
        {
            leading.push_back(elements[index]);
        }

        if (leading.empty())
        {
            return mlir::success();
        }

        auto pattern = placed(nf.createArrayBindingPattern(leading));
        return mlirGen(declare(pattern.template as<BindingName>(), arrayName()), varClass, genContext);
    }

    // `let x: any = 0; for (...) x = x + 1; return <number>x;` (#2489): a local declared `any` that starts as a number
    // and is given only numbers made of numbers and itself is a number each time it is read. As an `any` each `+`
    // made a box for its result and one for the other operand, and found what the two are by their type names.
    // It is declared a `number` where nothing can tell: every use of the name in its function is one of
    //   - `x = E`, `x += E` (`-=`, `*=`, `/=`, `%=`, `**=`), `x++`, `x--` as a statement, E made of number literals,
    //     x, `+ - * / % **` and values cast to `number`;
    //   - a side of a comparison whose two sides are such;
    //   - a cast to `number`.
    // Anything else - a call given x, a member of it, a template, a function inside that names it, a result that
    // would be typed by it (`const y = x`, `return x`) - leaves it an `any`.
    bool MLIRGenImpl::anyLocalHoldsNumbers(VariableDeclaration item, VariableClass varClass, const GenContext &genContext)
    {
        if (!item->type || item->type != SyntaxKind::AnyKeyword || !item->initializer || item->name != SyntaxKind::Identifier ||
            !genContext.funcOp || declarationMode || genContext.funcOp == genContext.rootStatementsFuncOp ||
            (varClass.type != VariableType::Let && varClass.type != VariableType::Const))
        {
            return false;
        }

        auto key = static_cast<void *>(item.instance.get());
        if (auto asked = anyLocalsAsked.find(key); asked != anyLocalsAsked.end())
        {
            return asked->second;
        }

        auto &holds = anyLocalsAsked[key];
        holds = false;

        // the function it is declared in
        Node body = genContext.functionBody;
        if (!body)
        {
            return false;
        }

        auto name = MLIRHelper::getName(item->name.as<Identifier>());
        auto unwrapped = [&](Node node) {
            while (node == SyntaxKind::ParenthesizedExpression)
            {
                node = node.as<ParenthesizedExpression>()->expression;
            }

            return node;
        };
        auto isIt = [&](Node node) {
            node = unwrapped(node);
            return node == SyntaxKind::Identifier && MLIRHelper::getName(node.as<Identifier>()) == name;
        };

        std::function<bool(Node)> names = [&](Node node) -> bool {
            if (!node)
            {
                return false;
            }

            if (node == SyntaxKind::Identifier)
            {
                return MLIRHelper::getName(node.as<Identifier>()) == name;
            }

            auto found = false;
            ts::FuncT<> visitNode = [&](Node child) -> Node {
                found = found || names(child);
                return undefined;
            };
            ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> children) -> Node {
                for (auto child : children)
                {
                    found = found || names(child);
                }

                return undefined;
            };
            ts::forEachChild(node, visitNode, visitArray);
            return found;
        };

        auto ok = true;
        // (the declaration is one written in this body: not one the compiler makes, whose other uses are not all here)
        auto declared = false;
        std::function<void(Node)> walk;
        // a number made of number literals, the local and what is cast to a number
        std::function<bool(Node)> numeric = [&](Node node) -> bool {
            node = unwrapped(node);
            if (!node)
            {
                return false;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::NumericLiteral:
                return true;
            case SyntaxKind::Identifier:
                return isIt(node);
            case SyntaxKind::PrefixUnaryExpression: {
                auto unary = node.as<PrefixUnaryExpression>();
                return (unary->_operator == SyntaxKind::MinusToken || unary->_operator == SyntaxKind::PlusToken) &&
                       numeric(unary->operand);
            }
            case SyntaxKind::BinaryExpression: {
                auto binary = node.as<BinaryExpression>();
                switch ((SyntaxKind)binary->operatorToken)
                {
                case SyntaxKind::PlusToken:
                case SyntaxKind::MinusToken:
                case SyntaxKind::AsteriskToken:
                case SyntaxKind::SlashToken:
                case SyntaxKind::PercentToken:
                case SyntaxKind::AsteriskAsteriskToken:
                    return numeric(binary->left) && numeric(binary->right);
                default:
                    return false;
                }
            }
            case SyntaxKind::TypeAssertionExpression:
            case SyntaxKind::AsExpression: {
                TypeNode type = node == SyntaxKind::AsExpression ? node.as<AsExpression>()->type : node.as<TypeAssertion>()->type;
                Node of = node == SyntaxKind::AsExpression ? node.as<AsExpression>()->expression.as<Node>()
                                                           : node.as<TypeAssertion>()->expression.as<Node>();
                if (!type || type != SyntaxKind::NumberKeyword)
                {
                    return false;
                }

                if (!numeric(of))
                {
                    walk(of);
                }

                return true;
            }
            default:
                return false;
            }
        };

        // (as a statement its value is used nowhere: what it would be typed as does not matter)
        Node statement;

        walk = [&](Node node) {
            if (!node || !ok)
            {
                return;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Identifier:
                if (isIt(node))
                {
                    ok = false;
                }

                return;
            case SyntaxKind::ExpressionStatement:
                statement = node.as<ExpressionStatement>()->expression;
                break;
            case SyntaxKind::ForStatement:
                statement = node.as<ForStatement>()->incrementor;
                break;
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::Constructor:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::ClassExpression:
                // (a function inside that names it reads or writes it some other time)
                if (names(node))
                {
                    ok = false;
                    return;
                }

                break;
            case SyntaxKind::VariableDeclaration: {
                auto declaration = node.as<VariableDeclaration>();
                if (declaration->name == SyntaxKind::Identifier)
                {
                    // (another of the name)
                    if (declaration != item && isIt(declaration->name))
                    {
                        ok = false;
                        return;
                    }

                    walk(declaration->type);
                    if (declaration == item)
                    {
                        declared = true;
                        if (!numeric(declaration->initializer) || names(declaration->initializer))
                        {
                            ok = false;
                        }
                    }
                    else
                    {
                        walk(declaration->initializer);
                    }

                    return;
                }

                break;
            }
            case SyntaxKind::Parameter:
                if (names(node))
                {
                    ok = false;
                    return;
                }

                break;
            case SyntaxKind::PrefixUnaryExpression:
            case SyntaxKind::PostfixUnaryExpression: {
                auto isPrefix = node == SyntaxKind::PrefixUnaryExpression;
                auto operation = isPrefix ? (SyntaxKind)node.as<PrefixUnaryExpression>()->_operator
                                          : (SyntaxKind)node.as<PostfixUnaryExpression>()->_operator;
                Node operand = isPrefix ? node.as<PrefixUnaryExpression>()->operand.as<Node>()
                                        : node.as<PostfixUnaryExpression>()->operand.as<Node>();
                if ((operation == SyntaxKind::PlusPlusToken || operation == SyntaxKind::MinusMinusToken) && isIt(operand))
                {
                    ok = unwrapped(statement) == node;
                    return;
                }

                break;
            }
            case SyntaxKind::BinaryExpression: {
                auto binary = node.as<BinaryExpression>();
                switch ((SyntaxKind)binary->operatorToken)
                {
                case SyntaxKind::EqualsToken:
                case SyntaxKind::PlusEqualsToken:
                case SyntaxKind::MinusEqualsToken:
                case SyntaxKind::AsteriskEqualsToken:
                case SyntaxKind::SlashEqualsToken:
                case SyntaxKind::PercentEqualsToken:
                case SyntaxKind::AsteriskAsteriskEqualsToken:
                    if (isIt(binary->left))
                    {
                        ok = unwrapped(statement) == node && numeric(binary->right);
                        return;
                    }

                    break;
                case SyntaxKind::LessThanToken:
                case SyntaxKind::GreaterThanToken:
                case SyntaxKind::LessThanEqualsToken:
                case SyntaxKind::GreaterThanEqualsToken:
                case SyntaxKind::EqualsEqualsToken:
                case SyntaxKind::ExclamationEqualsToken:
                case SyntaxKind::EqualsEqualsEqualsToken:
                case SyntaxKind::ExclamationEqualsEqualsToken:
                    if ((names(binary->left) || names(binary->right)) && numeric(binary->left) && numeric(binary->right))
                    {
                        return;
                    }

                    break;
                default:
                    break;
                }

                break;
            }
            case SyntaxKind::TypeAssertionExpression:
            case SyntaxKind::AsExpression:
                if (numeric(node))
                {
                    return;
                }

                break;
            default:
                break;
            }

            ts::FuncT<> visitNode = [&](Node child) -> Node {
                walk(child);
                return undefined;
            };
            ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> children) -> Node {
                for (auto child : children)
                {
                    walk(child);
                }

                return undefined;
            };
            ts::forEachChild(node, visitNode, visitArray);
        };

        walk(body);
        holds = ok && declared;
        return holds;
    }

    // `let w: number | string = 1; w += 1`: a local declared with a union is what it starts as, until it is given
    // another value, as `w = 1` narrows it (renarrowAfterAssignment, #2088)
    void MLIRGenImpl::narrowByInitializer(mlir::Location location, VariableDeclaration item, const GenContext &genContext)
    {
        if (!item->type || !item->initializer || item->name != SyntaxKind::Identifier || !genContext.funcOp || declarationMode
            || genContext.allocateVarsInContextThis || genContext.funcOp == genContext.rootStatementsFuncOp)
        {
            return;
        }

        // (a literal or a name only, whose type is asked for without making anything: a function or an object would be
        // made a second time)
        auto initializer = stripParentheses(item->initializer);
        auto operand = initializer == SyntaxKind::PrefixUnaryExpression ? initializer.as<PrefixUnaryExpression>()->operand : initializer;
        switch ((SyntaxKind)operand)
        {
        case SyntaxKind::NumericLiteral:
        case SyntaxKind::StringLiteral:
        case SyntaxKind::NoSubstitutionTemplateLiteral:
        case SyntaxKind::BigIntLiteral:
        case SyntaxKind::TrueKeyword:
        case SyntaxKind::FalseKeyword:
        case SyntaxKind::Identifier:
            break;
        default:
            return;
        }

        auto name = MLIRHelper::getName(item->name);
        auto declared = symbolTable.lookup(name);
        if (!declared.first || !declared.second)
        {
            return;
        }

        auto place = declared.second->getBoxType() ? placeInBox(location, declared) : declared.first;
        auto referenceType = declared.second->getReadWriteAccess() ? dyn_cast<mlir_ts::RefType>(place.getType()) : mlir_ts::RefType();
        auto unionType = dyn_cast<mlir_ts::UnionType>(referenceType ? referenceType.getElementType() : place.getType());
        if (!unionType)
        {
            return;
        }

        // (a name is read as the variable takes it: one a call may have changed since its test is as declared, readsAsDeclared)
        GenContext initializerGenContext(genContext);
        if (initializer == SyntaxKind::Identifier)
        {
            initializerGenContext.receiverType = unionType;
        }

        auto givenType = evaluate(initializer, initializerGenContext);
        if (!givenType)
        {
            return;
        }

        if (referenceType)
        {
            renarrowAfterAssignment(location, name, builder.create<mlir_ts::LoadOp>(location, unionType, place), givenType,
                                    genContext);
            return;
        }

        // a `const`, the value itself
        givenType = mth.wideStorageType(givenType);
        if (mth.isNumericType(givenType) && !llvm::is_contained(unionType.getTypes(), givenType))
        {
            givenType = getNumberType();
        }

        if (llvm::is_contained(unionType.getTypes(), givenType) && !isa<mlir_ts::NullType, mlir_ts::UndefinedType>(givenType))
        {
            (void)addSafeCastStatement(location, name, declared.first, givenType, false, nullptr, genContext);
        }
    }
    // The type of an object literal that is the initializer of a variable named `name` read in it (#1468, #1475): one
    // with a method or an accessor is the object type named for the literal, which its methods take for `this`; one
    // without is the tuple of its fields, where a field holding such a literal (`const a = { b: { get foo() { return
    // a.foo; } }, foo: '' }`) is that literal's type, and any other the widened type of its value, as the literal's own
    // field is (addObjectFieldInfo). Null when a field's type can't be known so: a function or a computed name reading
    // the variable, a spread, a shorthand.
    mlir::Type MLIRGenImpl::selfReadObjectLiteralType(ObjectLiteralExpression objectLiteral, StringRef name,
                                                      const GenContext &genContext)
    {
        auto unwrap = [](Node value) {
            while (value == SyntaxKind::ParenthesizedExpression)
            {
                value = value.as<ParenthesizedExpression>()->expression;
            }

            return value;
        };

        auto hasOwnMethod = [](ObjectLiteralExpression literal) {
            return llvm::any_of(literal->properties, [](ObjectLiteralElementLike property) {
                return property == SyntaxKind::MethodDeclaration || property == SyntaxKind::GetAccessor
                       || property == SyntaxKind::SetAccessor;
            });
        };

        if (hasOwnMethod(objectLiteral))
        {
            auto literalName = MLIRHelper::getAnonymousName(loc_check(objectLiteral), ".obj", getFullNamespaceName());
            return getObjectType(getObjectStorageType(mlir::FlatSymbolRefAttr::get(builder.getContext(), literalName)));
        }

        // (a literal with methods somewhere in its fields' literals, looked for in the literals alone: nothing else
        // of a literal without one is walked or evaluated - every untyped global's initializer comes here)
        std::function<bool(ObjectLiteralExpression)> holdsMethods = [&](ObjectLiteralExpression literal) {
            if (hasOwnMethod(literal))
            {
                return true;
            }

            return llvm::any_of(literal->properties, [&](ObjectLiteralElementLike property) {
                if (property != SyntaxKind::PropertyAssignment)
                {
                    return false;
                }

                auto value = unwrap(property.as<PropertyAssignment>()->initializer);
                return value == SyntaxKind::ObjectLiteralExpression && holdsMethods(value.as<ObjectLiteralExpression>());
            });
        };

        if (!holdsMethods(objectLiteral))
        {
            return mlir::Type();
        }

        // ...and one of them reads the variable
        auto readsName = llvm::any_of(objectLiteral->properties, [&](ObjectLiteralElementLike property) {
            if (property != SyntaxKind::PropertyAssignment)
            {
                return false;
            }

            auto value = unwrap(property.as<PropertyAssignment>()->initializer);
            return value == SyntaxKind::ObjectLiteralExpression && holdsMethods(value.as<ObjectLiteralExpression>())
                   && functionInInitializerReadsName(value, name.str());
        });
        if (!readsName)
        {
            return mlir::Type();
        }

        SmallVector<mlir_ts::FieldInfo> fields;
        for (auto property : objectLiteral->properties)
        {
            if (property != SyntaxKind::PropertyAssignment)
            {
                return mlir::Type();
            }

            auto propertyAssignment = property.as<PropertyAssignment>();
            if (propertyAssignment->name == SyntaxKind::ComputedPropertyName)
            {
                return mlir::Type();
            }

            auto value = unwrap(propertyAssignment->initializer);
            mlir::Type fieldType;
            if (value == SyntaxKind::ObjectLiteralExpression && holdsMethods(value.as<ObjectLiteralExpression>()))
            {
                fieldType = selfReadObjectLiteralType(value.as<ObjectLiteralExpression>(), name, genContext);
            }
            else if (value == SyntaxKind::FunctionExpression || value == SyntaxKind::ArrowFunction
                     || value == SyntaxKind::ClassExpression)
            {
                // (a function made to find its type would stay behind, named as the literal's own is)
                return mlir::Type();
            }
            else
            {
                // (its errors are the literal's, reported when it is made; one reading the variable gives no type)
                mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
                fieldType = evaluate(propertyAssignment->initializer, genContext);
                if (fieldType)
                {
                    fieldType = mth.wideStorageType(fieldType);
                }
            }

            auto fieldId = TupleFieldName(propertyAssignment->name, genContext);
            if (!fieldType || !fieldId)
            {
                return mlir::Type();
            }

            fields.push_back(mlir_ts::FieldInfo{fieldId, fieldType, false, mlir_ts::AccessLevel::Public});
        }

        return getTupleType(fields);
    }

    // Is it a `const` whose initializer is a function that names it in its body (declareSelf)? Not one the function is adapted to
    // the type of (its own would be another function), and not under -mm=own, where the variable owns the closure
    bool MLIRGenImpl::namesOnlyItself(VariableDeclaration item, VariableClass varClass, mlir::Type writtenType)
    {
        if (varClass.type != VariableType::Const || compileOptions.memoryModel == MemoryModelOwn
            || !isa_and_nonnull<mlir_ts::HybridFunctionType>(writtenType)
            || (item->initializer != SyntaxKind::ArrowFunction && item->initializer != SyntaxKind::FunctionExpression))
        {
            return false;
        }

        auto function = item->initializer.as<FunctionLikeDeclarationBase>();
        if (function->asteriskToken || (function == SyntaxKind::FunctionExpression && function->name))
        {
            return false;
        }

        if (item->type
            && (item->type != SyntaxKind::FunctionType || function->type
                || item->type.as<FunctionTypeNode>()->parameters.size() != function->parameters.size()
                || llvm::any_of(function->parameters, [](auto parameter) { return (bool)parameter->type || (bool)parameter->initializer; })))
        {
            return false;
        }

        return !selfMentionsOf(function, MLIRHelper::getName(item->name)).other;
    }

    // The type of a local's initializer that has a function reading the local (#1468), when its signature gives it
    // whole: an arrow or a function expression with every parameter's type and its result's written (`const f = (n:
    // number): number => n <= 0 ? 0 : n + f(n - 1)`) is the function type written so, as TypeScript reads it - its body
    // is not needed. Null for anything else (left to the declaration as it is: an object literal whose method reads
    // the local, a result to infer from a body that reads the local).
    mlir::Type MLIRGenImpl::inferTypeOfInitializerReadingItself(VariableDeclaration item, VariableClass varClass,
                                                                 const GenContext &genContext)
    {
        // (as it is, in parentheses or checked by `satisfies`, which leaves its type as it is)
        Node initializer = item->initializer;
        while (initializer == SyntaxKind::ParenthesizedExpression || initializer == SyntaxKind::SatisfiesExpression)
        {
            if (initializer == SyntaxKind::ParenthesizedExpression)
            {
                initializer = initializer.as<ParenthesizedExpression>()->expression;
            }
            else
            {
                initializer = initializer.as<SatisfiesExpression>()->expression;
            }
        }

        // `const f = ((n: number) => ... f(n - 1) ...) as T`: a T (#1751)
        if (initializer == SyntaxKind::AsExpression || initializer == SyntaxKind::TypeAssertionExpression)
        {
            TypeNode assertedType = initializer == SyntaxKind::AsExpression ? initializer.as<AsExpression>()->type
                                                                            : initializer.as<TypeAssertion>()->type;
            auto asserted = withoutAssertions(initializer);
            if (assertedType == SyntaxKind::TypeReference && MLIRHelper::getName(assertedType.as<TypeReferenceNode>()->typeName) == "const"
                || asserted != SyntaxKind::ArrowFunction && asserted != SyntaxKind::FunctionExpression
                || !functionInInitializerReadsName(initializer, MLIRHelper::getName(item->name)))
            {
                return mlir::Type();
            }

            return getType(assertedType, genContext);
        }

        // An object literal with a method or an accessor (`const counter = { n: 0, inc() { counter.n++; ... } }`,
        // `const a = { prop: 42, get self() { return a; } }`) is the type its own methods take for `this`: the
        // object type named for the literal (mlirGen of ObjectLiteralExpression), whose fields are set before the
        // methods' bodies are made. The local declared as it reads in them as `this` does.
        if (initializer == SyntaxKind::ObjectLiteralExpression)
        {
            return selfReadObjectLiteralType(initializer.as<ObjectLiteralExpression>(), MLIRHelper::getName(item->name),
                                             genContext);
        }

        // `const id = setInterval(() => { ... clearInterval(id); }, 5)`: the result of a function the call names, its type
        // declared and not generic (#1824; "can't resolve name: id" before)
        if (initializer == SyntaxKind::CallExpression)
        {
            auto callExpression = initializer.as<CallExpression>();
            auto callee = stripParentheses(callExpression->expression);
            if ((callee != SyntaxKind::Identifier && callee != SyntaxKind::PropertyAccessExpression)
                || !functionInInitializerReadsName(initializer, MLIRHelper::getName(item->name)))
            {
                return mlir::Type();
            }

            auto calleeType = evaluate(callExpression->expression, genContext);
            if (calleeType && mth.isAnyFunctionType(calleeType) && !mth.isGenericType(calleeType) && callExpression->typeArguments.size() == 0)
            {
                auto results = mth.getReturnsFromFuncRef(calleeType);
                return results.size() == 1 && !isa<mlir_ts::VoidType>(results.front()) ? results.front() : mlir::Type();
            }

            // `const off = this.on(kind, () => { off(); ... })` of a generic `on<K>`: what the call gives, the name being an `any`
            // in it while that is found (#2989)
            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto node) {
                node->pos = item->initializer->pos;
                node->_end = item->initializer->_end;
                return node;
            };
            NodeArray<ParameterDeclaration> parameters;
            parameters.push_back(placed(nf.createParameterDeclaration(undefined, undefined, item->name, undefined,
                                                                      nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>())));
            auto giving = placed(nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                        nf.createToken(SyntaxKind::EqualsGreaterThanToken), callExpression));
            auto givingType = evaluate(giving.as<Expression>(), genContext);
            if (!givingType || !mth.isAnyFunctionType(givingType))
            {
                return mlir::Type();
            }

            auto results = mth.getReturnsFromFuncRef(givingType);
            return results.size() == 1 && results.front() && !isa<mlir_ts::VoidType, mlir_ts::NeverType>(results.front())
                    && !mth.isNoneType(results.front()) && !mth.isGenericType(results.front())
                ? results.front() : mlir::Type();
        }

        if (initializer != SyntaxKind::ArrowFunction && initializer != SyntaxKind::FunctionExpression)
        {
            return mlir::Type();
        }

        auto function = initializer.as<FunctionLikeDeclarationBase>();
        // `const go = (n: number) => { if (n > 0) go(n - 1); }`: no result written, and none returned: void (#1750)
        TypeNode resultType = function->type;
        if (!resultType && function->body == SyntaxKind::Block)
        {
            auto returnsValue = false;
            FilterVisitorSkipFuncsAST<ReturnStatement> returns(SyntaxKind::ReturnStatement, [&](auto returnStatement) {
                returnsValue |= !!returnStatement->expression;
            });
            returns.visit(function->body);
            if (!returnsValue)
            {
                NodeFactory voidFactory(NodeFactoryFlags::None);
                resultType = voidFactory.createToken(SyntaxKind::VoidKeyword);
                // (an async one's: a promise of nothing)
                if (hasModifier(function, SyntaxKind::AsyncKeyword))
                {
                    NodeArray<TypeNode> typeArguments;
                    typeArguments.push_back(resultType);
                    resultType = voidFactory.createTypeReferenceNode(voidFactory.createIdentifier(S("Promise")), typeArguments);
                }
            }
        }

        if (!resultType || (function->typeParameters && function->typeParameters.size() > 0)
            || function->asteriskToken)
        {
            return mlir::Type();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<ParameterDeclaration> parameters;
        for (auto parameter : function->parameters)
        {
            // (`d = 0` is a number, as `d: number = 0` is, #2248)
            if (!parameter->type && parameter->initializer && !parameter->dotDotDotToken)
            {
                auto kind = (SyntaxKind)parameter->initializer;
                auto typeKind = kind == SyntaxKind::NumericLiteral ? SyntaxKind::NumberKeyword
                    : kind == SyntaxKind::StringLiteral ? SyntaxKind::StringKeyword
                    : kind == SyntaxKind::TrueKeyword || kind == SyntaxKind::FalseKeyword ? SyntaxKind::BooleanKeyword
                    : SyntaxKind::Unknown;
                if (typeKind != SyntaxKind::Unknown)
                {
                    parameter = nf.createParameterDeclaration(parameter->modifiers, undefined, parameter->name, undefined,
                                                              nf.createToken(typeKind).as<TypeNode>(), parameter->initializer);
                }
            }

            if (!parameter->type)
            {
                return mlir::Type();
            }

            // a parameter with a default value is an optional one to a caller (`(k: number, a: number = 0)` is
            // `(k: number, a?: number) => ...`), as the function's own type has it
            if (parameter->initializer && !parameter->questionToken && !parameter->dotDotDotToken)
            {
                parameter = nf.createParameterDeclaration(parameter->modifiers, undefined, parameter->name,
                                                          nf.createToken<QuestionToken>(SyntaxKind::QuestionToken),
                                                          parameter->type, undefined);
            }

            parameters.push_back(parameter);
        }

        auto signature = nf.createFunctionTypeNode(undefined, parameters, resultType);
        return getType(signature, genContext);
    }
    // An object literal of constants only (`{ a: 1, b: "x", c: { d: true } }`): what a `const` folds into a constant
    // `{} as T`, `<T>{}`, `({})`: the literal
    Node MLIRGenImpl::withoutAssertions(Node node)
    {
        while (true)
        {
            if (node == SyntaxKind::ParenthesizedExpression)
            {
                node = node.as<ParenthesizedExpression>()->expression;
            }
            else if (node == SyntaxKind::AsExpression)
            {
                node = node.as<AsExpression>()->expression;
            }
            else if (node == SyntaxKind::TypeAssertionExpression)
            {
                node = node.as<TypeAssertion>()->expression;
            }
            else
            {
                return node;
            }
        }
    }

    bool MLIRGenImpl::isConstantObjectLiteral(Node node)
    {
        if (node != SyntaxKind::ObjectLiteralExpression)
        {
            return false;
        }

        for (auto property : node.as<ObjectLiteralExpression>()->properties)
        {
            if (property != SyntaxKind::PropertyAssignment)
            {
                return false;
            }

            Node value = property.as<PropertyAssignment>()->initializer;
            if (value == SyntaxKind::PrefixUnaryExpression
                && value.as<PrefixUnaryExpression>()->_operator == SyntaxKind::MinusToken)
            {
                value = value.as<PrefixUnaryExpression>()->operand;
            }

            if (!(value == SyntaxKind::NumericLiteral || value == SyntaxKind::StringLiteral
                  || value == SyntaxKind::NoSubstitutionTemplateLiteral || value == SyntaxKind::TrueKeyword
                  || value == SyntaxKind::FalseKeyword || value == SyntaxKind::NullKeyword
                  || isConstantObjectLiteral(value)))
            {
                return false;
            }
        }

        return true;
    }

    // The variable whose field or element `node` writes - `name.f = v`, `name[k] op= v`, `name.n++`, `delete name.f`,
    // `Object.assign(name, ...)` - into `written`, and the one it assigns itself into `assigned`
    void MLIRGenImpl::addNamesWritten(Node node, llvm::StringSet<> &written, llvm::StringSet<> &assigned)
    {
        auto addName = [](Node name, llvm::StringSet<> &names) {
            if (name && name == SyntaxKind::Identifier)
            {
                names.insert(MLIRHelper::getName(name.as<Identifier>()));
            }
        };

        // `name.f`, `name[k]`, `(name).f`
        auto addThroughName = [&](Node place) {
            while (place == SyntaxKind::ParenthesizedExpression)
            {
                place = place.as<ParenthesizedExpression>()->expression;
            }

            if (place == SyntaxKind::PropertyAccessExpression)
            {
                addName(place.as<PropertyAccessExpression>()->expression, written);
            }
            else if (place == SyntaxKind::ElementAccessExpression)
            {
                addName(place.as<ElementAccessExpression>()->expression, written);
            }
        };

        if (node == SyntaxKind::BinaryExpression)
        {
            auto binary = node.as<BinaryExpression>();
            SyntaxKind op = binary->operatorToken;
            if (isAssignmentOperator(op) || op == SyntaxKind::BarBarEqualsToken
                || op == SyntaxKind::AmpersandAmpersandEqualsToken || op == SyntaxKind::QuestionQuestionEqualsToken)
            {
                addThroughName(binary->left);
                addName(binary->left, assigned);
            }
        }
        else if (node == SyntaxKind::PrefixUnaryExpression)
        {
            addThroughName(node.as<PrefixUnaryExpression>()->operand);
        }
        else if (node == SyntaxKind::PostfixUnaryExpression)
        {
            addThroughName(node.as<PostfixUnaryExpression>()->operand);
        }
        else if (node == SyntaxKind::DeleteExpression)
        {
            addThroughName(node.as<DeleteExpression>()->expression);
        }
        // `Object.assign(name, ...)` writes its fields too (mlirGenObjectAssignFields)
        else if (node == SyntaxKind::CallExpression)
        {
            auto call = node.as<CallExpression>();
            if (call->expression == SyntaxKind::PropertyAccessExpression && call->arguments.size() > 0)
            {
                auto access = call->expression.as<PropertyAccessExpression>();
                if (access->expression == SyntaxKind::Identifier
                    && MLIRHelper::getName(access->expression.as<Identifier>()) == "Object"
                    && MLIRHelper::getName(access->name) == "assign")
                {
                    addName(call->arguments.front(), written);
                }
            }
        }
    }

    // `name[0] = v`, `name.p.x++`, `[name[0], other] = ...`: does `scope`, a function or with none the file, write a part
    // of what `name` holds, at any depth. By name: another variable of that name counts
    bool MLIRGenImpl::writesThroughConst(Node scope, StringRef name)
    {
        auto written = false;
        // `const t = h[0]; h[0][1] = v;`: written through the place `t` was read from, which `t` is another name of
        SmallVector<Expression, 2> readFrom;
        auto isPartOfName = [&](Node place) {
            auto inside = false;
            while (place)
            {
                if (inside && llvm::any_of(readFrom, [&](Expression from) { return isSamePlaceExpression(from, place.as<Expression>()); }))
                {
                    return true;
                }

                if (place == SyntaxKind::ParenthesizedExpression)
                {
                    place = place.as<ParenthesizedExpression>()->expression;
                }
                else if (place == SyntaxKind::NonNullExpression)
                {
                    place = place.as<NonNullExpression>()->expression;
                }
                else if (place == SyntaxKind::PropertyAccessExpression)
                {
                    place = place.as<PropertyAccessExpression>()->expression;
                    inside = true;
                }
                else if (place == SyntaxKind::ElementAccessExpression)
                {
                    place = place.as<ElementAccessExpression>()->expression;
                    inside = true;
                }
                else
                {
                    break;
                }
            }

            return inside && place == SyntaxKind::Identifier && MLIRHelper::getName(place.as<Identifier>()) == name;
        };

        auto check = [&](Node node) {
            if (written)
            {
                return false;
            }

            if (node == SyntaxKind::BinaryExpression)
            {
                auto binary = node.as<BinaryExpression>();
                SyntaxKind op = binary->operatorToken;
                if (op >= SyntaxKind::FirstAssignment && op <= SyntaxKind::LastAssignment)
                {
                    // (a destructuring's targets are inside its pattern)
                    ts::visitPreorder(binary->left, [&](Node target) {
                        written = written || isPartOfName(target);
                        return !written;
                    });
                }
            }
            else if (node == SyntaxKind::PrefixUnaryExpression)
            {
                auto unary = node.as<PrefixUnaryExpression>();
                written = (unary->_operator == SyntaxKind::PlusPlusToken || unary->_operator == SyntaxKind::MinusMinusToken)
                          && isPartOfName(unary->operand);
            }
            else if (node == SyntaxKind::PostfixUnaryExpression)
            {
                written = isPartOfName(node.as<PostfixUnaryExpression>()->operand);
            }

            return !written;
        };

        auto visitAll = [&](llvm::function_ref<bool(Node)> visitNode) {
            if (scope)
            {
                ts::visitPreorder(scope, visitNode);
            }
            else if (sourceFile)
            {
                for (auto statement : sourceFile->statements)
                {
                    ts::visitPreorder(statement, visitNode);
                }
            }
        };

        visitAll([&](Node node) {
            if (node == SyntaxKind::VariableDeclaration)
            {
                auto declaration = node.as<VariableDeclaration>();
                if (declaration->name == SyntaxKind::Identifier && MLIRHelper::getName(declaration->name.as<Identifier>()) == name
                    && (declaration->initializer == SyntaxKind::ElementAccessExpression
                        || declaration->initializer == SyntaxKind::PropertyAccessExpression))
                {
                    readFrom.push_back(declaration->initializer);
                }
            }

            return true;
        });
        visitAll(check);
        return written;
    }

    // Whether `scope`, the function (or the file) declaring `name`, writes a field or an element of it
    // (addNamesWritten) and never assigns `name` itself
    bool MLIRGenImpl::constLiteralFieldsWritten(Node scope, StringRef name)
    {
        // code at the top of the module: the file, walked once for all its names (#2406)
        if (!scope)
        {
            if (!sourceFile)
            {
                return false;
            }

            auto &uses = usesOfSourceFile();
            return uses.written.contains(name) && !uses.assigned.contains(name);
        }

        llvm::StringSet<> written;
        llvm::StringSet<> assigned;
        ts::visitPreorder(scope, [&](Node node) {
            addNamesWritten(node, written, assigned);
            return true;
        });
        return written.contains(name) && !assigned.contains(name);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(VariableDeclarationList variableDeclarationListAST, const GenContext &genContext)
    {
        auto isLet = (variableDeclarationListAST->flags & NodeFlags::Let) == NodeFlags::Let;
        auto isConst = (variableDeclarationListAST->flags & NodeFlags::Const) == NodeFlags::Const;
        auto isUsing = (variableDeclarationListAST->flags & NodeFlags::Using) == NodeFlags::Using;
        auto isExternal = (variableDeclarationListAST->flags & NodeFlags::Ambient) == NodeFlags::Ambient;
        VariableClass varClass = isExternal ? VariableType::External
                        : isLet    ? VariableType::Let
                        : isConst || isUsing ? VariableType::Const
                                   : VariableType::Var;

        varClass.isUsing = isUsing;

        auto exportByDecorator = false;
        if (variableDeclarationListAST->parent)
        {
            varClass.isPublic = hasModifier(variableDeclarationListAST->parent, SyntaxKind::ExportKeyword);
            iterateDecorators(variableDeclarationListAST->parent, genContext, [&](StringRef name, SmallVector<StringRef> args) {
                if (name == DLL_EXPORT)
                {
                    exportByDecorator = true;
                    varClass.isExport = true;
                }

                if (name == DLL_IMPORT)
                {
                    varClass.type = isLet ? VariableType::Let : isConst || isUsing ? VariableType::Const : VariableType::Var;
                    varClass.isImport = true;
                    // it has parameter, means this is dynamic import, should point to dll path
                    // TODO: finish it, look at mlirGenCustomRTTIDynamicImport as example how to load it
                    if (args.size() > 0)
                    {
                        varClass.type = VariableType::Var;
                        varClass.isDynamicImport = true;
                        varClass.isImport = false;
                    }
                }

                if (name == "boxed") {
                    varClass.isBoxed = true;
                }

                if (name == DLL_NAME && args.size() > 0) {
                    varClass.dllName = args.front();
                }

                if (name == "used") {
                    varClass.isUsed = true;
                }

                if (name == "atomic") {
                    varClass.atomic = true;
                    if (args.size() > 0) 
                    {
                        auto ordering = 0;
                        if (llvm::to_integer(args[0], ordering))
                        {
                            varClass.ordering = ordering;
                        }
                    }

                    if (args.size() > 1)
                        varClass.syncscope = args[1];
                }

                if (name == "volatile") {
                    varClass.isVolatile = true;
                }

                if (name == "nontemporal") {
                    varClass.nonTemporal = true;
                }

                if (name == "invariant") {
                    varClass.invariant = true;
                }
            });

            if (mlir::failed(checkLinkNameDecorators(loc(variableDeclarationListAST), variableDeclarationListAST->parent, genContext)))
            {
                return mlir::failure();
            }
        }

        // An exported module-level const is a variable, as an exported `let` is. A const may be
        // folded away inside its module - a const function becomes the function and its global is
        // erased (isGlobalConstLambda) - but other modules reach it by symbol, so it has to be the
        // global they import: an importer reads `export const f = () => ...` out of variable `f`.
        for (auto &item : variableDeclarationListAST->declarations)
        {
            // we need it for support "undefined type" in 'let' without initialization
            item->parent = variableDeclarationListAST;
            // ...and an untyped literal its value finds its declaration from it (collectFieldsNumberAtUse, #1316)
            if (!item->type && item->initializer
                && (item->initializer == SyntaxKind::ObjectLiteralExpression || item->initializer == SyntaxKind::ArrayLiteralExpression))
            {
                item->initializer->parent = item;
            }
            // (each of two one of which it is, too: `const q = c ? { k: 1 } : { k: 2 }`)
            else if (!item->type && item->initializer)
            {
                yieldsExpression(item->initializer, [&](Expression yielded) {
                    if (yielded == SyntaxKind::ObjectLiteralExpression)
                    {
                        yielded->parent = item;
                    }

                    return false;
                });
            }

            if ((variableDeclarationListAST->flags & NodeFlags::Const) == NodeFlags::Const || genContext.rootStatementWasConst)
            {
                keepRejectionReason(item);
                if (!keepRejectedCall(item, genContext))
                {
                    return mlir::failure();
                }
            }

            // `const walk = function* (n) { ... yield* walk(n - 1) ... }`: a generator's body is a function inside it, which finds
            // the function by a name of its own, not the const being made - named as JavaScript names it (#2299)
            if (item->name == SyntaxKind::Identifier && item->initializer && item->initializer == SyntaxKind::FunctionExpression
                && item->initializer.as<FunctionExpression>()->asteriskToken && !item->initializer.as<FunctionExpression>()->name
                && (variableDeclarationListAST->flags & NodeFlags::Const) == NodeFlags::Const)
            {
                auto generator = item->initializer.as<FunctionExpression>();
                auto itemName = MLIRHelper::getName(item->name);
                auto callsItself = false;
                FilterVisitorAST<Identifier> nameVisitor(SyntaxKind::Identifier, [&](Identifier identifier) {
                    callsItself = callsItself || MLIRHelper::getName(identifier) == itemName;
                });
                nameVisitor.visit(generator->body);
                if (callsItself)
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto ownName = nf.createIdentifier(stows(itemName));
                    ownName->pos = item->name->pos;
                    ownName->_end = item->name->_end;
                    generator->name = ownName;
                }
            }

            // --export filters by name, and one statement can declare several names. Only a
            // variable of the module or a namespace can be exported: a filter such as `all` matched
            // every function's locals too, and declared them to importers as `@dllimport` globals
            // in a `.f_<function>` namespace, which no library defines.
            auto itemVarClass = varClass;
            itemVarClass.declaredConst = genContext.rootStatementWasConst
                || (variableDeclarationListAST->flags & NodeFlags::Const) == NodeFlags::Const;
            // A root's statements held back into its entry function are still the module's
            // (rootStatementsFuncOp): `export const k = 5` beside top-level code was not exported,
            // and the importer of the library could not resolve k (#448).
            auto atModuleLevel = !genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp;
            if (variableDeclarationListAST->parent && !exportByDecorator)
            {
                itemVarClass.isExport = atModuleLevel && getExportModifier(
                    variableDeclarationListAST->parent, MLIRHelper::getName(item->name, stringAllocator));
            }

            // a module `const` beside top-level code is stored once, by the root's code where it is declared
            if (!isUsing && !itemVarClass.isImport && genContext.funcOp && genContext.rootStatementWasConst &&
                genContext.funcOp == genContext.rootStatementsFuncOp)
            {
                itemVarClass.writtenOnce = true;
            }

            // (so is one beside top-level code, a global of the module there too: GenContext::rootFunctionConst)
            if (itemVarClass.type == VariableType::Const && !isUsing && itemVarClass.isExport && !itemVarClass.isImport
                && (!genContext.funcOp || genContext.rootFunctionConst && genContext.funcOp == genContext.rootStatementsFuncOp))
            {
                itemVarClass.type = VariableType::Let;
                itemVarClass.exportedConst = true;
            }

            // `const t = { a: 1, b: 2 }; t.b = 3`: a literal of constants is folded into a constant, which has no
            // field to write ("can't assign to a field of a value ... that is not held anywhere"). One whose fields
            // the function writes is stored, as a `let` is (a `const` named again by `t = ...` stays one, for its error).
            // One of the module (no function: a global) is written by any function of the file: it was a read-only
            // constant global, whose write faulted or was lost (GitHub #1144)
            if (itemVarClass.type == VariableType::Const && !isUsing && !itemVarClass.isExport
                && !item->type && isConstantObjectLiteral(withoutAssertions(item->initializer)) && item->name == SyntaxKind::Identifier
                && constLiteralFieldsWritten(genContext.funcOp ? Node(genContext.functionBody) : Node(),
                                             MLIRHelper::getName(item->name.as<Identifier>())))
            {
                itemVarClass.type = VariableType::Let;
            }

            // a `var` in a function belongs to the function (MDN `var`): declared before the body, assigned here
            if (itemVarClass.type == VariableType::Var && genContext.functionVars && !declarationMode
                && !itemVarClass.isImport && !itemVarClass.isDynamicImport)
            {
                if (mlir::failed(mlirGenFunctionVar(item, itemVarClass, genContext)))
                {
                    return mlir::failure();
                }

                continue;
            }

            // `var v = 1; var v = 2;` of the module or a namespace: one variable. Declared again it is nothing,
            // and with a value an assignment, where the module's code runs in a function of its own. (Each
            // declaration made a global of its own: "redefinition of symbol named 'v'".)
            if (itemVarClass.type == VariableType::Var && !genContext.functionVars && !declarationMode
                && !itemVarClass.isImport && !itemVarClass.isDynamicImport && item->name == SyntaxKind::Identifier)
            {
                auto fullName = concatFullNamespaceName(MLIRHelper::getName(item->name));
                auto [first, inserted] = moduleVarFirstDeclaration.try_emplace(fullName, item->pos.pos);
                if (!inserted && first->second != item->pos.pos)
                {
                    if (!item->initializer)
                    {
                        continue;
                    }

                    // outside a function (a namespace's or an imported module's declarations, or a dummy run): the
                    // assignment is the code's, which runs it (generateModuleInitCode, isRepeatedVarStatement). It was
                    // a second global: "redefinition of symbol named 'C.p'" (TSLANG 174)
                    if (!genContext.funcOp)
                    {
                        continue;
                    }

                    {

                        NodeFactory nf(NodeFactoryFlags::None);
                        auto identifier = nf.createIdentifier(stows(MLIRHelper::getName(item->name)));
                        auto assignment = nf.createBinaryExpression(identifier, nf.createToken(SyntaxKind::EqualsToken),
                                                                    item->initializer);
                        for (Node node : {Node(identifier), Node(assignment)})
                        {
                            node->pos = item->pos;
                            node->_end = item->_end;
                        }

                        auto result = mlirGen(assignment.as<Expression>(), genContext);
                        EXIT_IF_FAILED(result)
                        continue;
                    }
                }
            }

            // ...and a destructuring `var` all of whose names were declared before
            // (`var { name: a } = r; var { name: a } = s;`): an assignment to them
            if (itemVarClass.type == VariableType::Var && !genContext.functionVars && !declarationMode
                && !itemVarClass.isImport && !itemVarClass.isDynamicImport && item->initializer
                && (item->name == SyntaxKind::ObjectBindingPattern || item->name == SyntaxKind::ArrayBindingPattern))
            {
                SmallVector<std::string> names;
                collectBindingPatternNames(item->name, names);
                auto allDeclared = !names.empty() && llvm::all_of(names, [&](const std::string &name) {
                    auto found = moduleVarFirstDeclaration.find(concatFullNamespaceName(name));
                    return found != moduleVarFirstDeclaration.end() && found->second != item->pos.pos;
                });

                if (allDeclared)
                {
                    if (!genContext.funcOp && genContext.dummyRun)
                    {
                        // a dummy run of the module's statements: the assignment is the real run's
                        continue;
                    }

                    NodeFactory nf(NodeFactoryFlags::None);
                    auto target = bindingPatternAsAssignmentTarget(nf, item->name);
                    auto assignment = nf.createBinaryExpression(target, nf.createToken(SyntaxKind::EqualsToken),
                                                                item->initializer);
                    assignment->pos = item->pos;
                    assignment->_end = item->_end;

                    if (genContext.funcOp)
                    {
                        auto result = mlirGen(assignment.as<Expression>(), genContext);
                        EXIT_IF_FAILED(result)
                        continue;
                    }

                    // no code of the module runs in a function: the assignment runs from a constructor of its own,
                    // as a destructuring declaration there does (mlirGen(VariableDeclaration))
                    auto location = loc(item);
                    auto name = MLIRHelper::getAnonymousName(location, ".gc", "");
                    auto fullInitGlobalFuncName = getFullNamespaceName(name);
                    {
                        mlir::OpBuilder::InsertionGuard insertGuard(builder);
                        if (mlir::failed(mlirGenFunctionBody(location, name, fullInitGlobalFuncName, getFunctionType({}, {}, false),
                            [&](mlir::Location location, const GenContext &genContext) {
                                auto result = mlirGen(assignment.as<Expression>(), genContext);
                                EXIT_IF_FAILED(result)
                                return mlir::success();
                            }, genContext)))
                        {
                            return mlir::failure();
                        }

                        addGlobalConstructor(location, fullInitGlobalFuncName, /*afterGlobals=*/true);
                    }

                    continue;
                }

                // some of its names declared before, some not (`var { n: nb, p: pb } = r; var { n: nc, p: pb } = s;`):
                // the ones declared before are taken as variables of their own (`.var.pb.<pos>`), assigned to them
                // after the declaration - each made a global of its own: "redefinition of symbol named 'pb'"
                if (!moduleVarRedeclaredNames.count(item->pos.pos))
                {
                    SmallVector<std::pair<std::string, std::string>> renamed;
                    NodeFactory nf(NodeFactoryFlags::None);
                    std::function<void(Node)> renameDeclared = [&](Node pattern) {
                        auto renameElement = [&](BindingElement element) {
                            if (element->name != SyntaxKind::Identifier)
                            {
                                renameDeclared(element->name);
                                return;
                            }

                            auto name = MLIRHelper::getName(element->name.as<Identifier>());
                            auto found = moduleVarFirstDeclaration.find(concatFullNamespaceName(name));
                            if (found == moduleVarFirstDeclaration.end() || found->second == item->pos.pos)
                            {
                                return;
                            }

                            auto hidden = ".var." + name + "." + std::to_string(item->pos.pos);
                            // `{ pb }` is named by its name: the property keeps it
                            if (pattern == SyntaxKind::ObjectBindingPattern && !element->propertyName)
                            {
                                element->propertyName = element->name;
                            }

                            auto hiddenName = nf.createIdentifier(convertUTF8toWide(hidden));
                            hiddenName->pos = element->name->pos;
                            hiddenName->_end = element->name->_end;
                            element->name = hiddenName;
                            renamed.push_back({name, hidden});
                        };

                        if (pattern == SyntaxKind::ObjectBindingPattern)
                        {
                            for (auto element : pattern.as<ObjectBindingPattern>()->elements)
                            {
                                renameElement(element);
                            }
                        }
                        else if (pattern == SyntaxKind::ArrayBindingPattern)
                        {
                            for (auto element : pattern.as<ArrayBindingPattern>()->elements)
                            {
                                if (element == SyntaxKind::BindingElement)
                                {
                                    renameElement(element.as<BindingElement>());
                                }
                            }
                        }
                    };

                    renameDeclared(item->name);
                    moduleVarRedeclaredNames[item->pos.pos] = renamed;
                    if (!renamed.empty())
                    {
                        names.clear();
                        collectBindingPatternNames(item->name, names);
                    }
                }

                for (auto &name : names)
                {
                    moduleVarFirstDeclaration.try_emplace(concatFullNamespaceName(name), item->pos.pos);
                }
            }

            if (mlir::failed(mlirGen(item, itemVarClass, genContext)))
            {
                return mlir::failure();
            }

            // ...and the names declared before given the values of the ones they were taken as
            if (auto redeclared = moduleVarRedeclaredNames.find(item->pos.pos);
                redeclared != moduleVarRedeclaredNames.end() && !redeclared->second.empty()
                && (genContext.funcOp || !genContext.dummyRun))
            {
                auto assignAll = [&](const GenContext &assignGenContext) -> mlir::LogicalResult {
                    NodeFactory nf(NodeFactoryFlags::None);
                    for (auto &[name, hidden] : redeclared->second)
                    {
                        auto target = nf.createIdentifier(convertUTF8toWide(name));
                        auto source = nf.createIdentifier(convertUTF8toWide(hidden));
                        auto assignment = nf.createBinaryExpression(target, nf.createToken(SyntaxKind::EqualsToken), source);
                        for (Node node : {Node(target), Node(source), Node(assignment)})
                        {
                            node->pos = item->pos;
                            node->_end = item->_end;
                        }

                        auto result = mlirGen(assignment.as<Expression>(), assignGenContext);
                        EXIT_IF_FAILED(result)
                    }

                    return mlir::success();
                };

                if (genContext.funcOp)
                {
                    EXIT_IF_FAILED(assignAll(genContext))
                }
                else
                {
                    // no code of the module runs in a function: from a constructor of its own, after the declaration's
                    auto location = loc(item);
                    auto name = MLIRHelper::getAnonymousName(location, ".gcr", "");
                    auto fullInitGlobalFuncName = getFullNamespaceName(name);
                    mlir::OpBuilder::InsertionGuard insertGuard(builder);
                    if (mlir::failed(mlirGenFunctionBody(location, name, fullInitGlobalFuncName, getFunctionType({}, {}, false),
                        [&](mlir::Location location, const GenContext &genContext) { return assignAll(genContext); }, genContext)))
                    {
                        return mlir::failure();
                    }

                    addGlobalConstructor(location, fullInitGlobalFuncName, /*afterGlobals=*/true);
                }
            }
        }

        return mlir::success();
    }

    // the names a destructuring pattern declares
    void MLIRGenImpl::collectBindingPatternNames(Node name, SmallVector<std::string> &names)
    {
        if (name == SyntaxKind::Identifier)
        {
            names.push_back(MLIRHelper::getName(name.as<Identifier>()));
            return;
        }

        if (name == SyntaxKind::ObjectBindingPattern)
        {
            for (auto element : name.as<ObjectBindingPattern>()->elements)
            {
                collectBindingPatternNames(element->name, names);
            }
        }
        else if (name == SyntaxKind::ArrayBindingPattern)
        {
            for (auto element : name.as<ArrayBindingPattern>()->elements)
            {
                if (element == SyntaxKind::BindingElement)
                {
                    collectBindingPatternNames(element.as<BindingElement>()->name, names);
                }
            }
        }
    }

    // `{ a: x, y = 1, ...r }` / `[x, , y = 1, ...r]` as the target of an assignment, as written in one
    Expression MLIRGenImpl::bindingPatternAsAssignmentTarget(NodeFactory &nf, Node name)
    {
        // each node made here is where the one it is made from is: a node with no place in the source crashed
        // what reports or locates it
        auto place = [](auto node, Node from) {
            node->pos = from->pos;
            node->_end = from->_end;
            return node;
        };

        if (name == SyntaxKind::Identifier)
        {
            return place(nf.createIdentifier(stows(MLIRHelper::getName(name.as<Identifier>()))), name);
        }

        auto withDefault = [&](Expression target, Expression initializer, Node from) -> Expression {
            if (!initializer)
            {
                return target;
            }

            return place(nf.createBinaryExpression(target, place(nf.createToken(SyntaxKind::EqualsToken), from), initializer),
                         from).template as<Expression>();
        };

        if (name == SyntaxKind::ObjectBindingPattern)
        {
            NodeArray<ObjectLiteralElementLike> properties;
            for (auto element : name.as<ObjectBindingPattern>()->elements)
            {
                if (element->dotDotDotToken)
                {
                    properties.push_back(
                        place(nf.createSpreadAssignment(bindingPatternAsAssignmentTarget(nf, element->name)), element));
                }
                else if (!element->propertyName && element->name == SyntaxKind::Identifier)
                {
                    properties.push_back(place(nf.createShorthandPropertyAssignment(
                        place(nf.createIdentifier(stows(MLIRHelper::getName(element->name.as<Identifier>()))), element->name),
                        element->initializer), element));
                }
                else
                {
                    auto propertyName = element->propertyName ? element->propertyName : element->name.as<PropertyName>();
                    properties.push_back(place(nf.createPropertyAssignment(
                        propertyName,
                        withDefault(bindingPatternAsAssignmentTarget(nf, element->name), element->initializer, element)),
                        element));
                }
            }

            return place(nf.createObjectLiteralExpression(properties, false), name);
        }

        NodeArray<Expression> elements;
        for (auto element : name.as<ArrayBindingPattern>()->elements)
        {
            if (element != SyntaxKind::BindingElement)
            {
                elements.push_back(place(nf.createOmittedExpression(), element));
                continue;
            }

            auto bindingElement = element.as<BindingElement>();
            auto target = bindingPatternAsAssignmentTarget(nf, bindingElement->name);
            if (bindingElement->dotDotDotToken)
            {
                elements.push_back(place(nf.createSpreadElement(target), element).template as<Expression>());
            }
            else
            {
                elements.push_back(withDefault(target, bindingElement->initializer, element));
            }
        }

        return place(nf.createArrayLiteralExpression(elements, false), name);
    }

    // The `var` declarations of a function body, in source order: in its blocks, branches, loops, `try`, `switch` and
    // labels, not in the functions and classes it declares, which have their own. A `for...in`/`for...of` header's
    // `var` is marked: its type comes from what the loop iterates (`inLoopHeader`, kept out of the early pass).
    void MLIRGenImpl::collectFunctionVarDeclarations(Node node, SmallVector<VariableDeclaration> &declarations,
                                                     bool inLoopHeader)
    {
        if (!node)
        {
            return;
        }

        auto collectList = [&](VariableDeclarationList list, bool header) {
            if ((list->flags & (NodeFlags::Let | NodeFlags::Const | NodeFlags::Using | NodeFlags::Ambient)) != NodeFlags::None)
            {
                return;
            }

            if (header)
            {
                return;
            }

            for (auto declaration : list->declarations)
            {
                declarations.push_back(declaration);
            }
        };

        switch ((SyntaxKind)node)
        {
        case SyntaxKind::Block:
            for (auto statement : node.as<ts::Block>()->statements)
            {
                collectFunctionVarDeclarations(statement, declarations);
            }

            break;
        case SyntaxKind::VariableStatement:
            collectList(node.as<VariableStatement>()->declarationList, false);
            break;
        case SyntaxKind::IfStatement:
            collectFunctionVarDeclarations(node.as<IfStatement>()->thenStatement, declarations);
            collectFunctionVarDeclarations(node.as<IfStatement>()->elseStatement, declarations);
            break;
        case SyntaxKind::ForStatement:
        {
            auto forStatement = node.as<ForStatement>();
            if (forStatement->initializer == SyntaxKind::VariableDeclarationList)
            {
                collectList(forStatement->initializer.as<VariableDeclarationList>(), false);
            }

            collectFunctionVarDeclarations(forStatement->statement, declarations);
            break;
        }
        case SyntaxKind::ForInStatement:
            collectFunctionVarDeclarations(node.as<ForInStatement>()->statement, declarations);
            break;
        case SyntaxKind::ForOfStatement:
            collectFunctionVarDeclarations(node.as<ForOfStatement>()->statement, declarations);
            break;
        case SyntaxKind::WhileStatement:
            collectFunctionVarDeclarations(node.as<WhileStatement>()->statement, declarations);
            break;
        case SyntaxKind::DoStatement:
            collectFunctionVarDeclarations(node.as<DoStatement>()->statement, declarations);
            break;
        case SyntaxKind::LabeledStatement:
            collectFunctionVarDeclarations(node.as<LabeledStatement>()->statement, declarations);
            break;
        case SyntaxKind::TryStatement:
        {
            auto tryStatement = node.as<TryStatement>();
            collectFunctionVarDeclarations(tryStatement->tryBlock, declarations);
            if (tryStatement->catchClause)
            {
                collectFunctionVarDeclarations(tryStatement->catchClause->block, declarations);
            }

            collectFunctionVarDeclarations(tryStatement->finallyBlock, declarations);
            break;
        }
        case SyntaxKind::SwitchStatement:
            for (auto clause : node.as<SwitchStatement>()->caseBlock->clauses)
            {
                for (auto statement : clause->statements)
                {
                    collectFunctionVarDeclarations(statement, declarations);
                }
            }

            break;
        default:
            break;
        }
    }

    // Declares the `var` named `name` as a variable of the function (a `let` with no value yet): in the function's
    // own symbol scope, its storage after the function's prologue, owned by the function's frame, so the blocks of
    // the function all see one variable that lives as long as the call.
    mlir::LogicalResult MLIRGenImpl::declareFunctionVar(mlir::Location location, StringRef name, mlir::Type type,
                                                        bool typeProvided, const GenContext &genContext)
    {
        GenContext varGenContext(*genContext.functionVarContext);
        varGenContext.declareIntoScope = genContext.functionVarScope;

        mlir::OpBuilder::InsertionGuard insertGuard(builder);
        if (genContext.functionVarAnchor)
        {
            builder.setInsertionPointAfter(genContext.functionVarAnchor);
        }
        else
        {
            builder.setInsertionPointToStart(genContext.functionVarBlock);
        }

        genContext.functionVars->insert(name);

        auto declaredType = registerVariable(
            location, name, false, VariableType::Let,
            [&](mlir::Location, const GenContext &) {
                return std::make_tuple(type, mlir::Value(), typeProvided ? TypeProvided::Yes : TypeProvided::No);
            },
            varGenContext);

        return declaredType ? mlir::success() : mlir::failure();
    }

    // Before a function's body: each `var` the body declares whose type can be known there (written, or of an
    // initializer that reads what is already declared: parameters, the `var`s before it) is declared, so it can be
    // read and written anywhere in the function, before its declaration too. A `var` with neither type nor
    // initializer anywhere is an `any`. The others are declared where they are first reached (mlirGenFunctionVar).
    // A `var` typed by a generic function value (`var f = x => x`) holds that function instantiated with
    // `any` (instantiateGenericFunctionWithAny): its type is that instance's, found without making it. The
    // assignment that gives the var its value instantiates the function against this type.
    mlir::Type MLIRGenImpl::functionVarTypeOfGenericInit(VariableDeclaration typing, mlir::Type type,
                                                         const GenContext &genContext)
    {
        // `var k = C`: the class's value; the evaluated type alone is that of an instance
        if (isa_and_nonnull<mlir_ts::ClassType>(type) && typing->initializer)
        {
            mlir::Type classValueType;
            evaluate(
                typing->initializer,
                [&](mlir::Value value) {
                    if (auto classRefOp = value.getDefiningOp<mlir_ts::ClassRefOp>(); classRefOp && !getValueClassInfo(classRefOp.getType()))
                    {
                        classValueType = mlir_ts::ClassValueType::get(classRefOp.getType());
                    }
                },
                genContext);
            return classValueType ? classValueType : type;
        }

        auto funcType = dyn_cast_or_null<mlir_ts::FunctionType>(type);
        if (!funcType || !mth.isGenericType(funcType) || !typing->initializer)
        {
            return type;
        }

        mlir::Type instanceType;
        evaluate(
            typing->initializer,
            [&](mlir::Value value) {
                if (!isGenericFunctionReference(value))
                {
                    return;
                }

                if (auto receiverType = anyReceiverOfGenericFunction(value))
                {
                    instanceType = instantiateSpecializedFunctionTypeHelper(loc(typing), value, receiverType,
                                                                            true, genContext);
                }
            },
            genContext);
        return instanceType;
    }

    mlir::LogicalResult MLIRGenImpl::declareFunctionVars(Node body, const GenContext &genContext)
    {
        // A `let`/`const` written directly in the body that a function before it reads (`const f = () => n; const n
        // = 1;`): the function is made before the declaration is reached, and could not capture what was no name
        // yet ("can't resolve name: n"). It is one of the function's variables, declared before the body, as a
        // `var` is; its declaration gives it its value.
        llvm::StringSet<> forwardReferenced;

        // a `var` of a name a block around it declares by let, const or class (#1904): before the vars are hoisted out
        // of their blocks, which takes the var for an assignment of the block's name
        if (body == SyntaxKind::Block)
        {
            auto result = checkVarOverLexical(body.as<ts::Block>()->statements);
            FilterVisitorSkipFuncsAST<ts::Block> blocks(SyntaxKind::Block, [&](auto block) {
                if (mlir::succeeded(result))
                {
                    result = checkVarOverLexical(block->statements);
                }
            });
            FilterVisitorSkipFuncsAST<CaseBlock> caseBlocks(SyntaxKind::CaseBlock, [&](auto caseBlock) {
                SmallVector<Statement> caseStatements;
                for (auto clause : caseBlock->clauses)
                {
                    for (auto statement : clause.template as<CaseOrDefaultClause>()->statements)
                    {
                        caseStatements.push_back(statement);
                    }
                }

                if (mlir::succeeded(result))
                {
                    result = checkVarOverLexical(caseStatements);
                }
            });
            for (auto statement : body.as<ts::Block>()->statements)
            {
                blocks.visit(statement);
                caseBlocks.visit(statement);
            }

            if (mlir::failed(result))
            {
                return mlir::failure();
            }
        }

        if (body == SyntaxKind::Block)
        {
            // (the properties a local function is given after it, #1937)
            lowerLocalExpandoProperties(body.as<ts::Block>()->statements);
            // (an arrow read so is the local function it stands for first, #1871)
            forwardArrowsAsFunctions(body.as<ts::Block>()->statements, symbolTable.count(THIS_NAME) && symbolTable.lookup(THIS_NAME).first);
            noteLocalFunctions(body.as<ts::Block>()->statements);
            if (compileOptions.memoryModel != MemoryModelOwn)
            {
                functionsReadAsValuesAsConsts(body.as<ts::Block>()->statements);
            }

            auto &statements = body.as<ts::Block>()->statements;

            // The names the statements before the one at hand use - anywhere, and inside a function - gathered once
            // as the loop moves on: walking every earlier statement again for each declaration took a body of n
            // declarations n * n walks.
            std::unordered_set<std::wstring> namesBefore;
            std::unordered_set<std::wstring> namesInFunctionsBefore;
            size_t namesGathered = 0;
            auto gatherNamesBefore = [&](size_t index) {
                for (; namesGathered < index; namesGathered++)
                {
                    ts::VisitorAST names([&](ts::Node node) {
                        if (node == SyntaxKind::Identifier)
                        {
                            namesBefore.insert(node.as<Identifier>()->escapedText);
                        }

                        if (node == SyntaxKind::ArrowFunction || node == SyntaxKind::FunctionExpression
                            || node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::MethodDeclaration
                            || node == SyntaxKind::GetAccessor || node == SyntaxKind::SetAccessor)
                        {
                            ts::VisitorAST inFunction([&](ts::Node inner) {
                                if (inner == SyntaxKind::Identifier)
                                {
                                    namesInFunctionsBefore.insert(inner.as<Identifier>()->escapedText);
                                }
                            });
                            inFunction.visit(node);
                        }
                    });
                    names.visit(statements[namesGathered]);

                    // (a visitor walks what is inside the node it is given: a function declared by the statement itself
                    // was not seen, `function f() { return n; } const n = 1;` was "can't resolve name: n", #2662. Only
                    // what it reads of the outside: a name it declares, or a property's, is none of this body's)
                    if (statements[namesGathered] == SyntaxKind::FunctionDeclaration)
                    {
                        std::unordered_set<std::wstring> read;
                        std::unordered_set<std::wstring> declared;
                        std::unordered_set<int> propertyNames;
                        auto addDeclared = [&](Node name) {
                            ts::visitPreorder(name, [&](Node inner) {
                                if (inner == SyntaxKind::Identifier)
                                {
                                    declared.insert(inner.as<Identifier>()->escapedText);
                                }

                                return true;
                            });
                        };
                        ts::visitPreorder(Node(statements[namesGathered]), [&](Node node) {
                            if (node == SyntaxKind::Identifier)
                            {
                                if (!propertyNames.count(node->pos.pos))
                                {
                                    read.insert(node.as<Identifier>()->escapedText);
                                }
                            }
                            else if (node == SyntaxKind::PropertyAccessExpression)
                            {
                                propertyNames.insert(node.as<PropertyAccessExpression>()->name->pos.pos);
                            }
                            else if (node == SyntaxKind::PropertyAssignment)
                            {
                                propertyNames.insert(node.as<PropertyAssignment>()->name->pos.pos);
                            }
                            else if (node == SyntaxKind::Parameter && node.as<ParameterDeclaration>()->name == SyntaxKind::Identifier)
                            {
                                addDeclared(node.as<ParameterDeclaration>()->name);
                            }
                            else if (node == SyntaxKind::VariableDeclaration
                                     && node.as<VariableDeclaration>()->name == SyntaxKind::Identifier)
                            {
                                addDeclared(node.as<VariableDeclaration>()->name);
                            }

                            return true;
                        });
                        for (auto &name : read)
                        {
                            if (!declared.count(name))
                            {
                                namesInFunctionsBefore.insert(name);
                            }
                        }
                    }
                }
            };

            for (auto [index, statement] : enumerate(statements))
            {
                if (statement != SyntaxKind::VariableStatement)
                {
                    continue;
                }

                auto declarationList = statement.as<VariableStatement>()->declarationList;
                auto collectNames = [&]() {
                    for (auto declaration : declarationList->declarations)
                    {
                        if (declaration->name == SyntaxKind::Identifier)
                        {
                            forwardReferenced.insert(MLIRHelper::getName(declaration->name));
                        }
                    }
                };

                // made one of the function's variables by an earlier pass over this body
                if ((statement->internalFlags & InternalFlags::HoistedLexical) == InternalFlags::HoistedLexical)
                {
                    collectNames();
                    continue;
                }

                // a `var` used before its declaration (`x = 7; var x = one();`): declared before the body, as a `var`
                // is, with the type its initializer gives; it was "can't resolve name: x" (TSLANG 172). Not under
                // -mm=own, which refuses a variable declared without a value that is given one later.
                if ((declarationList->flags & (NodeFlags::Let | NodeFlags::Const | NodeFlags::Using)) == NodeFlags::None)
                {
                    if (compileOptions.memoryModel == MemoryModelOwn)
                    {
                        continue;
                    }

                    for (auto declaration : declarationList->declarations)
                    {
                        if (declaration->name != SyntaxKind::Identifier || !declaration->initializer)
                        {
                            continue;
                        }

                        gatherNamesBefore(index);
                        if (namesBefore.count(declaration->name.as<Identifier>()->escapedText))
                        {
                            forwardReferenced.insert(MLIRHelper::getName(declaration->name));
                        }
                    }

                    continue;
                }

                if ((declarationList->flags & NodeFlags::Using) == NodeFlags::Using)
                {
                    continue;
                }

                auto readBefore = false;
                for (auto declaration : declarationList->declarations)
                {
                    if (declaration->name != SyntaxKind::Identifier || !declaration->initializer)
                    {
                        continue;
                    }

                    gatherNamesBefore(index);
                    if (namesInFunctionsBefore.count(declaration->name.as<Identifier>()->escapedText))
                    {
                        readBefore = true;
                        break;
                    }
                }

                if (readBefore)
                {
                    declarationList->flags &= ~(NodeFlags::Let | NodeFlags::Const);
                    statement->internalFlags |= InternalFlags::HoistedLexical;
                    collectNames();
                }
            }

            // what a hoisted declaration's value reads is declared before it too: its type is that value's
            // (`const f = () => g(); const n = 5; const g = () => n;` - g's type needs n; it was "can't resolve name:
            // g", TSLANG 174)
            for (auto changed = true; changed;)
            {
                changed = false;
                for (auto statement : statements)
                {
                    if (statement != SyntaxKind::VariableStatement
                        || (statement->internalFlags & InternalFlags::HoistedLexical) == InternalFlags::HoistedLexical)
                    {
                        continue;
                    }

                    auto declarationList = statement.as<VariableStatement>()->declarationList;
                    if ((declarationList->flags & (NodeFlags::Let | NodeFlags::Const)) == NodeFlags::None
                        || (declarationList->flags & NodeFlags::Using) == NodeFlags::Using)
                    {
                        continue;
                    }

                    auto readByHoisted = false;
                    for (auto declaration : declarationList->declarations)
                    {
                        if (declaration->name != SyntaxKind::Identifier || !declaration->initializer)
                        {
                            continue;
                        }

                        auto name = declaration->name.as<Identifier>()->escapedText;
                        for (auto hoisted : statements)
                        {
                            if (readByHoisted || hoisted == statement || hoisted != SyntaxKind::VariableStatement
                                || (hoisted->internalFlags & InternalFlags::HoistedLexical) != InternalFlags::HoistedLexical)
                            {
                                continue;
                            }

                            ts::VisitorAST names([&](ts::Node inner) {
                                if (inner == SyntaxKind::Identifier && inner.as<Identifier>()->escapedText == name)
                                {
                                    readByHoisted = true;
                                }
                            });
                            // the value of a function: its type is the function's, read off what it reads
                            for (auto hoistedDeclaration : hoisted.as<VariableStatement>()->declarationList->declarations)
                            {
                                if (hoistedDeclaration->initializer == SyntaxKind::ArrowFunction
                                    || hoistedDeclaration->initializer == SyntaxKind::FunctionExpression)
                                {
                                    names.visit(hoistedDeclaration->initializer);
                                }
                            }
                        }
                    }

                    if (readByHoisted)
                    {
                        declarationList->flags &= ~(NodeFlags::Let | NodeFlags::Const);
                        statement->internalFlags |= InternalFlags::HoistedLexical;
                        for (auto declaration : declarationList->declarations)
                        {
                            if (declaration->name == SyntaxKind::Identifier)
                            {
                                forwardReferenced.insert(MLIRHelper::getName(declaration->name));
                            }
                        }

                        changed = true;
                    }
                }
            }
        }

        SmallVector<VariableDeclaration> declarations;
        collectFunctionVarDeclarations(body, declarations);

        // the declarations written directly in the body, not in a block of it
        auto &topLevel = *genContext.functionTopLevelVars;
        if (body == SyntaxKind::Block)
        {
            for (auto statement : body.as<ts::Block>()->statements)
            {
                if (statement == SyntaxKind::VariableStatement)
                {
                    for (auto declaration : statement.as<VariableStatement>()->declarationList->declarations)
                    {
                        topLevel.insert(declaration->pos.pos);
                    }
                }
            }
        }

        llvm::StringSet<> deferred;
        for (auto declaration : declarations)
        {
            if (declaration->name != SyntaxKind::Identifier)
            {
                continue;
            }

            auto name = MLIRHelper::getName(declaration->name, stringAllocator);
            if (genContext.functionVars->contains(name) || deferred.contains(name))
            {
                continue;
            }

            // first declared, with its value, directly in the body: declared there, with the value, as `let` is
            // (-mm=own refuses a variable declared without a value that is given one later)
            if (declaration->initializer && topLevel.contains(declaration->pos.pos) && !forwardReferenced.contains(name))
            {
                deferred.insert(name);
                continue;
            }

            // the declaration that gives the type: the first one with a type, else the first with an initializer
            VariableDeclaration typing;
            auto anyTyped = false;
            auto anyInitialized = false;
            for (auto other : declarations)
            {
                if (other->name != SyntaxKind::Identifier || MLIRHelper::getName(other->name) != name.str())
                {
                    continue;
                }

                if (other->type && !anyTyped)
                {
                    typing = other;
                    anyTyped = true;
                }
                else if (other->initializer && !anyTyped && !anyInitialized)
                {
                    typing = other;
                    anyInitialized = true;
                }
            }

            mlir::Type type;
            if (!typing)
            {
                type = getAnyType();
            }
            else
            {
                auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
                auto [evaluatedType, hasInit, typeProvided] = evaluateTypeAndInit(typing, genContext);
                if (!typeProvided)
                {
                    evaluatedType = functionVarTypeOfGenericInit(typing, evaluatedType, genContext);
                }

                if (genContext.postponedMessages)
                {
                    rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
                }

                type = evaluatedType;
                if (!type)
                {
                    // known only where it is reached
                    deferred.insert(name);
                    continue;
                }

                if (!typeProvided)
                {
                    // as `let x = 1` holds any number
                    type = mth.wideStorageType(mth.stripLiteralType(type));
                    // `var v = undefined` / a `let x = null` read before it: an `any`, as the one declared where it is
                    // (#1197)
                    if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(type))
                    {
                        type = getAnyType();
                    }
                }
            }

            if (mlir::failed(declareFunctionVar(loc(declaration), name, type, anyTyped, genContext)))
            {
                return mlir::failure();
            }

            // under -mm=own a `let`/`const` a function before it reads owns the value its declaration gives it, as one
            // declared with its value does: marked before anything captures it (mlirGenFunctionVar)
            if (compileOptions.memoryModel == MemoryModelOwn && forwardReferenced.contains(name))
            {
                markHoistedLexicalOwned(loc(declaration), name);
            }
        }

        return mlir::success();
    }

    // A `let`/`const` a function before it reads (`const f = () => g(); const g = () => 10;`), made one of the function's
    // variables (declareFunctionVars), is declared with no value - its slot starts as null - and given it once, by its
    // declaration. Under -mm=own the variable owns that value, as one declared with it does: not marked, its cell was
    // "captured by a closure, but -mm=own cannot tell who owns its value" (TSLANG 144)
    void MLIRGenImpl::markHoistedLexicalOwned(mlir::Location location, StringRef name)
    {
        auto slot = symbolTable.lookup(name).first;
        auto varOp = slot ? slot.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto refType = varOp ? dyn_cast<mlir_ts::RefType>(varOp.getType()) : mlir_ts::RefType();
        if (varOp && !varOp.getInitializer() && refType && mth.ownsHeapMemory(location, refType.getElementType()))
        {
            varOp->setAttr(OWNED_LOCAL_ATTR_NAME, builder.getUnitAttr());
        }
    }

    // `var x = e` in a function: an assignment to the function's `x`, declared before the body or here, the first time
    // it is reached. `var x` again is nothing. A destructuring `var` is a variable of the block it is in, as `let`.
    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionVar(VariableDeclaration item, VariableClass varClass,
                                                        const GenContext &genContext)
    {
        auto location = loc(item);
        if (item->name != SyntaxKind::Identifier)
        {
            VariableClass letClass = varClass;
            letClass.type = VariableType::Let;
            auto topLevel = genContext.functionTopLevelVars && genContext.functionTopLevelVars->contains(item->pos.pos);
            if (topLevel || !item->initializer || compileOptions.memoryModel == MemoryModelOwn)
            {
                return mlirGen(item, letClass, genContext);
            }

            // `{ var [a, b] = t; } return a + b;`: the names are the function's, read after the block too ("can't
            // resolve name: a"). The pattern is taken apart into `let`s of the block named `.var.a`, ...; each name
            // is then one of the function's variables, of that `let`'s type, given its value.
            SmallVector<Identifier> names;
            // `{ x }`: the property is named by the name, which is renamed; it is named for the call
            SmallVector<BindingElement> shorthands;
            NodeFactory nf(NodeFactoryFlags::None);
            std::function<void(Node)> collect = [&](Node pattern) {
                SmallVector<Node> elements;
                if (pattern == SyntaxKind::ObjectBindingPattern)
                {
                    for (auto element : pattern.as<ObjectBindingPattern>()->elements)
                    {
                        elements.push_back(element);
                    }
                }
                else
                {
                    for (auto element : pattern.as<ArrayBindingPattern>()->elements)
                    {
                        elements.push_back(element);
                    }
                }

                for (auto element : elements)
                {
                    if (element != SyntaxKind::BindingElement)
                    {
                        continue;
                    }

                    auto bindingElement = element.as<BindingElement>();
                    auto elementName = bindingElement->name;
                    if (elementName == SyntaxKind::Identifier)
                    {
                        names.push_back(elementName.as<Identifier>());
                        if (pattern == SyntaxKind::ObjectBindingPattern && !bindingElement->propertyName)
                        {
                            auto propertyName = nf.createIdentifier(stows(MLIRHelper::getName(elementName)));
                            propertyName->pos = elementName->pos;
                            propertyName->_end = elementName->_end;
                            bindingElement->propertyName = propertyName;
                            shorthands.push_back(bindingElement);
                        }
                    }
                    else
                    {
                        collect(elementName);
                    }
                }
            };
            collect(item->name);

            SmallVector<string> written;
            for (auto name : names)
            {
                written.push_back(name->escapedText);
                name->escapedText = S(".var.") + stows(MLIRHelper::getName(name));
            }

            auto result = mlirGen(item, letClass, genContext);
            SmallVector<string> innerNames;
            for (auto [name, text] : llvm::zip(names, written))
            {
                innerNames.push_back(name->escapedText);
                name->escapedText = text;
            }

            for (auto shorthand : shorthands)
            {
                shorthand->propertyName = undefined;
            }

            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            for (auto [name, innerName] : llvm::zip(names, innerNames))
            {
                auto plainName = MLIRHelper::getName(name, stringAllocator);
                auto inner = nf.createIdentifier(innerName);
                inner->pos = name->pos;
                inner->_end = name->_end;
                if (!genContext.functionVars->contains(plainName))
                {
                    auto innerValue = mlirGen(inner.as<Expression>(), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(innerValue)
                    auto type = mth.wideStorageType(mth.stripLiteralType(V(innerValue).getType()));
                    if (mlir::failed(declareFunctionVar(loc(name), plainName, type, false, genContext)))
                    {
                        return mlir::failure();
                    }
                }

                auto outer = nf.createIdentifier(stows(plainName.str()));
                auto assignment = nf.createBinaryExpression(outer, nf.createToken(SyntaxKind::EqualsToken), inner);
                for (Node node : {Node(outer), Node(assignment)})
                {
                    node->pos = name->pos;
                    node->_end = name->_end;
                }

                auto assigned = mlirGen(assignment.as<Expression>(), genContext);
                EXIT_IF_FAILED(assigned)
            }

            return mlir::success();
        }

        auto name = MLIRHelper::getName(item->name, stringAllocator);
        // first reached directly in the body, with its value: a `let` of the function's own scope, declared with it
        if (!genContext.functionVars->contains(name) && item->initializer && genContext.functionTopLevelVars
            && genContext.functionTopLevelVars->contains(item->pos.pos))
        {
            VariableClass letClass = varClass;
            letClass.type = VariableType::Let;
            if (mlir::failed(mlirGen(item, letClass, genContext)))
            {
                return mlir::failure();
            }

            genContext.functionVars->insert(name);
            return mlir::success();
        }

        if (!genContext.functionVars->contains(name))
        {
            auto [type, hasInit, typeProvided] = evaluateTypeAndInit(item, genContext);
            if (!type && !hasInit)
            {
                type = getAnyType();
            }

            if (type && !typeProvided)
            {
                type = functionVarTypeOfGenericInit(item, type, genContext);
            }

            if (!type)
            {
                // the initializer's own error
                auto result = mlirGen(item->initializer, genContext);
                EXIT_IF_FAILED(result)
                // (a value of a class refused for its type arguments, reported there, #2078)
                if (!anySharedElementsRefused)
                {
                    emitError(location) << TSLANG_CODE(20548) << "Can't resolve variable '" << name << "' type";
                }

                return mlir::failure();
            }

            if (!typeProvided)
            {
                type = mth.wideStorageType(mth.stripLiteralType(type));
                // `var v = undefined`: an `any`, as a `let` declared where it is (#1197)
                if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(type))
                {
                    type = getAnyType();
                }
            }

            if (mlir::failed(declareFunctionVar(location, name, type, typeProvided, genContext)))
            {
                return mlir::failure();
            }
        }

        if (!item->initializer)
        {
            return mlir::success();
        }

        // under -mm=own a `let`/`const` a function before it reads, declared only here (its type known only here): it owns
        // its value (markHoistedLexicalOwned)
        if (compileOptions.memoryModel == MemoryModelOwn && genContext.functionTopLevelVars
            && genContext.functionTopLevelVars->contains(item->pos.pos))
        {
            markHoistedLexicalOwned(location, name);
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto identifier = nf.createIdentifier(stows(name.str()));
        auto assignment =
            nf.createBinaryExpression(identifier, nf.createToken(SyntaxKind::EqualsToken), item->initializer);
        for (Node node : {Node(identifier), Node(assignment)})
        {
            node->pos = item->pos;
            node->_end = item->_end;
        }

        auto result = mlirGen(assignment.as<Expression>(), genContext);
        EXIT_IF_FAILED(result)
        return mlir::success();
    }

    mlir::Type MLIRGenImpl::mlirGenParameterObjectOrArrayBinding(Node name, const GenContext &genContext)
    {
        // TODO: put it into function to support recursive call
        if (name == SyntaxKind::ObjectBindingPattern)
        {
            SmallVector<mlir_ts::FieldInfo> fieldInfos;

            // we need to construct object type
            auto objectBindingPattern = name.as<ObjectBindingPattern>();
            for (auto objectBindingElement : objectBindingPattern->elements)
            {
                mlirGenParameterBindingElement(objectBindingElement, fieldInfos, genContext);
            }

            return getTupleType(fieldInfos);
        } 
        else if (name == SyntaxKind::ArrayBindingPattern)
        {
            SmallVector<mlir_ts::FieldInfo> fieldInfos;

            // we need to construct object type
            // an element nothing gives a type (`function f([x, , z]) {}`) is `any`, as TypeScript's implicit any:
            // "can't resolve type for binding pattern 'x', provide default initializer". A skipped one holds its
            // place, so the ones after it are read at theirs.
            // (an element of no name, as `[any, any]`'s are: an array literal given is taken as such a tuple)
            auto anyElement = [&]() {
                fieldInfos.push_back({mlir::Attribute(), getAnyType(), false, mlir_ts::AccessLevel::Public});
            };

            auto arrayBindingPattern = name.as<ArrayBindingPattern>();
            for (auto arrayBindingElement : arrayBindingPattern->elements)
            {
                if (arrayBindingElement == SyntaxKind::OmittedExpression)
                {
                    anyElement();
                    continue;
                }

                if (arrayBindingElement == SyntaxKind::BindingElement)
                {
                    auto objectBindingElement = arrayBindingElement.as<BindingElement>();
                    if (!objectBindingElement->initializer && !objectBindingElement->dotDotDotToken
                        && objectBindingElement->name == SyntaxKind::Identifier)
                    {
                        anyElement();
                        continue;
                    }

                    mlirGenParameterBindingElement(objectBindingElement, fieldInfos, genContext);
                }
            }

            return getTupleType(fieldInfos);
        }        

        return mlir::Type();
    }

    mlir::Value MLIRGenImpl::resolveIdentifierAsVariable(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        if (name.empty())
        {
            return mlir::Value();
        }

        auto value = symbolTable.lookup(name);
        if (value.second && value.first)
        {
            //LLVM_DEBUG(dbgs() << "\n!! resolveIdentifierAsVariable: " << name << " type: " << value.second->getType() <<  " value: " << value.first;);

            auto valueRegion = value.first.getParentRegion();

            // (what reads it is discovered again, when its type is known)
            if (value.second->getProvisionalSelf() && genContext.passResult)
            {
                genContext.passResult->hasUnresolvedCall = true;
                genContext.passResult->hasUnresolvedReturn = true;
            }

            // a local of a function this one is not declared in - the caller a generic is instantiated
            // from - is no name here: the name is the module's (lexicalFuncOps, TSLANG_ISSUES 30)
            if (!lexicalFuncOps.empty() && valueRegion && valueRegion->getParentOp() &&
                (isa<mlir_ts::FuncOp>(valueRegion->getParentOp()) || valueRegion->getParentOp()->getParentOfType<mlir_ts::FuncOp>()))
            {
                auto inRoot = llvm::any_of(lexicalFuncOps, [&](mlir_ts::FuncOp lexicalFuncOp) {
                    return lexicalFuncOp.getCallableRegion() && lexicalFuncOp.getCallableRegion()->isAncestor(valueRegion);
                });
                mlir_ts::FuncOp contextFuncOp = genContext.funcOp;
                auto inFunction = contextFuncOp && contextFuncOp.getCallableRegion() &&
                                  contextFuncOp.getCallableRegion()->isAncestor(valueRegion);
                // a module's top-level code is a function of its own (rootStatementsFuncOp), whose
                // locals are the module's variables
                mlir_ts::FuncOp rootStatementsFuncOp = genContext.rootStatementsFuncOp;
                auto inModuleCode = rootStatementsFuncOp && rootStatementsFuncOp.getCallableRegion() &&
                                    rootStatementsFuncOp.getCallableRegion()->isAncestor(valueRegion);
                if (!inRoot && !inFunction && !inModuleCode)
                {
                    return mlir::Value();
                }
            }

            // begin of logic: outer vars
            auto isOuterVar = false;
            // TODO: review code "valueRegion && valueRegion->getParentOp()" is to support async.execute
            if (genContext.funcOp && genContext.funcOp != tempFuncOp && valueRegion &&
                valueRegion->getParentOp() /* && valueRegion->getParentOp()->getParentOp()*/)
            {
                mlir_ts::FuncOp contextFuncOp = genContext.funcOp;
                auto funcRegion = contextFuncOp.getCallableRegion();

                isOuterVar = !funcRegion->isAncestor(valueRegion);
                // TODO: HACK
                if (isOuterVar && value.second->getIgnoreCapturing())
                {
                    // special case when "ForceConstRef" pointering to outer variable but it is not outer var
                    isOuterVar = false;
                }

                LLVM_DEBUG(if (isOuterVar) dbgs() << "\n!! outer var: [" << value.second->getName()
                                  << "] \n\n\tvalue region: " << *valueRegion->getParentOp()
                                  << " \n\n\tFuncOp: " << contextFuncOp << "";);
            }

            // (a narrowed `let` assigned somewhere: the variable itself, closureWidenedNarrowing)
            // (narrowed by a test of this function it is what the test says, though what it reads is the outer function's: no
            // capture is made yet. Read as declared, `if (last) f(...last)` of a `let last: [number] | null` the closure
            // assigns did not compile)
            auto captured = value.second;
            auto narrowedHere = isOuterVar && value.second->getNarrowedVariable() && value.second->getNarrowedInFunction()
                && value.second->getNarrowedInFunction() == functionOf(genContext);
            if (narrowedHere)
            {
                captured = value.second->getNarrowedVariable();
            }
            else if (isOuterVar)
            {
                if (value.second->getNarrowedVariable())
                {
                    // (a module's variable is no local of the function: read as it is declared)
                    if (value.second->getNarrowedVariable()->getAssignedByCalls())
                    {
                        return mlir::Value();
                    }

                    value.second = value.second->getNarrowedVariable();
                }
                else if (auto widened = closureWidenedNarrowing(name, value.first))
                {
                    value = *widened;
                }

                captured = value.second;
            }

            if (isOuterVar && genContext.passResult && !isGenericFunctionReference(value.first))
            {
                LLVM_DEBUG(dbgs() << "\n!! capturing var: [" << value.second->getName()
                                  << "] \n\tvalue pair: " << value.first << " \n\ttype: " << value.second->getType()
                                  << " \n\treadwrite: " << value.second->getReadWriteAccess() << "";);

                // debug ref of ref
                assert(!isa<mlir_ts::RefType>(value.second->getType()));

                // valueRegion->viewGraph();

                // special case, to prevent capturing ".a" because of reference to outer VaribleOp, which is hack (review
                // solution for it)
                genContext.passResult->outerVariables.insert({captured->getName(), captured});
                genContext.passResult->outerVariableUses.insert({captured->getName(), mlir::LocationAttr(location)});
            }

            // a local of another function read where nothing captures it: a class's static block, or the table its
            // run-time named members are put in, runs at the start of the program, out of the function the class is
            // declared in (`function f() { const v = ...; class H { static { H.x = v; } } }`) - it read the local across
            // its isolated region ("'ts.Store' op using value defined outside the region")
            if (isOuterVar && !genContext.passResult && !genContext.dummyRun && !genContext.allowPartialResolve
                && !isGenericFunctionReference(value.first) && classStaticBlockDepth > 0)
            {
                emitError(location) << TSLANG_CODE(20761) << "'" << value.second->getName()
                                    << "' is a local of the function a class is declared in, read by code of the class that runs "
                                       "out of that function (a static block, a run-time computed member name): a class can't "
                                       "capture yet";
                return mlir::Value();
            }

            // end of logic: outer vars

            if (!value.second->getReadWriteAccess())
            {
                return withIntegerPlaces(value.first, value.second);
            }

            //LLVM_DEBUG(dbgs() << "\n!! variable: " << name << " type: " << value.first.getType() << "\n");

            // load value if memref
            // (a generator's variable in a box: out of the box, #2688)
            auto place = value.second->getBoxType() ? placeInBox(location, value) : value.first;
            auto valueType = mlir::cast<mlir_ts::RefType>(place.getType()).getElementType();
            auto loadOp = builder.create<mlir_ts::LoadOp>(location, valueType, place);
            if (value.second->getAtomic())
            {
                loadOp->setAttr(ATOMIC_ATTR_NAME, builder.getBoolAttr(true));
                loadOp->setAttr(ORDERING_ATTR_NAME, builder.getI32IntegerAttr(value.second->getOrdering()));
                loadOp->setAttr(SYNCSCOPE_ATTR_NAME, builder.getStringAttr(value.second->getSyncScope()));
            }

            if (value.second->getVolatile())
            {
                loadOp->setAttr(VOLATILE_ATTR_NAME, builder.getBoolAttr(true));
            }

            if (value.second->getNonTemporal())
            {
                loadOp->setAttr(NONTEMPORAL_ATTR_NAME, builder.getBoolAttr(true));
            }            

            if (value.second->getInvariant())
            {
                loadOp->setAttr(INVARIANT_ATTR_NAME, builder.getBoolAttr(true));
            }            

            // a generator's narrowed local: what the local holds now, cast as the test narrowed it
            if (auto narrowedType = value.second->getNarrowedType())
            {
                mlir::Value castValue;
                auto unionType = dyn_cast<mlir_ts::UnionType>(loadOp.getType());
                // a local a closure gave a number, read as the text it was tested to be: the number's text, as `"" + x` makes
                // it. So is `true` read as a number. A text is no number, and a number has no member of a text (`x.length`): those
                // are checked
                auto converted = (readingNameField.empty() || readingNameField == "toString") && value.second->getNarrowedVariable() && !value.second->getNarrowedVariable()->getAssignedByCalls() && unionType
                                 && (isa<mlir_ts::StringType>(narrowedType)
                                     || (mth.isNumericType(narrowedType) && llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                                             return mth.isNumericType(member) || isa<mlir_ts::BooleanType>(member);
                                         })));
                if (value.second->getNarrowedVariable())
                {
                    // (a call may have given it another)
                    NarrowedPlaceType narrowed{narrowedType, value.second->getNarrowedAt()};
                    if (readsAsDeclared(readingName, readingNameField, readingNameFieldIsAsked, loadOp.getType(), narrowed, genContext))
                    {
                        return loadOp;
                    }

                    if (!converted && mlir::failed(checkStillNarrowed(location, loadOp, narrowed, genContext)))
                    {
                        return mlir::Value();
                    }
                }

                if (converted
                    || (value.second->getNarrowedVariable() && unionType && !llvm::is_contained(unionType.getTypes(), narrowedType)
                        && (mth.isNumericType(narrowedType) || isa<mlir_ts::StringType, mlir_ts::BooleanType>(narrowedType))))
                {
                    // (a closure may have given the local a value of another type: that value converted, not its bits)
                    CAST_A(result, location, narrowedType, loadOp, genContext);
                    castValue = V(result);
                }
                else
                {
                    castValue = castToNarrowedType(location, loadOp, narrowedType, genContext);
                }

                if (!castValue)
                {
                    return mlir::Value();
                }

                auto narrowed = builder.create<mlir_ts::SafeCastOp>(location, narrowedType, castValue, loadOp);
                narrowedOrigins.erase(narrowed);
                if (value.second->getNarrowedVariable())
                {
                    narrowedOrigins[narrowed] = {value.first, value.second->getNarrowedVariable()};
                }

                return narrowed;
            }

            return withIntegerPlaces(loadOp, value.second);
        }

        return mlir::Value();
    }

    mlir::Value MLIRGenImpl::resolveFunctionNameInNamespace(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        // resolving function
        auto fn = getFunctionMap().find(name);
        if (fn != getFunctionMap().end())
        {
            auto &funcEntry = fn->getValue();
            return resolveFunctionWithCapture(location, funcEntry.name, funcEntry.funcType, mlir::Value(), false, genContext);
        }

        return mlir::Value();
    }

    // `const p = bad(); ... try { await p } catch (e) {}` of an async function `bad` that throws: a call of it runs at once, and
    // its rejection is an exception thrown there, before the `try` (#2309). p holds how the call ended instead - a function that
    // gives its value, or throws what it threw - and is asked where it is read. Only where the file waits for p in a `try` the
    // call is not in, or handles its rejection (`p.catch(f)`): anywhere else the call's value is p, as before.
    // (not under -mm=own: the value would have two owners)
    bool MLIRGenImpl::keepRejectedCall(VariableDeclaration item, const GenContext &genContext)
    {
        if (compileOptions.memoryModel == MemoryModelOwn || item->name != SyntaxKind::Identifier || !item->initializer || !sourceFile
            || rejectedPromises.contains(item.operator->()))
        {
            return true;
        }

        auto initializer = stripParentheses(item->initializer);
        if (initializer != SyntaxKind::CallExpression)
        {
            return true;
        }

        auto callee = initializer.as<CallExpression>()->expression;
        auto isMethod = callee == SyntaxKind::PropertyAccessExpression;
        if (callee != SyntaxKind::Identifier && !isMethod)
        {
            return true;
        }

        // (what the file's index answers first: no walk of it for every call, #2406)
        auto name = MLIRHelper::getName(item->name.as<Identifier>());
        {
            auto &uses = usesOfSourceFile();
            auto calleeName = isMethod ? MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name)
                                       : MLIRHelper::getName(callee.as<Identifier>());
            if (!(isMethod ? uses.asyncMethods : uses.asyncFunctions).contains(calleeName) || !uses.handled.contains(name))
            {
                return true;
            }
        }

        Node scope = genContext.funcOp ? Node(genContext.functionBody) : Node();
        if (!scope)
        {
            scope = sourceFile;
        }

        auto isVariable = [&](Node node) { return node == SyntaxKind::Identifier && MLIRHelper::getName(node.as<Identifier>()) == name; };
        auto isHandled = false;
        ts::visitPreorder(scope, [&](Node node) {
            if (node == SyntaxKind::TryStatement && node.as<TryStatement>()->catchClause)
            {
                auto holdsCall = false;
                auto awaits = false;
                ts::visitPreorder(node.as<TryStatement>()->tryBlock, [&](Node inner) {
                    holdsCall = holdsCall || inner.operator->() == item.operator->();
                    awaits = awaits || (inner == SyntaxKind::AwaitExpression && isVariable(inner.as<AwaitExpression>()->expression));
                    return true;
                });
                isHandled = isHandled || (awaits && !holdsCall);
            }
            else if (node == SyntaxKind::PropertyAccessExpression && isVariable(node.as<PropertyAccessExpression>()->expression))
            {
                isHandled = isHandled || MLIRHelper::getName(node.as<PropertyAccessExpression>()->name) == "catch";
            }

            return !isHandled;
        });
        if (!isHandled)
        {
            return true;
        }

        if (!ensureSourceHelper(loc(item), "settle_call",
                "function __settle_call<TSettled>(__f: () => TSettled): () => TSettled {\n"
                "    let __failed = false;\n"
                "    let __error: any;\n"
                "    const __values: TSettled[] = [];\n"
                "    try { __values.push(__f()); } catch (__e) { __failed = true; __error = __e; }\n"
                "    return () => { if (__failed) throw __error; return __values[0]; };\n"
                "}\n", genContext))
        {
            return false;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = initializer->pos;
            node->_end = initializer->_end;
            return node;
        };
        rejectedPromises.insert(item.operator->());
        auto arrow = placed(nf.createArrowFunction(undefined, undefined, NodeArray<ParameterDeclaration>(), undefined,
                                                   nf.createToken(SyntaxKind::EqualsGreaterThanToken), initializer));
        item->initializer = placed(nf.createCallExpression(placed(nf.createIdentifier(S(".settle_call"))), undefined,
                                                           NodeArray<Expression>{arrow}));
        item->type = undefined;
        return true;
    }

    void MLIRGenImpl::keepRejectionReason(VariableDeclaration item)
    {
        if (item->name != SyntaxKind::Identifier || !item->initializer || rejectedPromises.contains(item.operator->()))
        {
            return;
        }

        auto call = stripParentheses(item->initializer);
        if (call != SyntaxKind::CallExpression || call.as<CallExpression>()->arguments.size() != 1
            || call.as<CallExpression>()->arguments.front() == SyntaxKind::SpreadElement
            || call.as<CallExpression>()->expression != SyntaxKind::PropertyAccessExpression)
        {
            return;
        }

        auto access = call.as<CallExpression>()->expression.as<PropertyAccessExpression>();
        if (access->expression != SyntaxKind::Identifier || MLIRHelper::getName(access->expression.as<Identifier>()) != "Promise"
            || MLIRHelper::getName(access->name) != "reject")
        {
            return;
        }

        rejectedPromises.insert(item.operator->());
        item->initializer = call.as<CallExpression>()->arguments.front();
        item->type = undefined;
    }

    // `type Rec = { [k: string]: number | Rec }`: a dictionary can hold only itself by name (recursiveAliasDictionary), so
    // what it holds is made the alias that names itself: `type __Rec_value = number | { [k: string]: __Rec_value }` and
    // `type Rec = { [k: string]: __Rec_value }` (an `interface Rec` with only that signature too, #2303)
    void MLIRGenImpl::splitRecordOfItself(TypeAliasDeclaration typeAliasDeclarationAST, StringRef name)
    {
        if (typeAliasDeclarationAST->type != SyntaxKind::TypeLiteral || !getGenericClassInfoByFullName(OBJECT_DICTIONARY_CLASS_NAME))
        {
            return;
        }

        auto members = typeAliasDeclarationAST->type.as<TypeLiteralNode>()->members;
        if (members.size() != 1 || members.front() != SyntaxKind::IndexSignature)
        {
            return;
        }

        auto signature = ts::Node(members.front()).as<IndexSignatureDeclaration>();
        // (a name a declaration can write: an exported one is read back by it, #2430)
        auto valueName = "__" + name.str() + "_value";
        auto registerValue = [&](TypeNode valueType) {
            getTypeAliasMap().insert({StringRef(valueName).copy(stringAllocator), {mlir::Type(), valueType}});
        };

        // (the declaration is met in each pass over the file)
        auto key = static_cast<const void *>(signature.operator->());
        if (auto found = recordValueTypes.find(key); found != recordValueTypes.end())
        {
            registerValue(found->second);
            return;
        }

        if (!signature->type || signature->type != SyntaxKind::UnionType || signature->parameters.size() != 1 || !signature->parameters.front()->type
            || (signature->parameters.front()->type != SyntaxKind::StringKeyword && signature->parameters.front()->type != SyntaxKind::NumberKeyword))
        {
            return;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [](auto made, Node source) {
            made->pos = source->pos;
            made->_end = source->_end;
            return made;
        };

        auto namesItself = false;
        std::function<TypeNode(TypeNode)> withoutName = [&](TypeNode type) -> TypeNode {
            if (type == SyntaxKind::ParenthesizedType)
            {
                return withoutName(type.as<ParenthesizedTypeNode>()->type);
            }

            if (type == SyntaxKind::ArrayType)
            {
                return placed(nf.createArrayTypeNode(withoutName(type.as<ArrayTypeNode>()->elementType)), type).as<TypeNode>();
            }

            if (type == SyntaxKind::UnionType)
            {
                NodeArray<TypeNode> types;
                for (auto member : type.as<UnionTypeNode>()->types)
                {
                    types.push_back(withoutName(member));
                }

                return placed(nf.createUnionTypeNode(types), type).as<TypeNode>();
            }

            if (type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                && type.as<TypeReferenceNode>()->typeArguments.empty()
                && MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>()) == name)
            {
                namesItself = true;
                return placed(nf.createTypeLiteralNode(members), type).as<TypeNode>();
            }

            return type;
        };

        auto valueType = withoutName(signature->type);
        if (!namesItself)
        {
            return;
        }

        signature->type = placed(nf.createTypeReferenceNode(nf.createIdentifier(stows(valueName)).as<Node>()), signature->type).as<TypeNode>();
        recordValueTypes[key] = valueType;
        registerValue(valueType);
    }

    // `type Node = { value: number, next: Node }`: the declaration names itself, and each mention
    // expanded it again until the stack ran out. A type here has a fixed shape - a tuple holds its
    // fields in place - so no alias can contain itself, not even behind `Reference<T>`, whose tuple
    // type would have to name itself; an interface or a class is the recursive type. A generic
    // alias is the same: `List<T>` inside `List<T>` expands without end, whatever its arguments.
    //
    // One error says it. Every error on the way back out of the expansion follows from it, and so
    // does "can't find type" at each later mention of the alias; those are left out.
    mlir::Type MLIRGenImpl::expandTypeAlias(mlir::Location location, StringRef name, TypeNode typeNode,
                                            llvm::function_ref<mlir::Type()> expand,
                                            StringRef typeArguments)
    {
        auto fullName = getFullNamespaceName(name).str() + typeArguments.str();
        if (!typeAliasesInProgress.insert(fullName).second)
        {
            // `type Val = number | Val[] | ((...args: Val[]) => Val)`: a function is a reference, which can hold what it is part
            // of. What it takes and gives is an `any` there, as the type would have to name itself (#3012)
            for (auto index = (size_t)0; index < std::min(typeAliasesAroundFunction, typeAliasStack.size()); index++)
            {
                if (typeAliasStack[index].first == fullName)
                {
                    aliasNamedInFunction = std::min(aliasNamedInFunction, index);
                    return getAnyType();
                }
            }

            reportingCircularTypeAlias = true;
            emitError(location) << TSLANG_CODE(20762) << "type alias '" << name
                                << "' circularly references itself; use an interface or a class for a recursive type";
            reportingCircularTypeAlias = false;
            circularTypeAliases.insert(name);
            circularTypeAliasUnwinding = fullName;
            return mlir::Type();
        }

        mlir::Type type;
        {
            mlir::ScopedDiagnosticHandler followOn(builder.getContext(), [&](mlir::Diagnostic &) {
                return mlir::success(!circularTypeAliasUnwinding.empty() && !reportingCircularTypeAlias);
            });

            typeAliasStack.push_back({fullName, typeNode});
            type = expand();
            typeAliasStack.pop_back();
            // (known now: what names it, `type Code = (env: Env) => Val`, holds a Val, not an `any`)
            if (aliasNamedInFunction >= typeAliasStack.size())
            {
                aliasNamedInFunction = NO_ALIAS_NAMED;
            }
        }

        typeAliasesInProgress.erase(fullName);
        // `type J = string | J[]`: what J is, for the arrays that hold it by name
        if (type && recursiveTypeAliases.contains(fullName))
        {
            auto alias = mlir_ts::RecursiveAliasType::get(builder.getContext(), builder.getStringAttr(fullName));
            if (mlir::failed(alias.setBody(type)))
            {
                emitError(location) << TSLANG_CODE(20763) << "type alias '" << name << "' that names itself is declared twice with different types";
                return mlir::Type();
            }

            recursiveAliasOfBody[type] = alias;
            recursiveAliasNamespaces[fullName] = currentNamespace;
            if (recursiveBoxAliases.contains(fullName))
            {
                (void)mlir_ts::RecursiveAliasType::get(builder.getContext(), builder.getStringAttr(fullName + RECURSIVE_ALIAS_BOX_SUFFIX))
                    .setBody(type);
            }

            if (recursiveDictionaryAliases.contains(fullName))
            {
                GenContext dictionaryGenContext{};
                if (!getObjectDictionaryType(location, type, dictionaryGenContext))
                {
                    return mlir::Type();
                }
            }
        }

        if (circularTypeAliasUnwinding == fullName)
        {
            circularTypeAliasUnwinding.clear();
        }

        return type;
    }

    // A generic alias that is a conditional type may name itself in a branch (`Flat<T> = T extends (infer U)[] ?
    // Flat<U> : T`): each level is given another argument and the check picks a branch, so it ends
    // (`Flat<number[][]>` is `Flat<number[]>`, then `number`). The depth getConditionalType counts still stops
    // one that does not.
    // Whether every mention of the alias `name` in its conditional type is a branch of it, or of a conditional in
    // a branch (`T extends (infer U)[] ? Flat<U> : T`): each level is then one type, not one inside a tuple, an
    // object or a mapped type of the level before, which make many more
    bool MLIRGenImpl::namesItselfInTailOnly(StringRef name, TypeNode typeNode)
    {
        auto names = [&](Node node) {
            return node == SyntaxKind::TypeReference && node.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                   && MLIRHelper::getName(node.as<TypeReferenceNode>()->typeName.as<Identifier>()) == name;
        };

        auto mentions = 0;
        FilterVisitorAST<Node> mentionVisitor(SyntaxKind::TypeReference, [&](auto node) {
            mentions += names(node) ? 1 : 0;
        });
        mentionVisitor.visit(typeNode);

        auto tailMentions = 0;
        std::function<void(Node)> tail = [&](Node node) {
            while (node == SyntaxKind::ParenthesizedType)
            {
                node = node.as<ParenthesizedTypeNode>()->type;
            }

            if (names(node))
            {
                // its type arguments may not name it
                auto inArguments = 0;
                FilterVisitorAST<Node> argumentVisitor(SyntaxKind::TypeReference, [&](auto argument) {
                    inArguments += names(argument) ? 1 : 0;
                });
                for (auto argument : node.as<TypeReferenceNode>()->typeArguments)
                {
                    argumentVisitor.visit(argument);
                }

                tailMentions += inArguments == 0 ? 1 : 0;
            }
            else if (node == SyntaxKind::ConditionalType)
            {
                tail(node.as<ConditionalTypeNode>()->trueType);
                tail(node.as<ConditionalTypeNode>()->falseType);
            }
        };
        tail(typeNode);

        // (one that does not name itself is not this: it may name itself through another alias)
        return mentions > 0 && mentions == tailMentions;
    }

    mlir::Type MLIRGenImpl::expandGenericTypeAlias(mlir::Location location, StringRef name, TypeNode typeNode,
                                                   bool concreteArguments, const GenContext &genericTypeGenContext)
    {
        // (only given types: one given a type parameter is not decided by its check, and named itself without end;
        // and a few levels deep: past them it is the error, as any alias naming itself is)
        if (typeNode == SyntaxKind::ConditionalType && concreteArguments && namesItselfInTailOnly(name, typeNode))
        {
            auto &depth = conditionalTypeAliasDepth[getFullNamespaceName(name)];
            if (depth < MaxConditionalTypeAliasDepth)
            {
                MLIRValueGuard<int> depthGuard(depth, depth + 1);
                return getType(typeNode, genericTypeGenContext);
            }
        }

        // `DeepPartial<T>`, `{ [K in keyof T]?: T[K] extends object ? DeepPartial<T[K]> : T[K] }`: each level is of other type
        // arguments, the type of a member, and it ends where the members do (#1600). One of the same arguments holds itself,
        // and one that goes on without end (`List<T[]>` in `List<T>`) is stopped by the depth: the error, both
        auto &depth = genericTypeAliasDepth[getFullNamespaceName(name)];
        std::string typeArguments;
        if (concreteArguments && depth < MaxGenericTypeAliasDepth)
        {
            SmallVector<std::string> arguments;
            for (auto &typeParam : genericTypeGenContext.typeParamsWithArgs)
            {
                std::string text;
                llvm::raw_string_ostream stream(text);
                stream << typeParam.getKey() << "=" << std::get<1>(typeParam.getValue()) << ";";
                arguments.push_back(stream.str());
            }

            llvm::sort(arguments);
            typeArguments = "<" + llvm::join(arguments, "") + ">";
        }

        MLIRValueGuard<int> depthGuard(depth, depth + 1);
        return expandTypeAlias(location, name, typeNode, [&]() { return getType(typeNode, genericTypeGenContext); }, typeArguments);
    }

    // a type the namespace declares, or else one of the modules it imports (#1577)
    mlir::Type MLIRGenImpl::resolveTypeByNameInNamespace(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        if (auto type = resolveOwnTypeByName(location, name, genContext))
        {
            return type;
        }

        return searchModules(name, [&](StringRef member) { return resolveOwnTypeByName(location, member, genContext); });
    }

    mlir::Type MLIRGenImpl::resolveOwnTypeByName(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        // support generic types
        if (genContext.typeParamsWithArgs.size() > 0)
        {
            auto type = getResolveTypeParameter(name, false, genContext);
            if (type)
            {
                return type;
            }
        }

        if (genContext.typeAliasMap.count(name))
        {
            auto typeAliasInfo = genContext.typeAliasMap.lookup(name);
            assert(typeAliasInfo);
            return typeAliasInfo;
        }

        if (getTypeAliasMap().count(name))
        {
            auto typeAliasInfo = getTypeAliasMap().lookup(name);
            if (typeAliasInfo.first)
            {
                return typeAliasInfo.first;
            }

            assert(typeAliasInfo.second);
            return expandTypeAlias(location, name, typeAliasInfo.second, [&]() {
                GenContext typeAliasGenContext(genContext);
                return getType(typeAliasInfo.second, typeAliasGenContext);
            });
        }

        if (getClassesMap().count(name))
        {
            auto classInfo = getClassesMap().lookup(name);
            if (!classInfo->classType)
            {
                emitError(location) << TSLANG_CODE(20764) << "can't find class: " << name << "\n";
                return mlir::Type();
            }

            // a @value class is a value of its fields; used as a value (`V.plus`), its name is still
            // the class (resolveIdentifier), whose statics are as any class's
            if (classInfo->isValue)
            {
                return getValueTypeOfClassIfLaidOut(classInfo);
            }

            return classInfo->classType;
        }

        if (getGenericClassesMap().count(name))
        {
            auto genericClassInfo = getGenericClassesMap().lookup(name);

            return genericClassInfo->classType;
        }

        if (getInterfacesMap().count(name))
        {
            auto interfaceInfo = getInterfacesMap().lookup(name);
            if (!interfaceInfo->interfaceType)
            {
                emitError(location) << TSLANG_CODE(20765) << "can't find interface: " << name << "\n";
                return mlir::Type();
            }

            // a @value interface is a value of its fields, not a reference seen through a vtable
            if (interfaceInfo->isValue)
            {
                return getValueTypeOfInterfaceIfLaidOut(interfaceInfo);
            }

            // `interface Cb { (x: number): number }` (and `extends Function`, an interface of nothing): one call
            // signature and nothing else is the function type, as `{ (x: number): number }` is. As an interface, a
            // function given to it was "invalid cast from (p0: number) => number to Cb" (TSLANG 175).
            // (not for a part of an intersection, which adds members to the interface: keepCallableInterface)
            auto callType = keepCallableInterface ? mlir::Type() : callSignatureOnlyType(interfaceInfo);
            keepCallableInterface = false;
            if (callType)
            {
                return callType;
            }

            return interfaceInfo->interfaceType;
        }

        if (getGenericInterfacesMap().count(name))
        {
            auto genericInterfaceInfo = getGenericInterfacesMap().lookup(name);
            return genericInterfaceInfo->interfaceType;
        }

        // check if we have enum
        if (getEnumsMap().count(name))
        {
            auto enumTypeInfo = getEnumsMap().lookup(name);
            return getEnumType(
                mlir::FlatSymbolRefAttr::get(builder.getContext(), concatFullNamespaceName(name)),
                enumTypeInfo.first, 
                enumTypeInfo.second);
        }

        if (getImportEqualsMap().count(name))
        {
            auto fullName = getImportEqualsMap().lookup(name);
            auto classInfo = getClassInfoByFullName(fullName);
            if (classInfo)
            {
                if (classInfo->isValue)
                {
                    return getValueTypeOfClassIfLaidOut(classInfo);
                }

                return classInfo->classType;
            }

            auto interfaceInfo = getInterfaceInfoByFullName(fullName);
            if (interfaceInfo)
            {
                if (interfaceInfo->isValue)
                {
                    return getValueTypeOfInterfaceIfLaidOut(interfaceInfo);
                }

                return interfaceInfo->interfaceType;
            }
        }

        // `import E = a.SomeEnum` as a type: the enum's (the referenced value's) type
        if (auto it = currentNamespace->importEqualsValueMap.find(name); it != currentNamespace->importEqualsValueMap.end())
        {
            // as evaluate() does, in a scratch module: a qualified name is not an expression mlirGen takes
            mlir::Type type;
            {
                TempModuleScope tempModuleScope(*this);
                SymbolTableScopeT varScope(symbolTable);
                GenContext evalGenContext(genContext);
                evalGenContext.allowPartialResolve = true;
                evalGenContext.funcOp = tempFuncOp;
                auto result = mlirGenModuleReference(it->second, evalGenContext);
                if (!result.failed_or_no_value())
                {
                    type = V(result).getType();
                }
            }

            if (type)
            {
                return type;
            }
        }

        // `import { T as U }`: U is T - one step, so `import { a as b, b as a }` cannot loop
        if (auto target = resolveImportAlias(name); !target.empty() && !resolvingImportAlias)
        {
            MLIRValueGuard<bool> aliasGuard(resolvingImportAlias, true);
            return resolveOwnTypeByName(location, target, genContext);
        }

        return mlir::Type();
    }

    mlir::Type MLIRGenImpl::resolveTypeByName(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        auto type = resolveTypeByNameInNamespace(location, name, genContext);
        if (type)
        {
            return type;
        }

        {
            MLIRNamespaceGuard ng(currentNamespace);

            // search in outer namespaces: every one around this one, a function's or not - a namespace nested in
            // another names the outer one's variables, functions and types unqualified (#1218); it went up
            // through functions' namespaces only, then to the root
            auto rootSearched = false;
            while (currentNamespace->parentNamespace)
            {
                currentNamespace = currentNamespace->parentNamespace;
                rootSearched |= currentNamespace == rootNamespace;
                type = resolveTypeByNameInNamespace(location, name, genContext);
                if (type)
                {
                    return type;
                }
            }

            // search in root namespace
            if (!rootSearched)
            {
                currentNamespace = rootNamespace;
                type = resolveTypeByNameInNamespace(location, name, genContext);
                if (type)
                {
                    return type;
                }
            }
        }    

        if (!isEmbededType(name) && !circularTypeAliases.contains(name) && !valueTypesHoldingThemselves.contains(name))
            emitError(location) << TSLANG_CODE(20766) << "can't find type by name: " << name;

        return mlir::Type();    
    }

    // a name the namespace declares, or else one of the modules it imports (#1577)
    mlir::Value MLIRGenImpl::resolveIdentifierInNamespace(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        if (auto value = resolveOwnIdentifier(location, name, genContext))
        {
            // (an interface is a type alone: the value is what the file imports by the name, `import a from "./m";
            // interface a {}`)
            auto interfaceRefOp = value.getDefiningOp<mlir_ts::InterfaceRefOp>();
            if (!interfaceRefOp || !currentNamespace->importBindings.count(name))
            {
                return value;
            }

            auto imported = searchModules(name, [&](StringRef member) { return resolveOwnIdentifier(location, member, genContext); });
            if (!imported)
            {
                return value;
            }

            interfaceRefOp->erase();
            return imported;
        }

        return searchModules(name, [&](StringRef member) { return resolveOwnIdentifier(location, member, genContext); });
    }

    mlir::Value MLIRGenImpl::resolveOwnIdentifier(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        // a variable of a block the pass over the module's declarations is in, over a function of the file (#2760)
        if (isShadowedInDiscovery(name) && getGlobalsMap().count(name))
        {
            return globalVariableAccess(location, getGlobalsMap().lookup(name), false, genContext);
        }

        // a variable of the program named as a function of the default library: the variable (one not declared yet is
        // not found, and what names it is made again later)
        if (isShadowingVariable(name))
        {
            if (getGlobalsMap().count(name))
            {
                return globalVariableAccess(location, getGlobalsMap().lookup(name), false, genContext);
            }

            // (a const function is a function of the variable's name, with no variable)
            return resolveOwnIdentifier(location, (".u." + name).str(), genContext);
        }

        // a function of the program named as one of the default library is `.u.<name>` (getNameOfFunction): the
        // program's code calls it, the library's code (a generic of it instantiated here) still the library's
        if (!shadowedLibraryFunctionNames.empty() && shadowedLibraryFunctionNames.contains(name) && !isGeneratingDefaultLib())
        {
            auto programName = (".u." + name).str();
            if (getGenericFunctionMap().count(programName) || getFunctionMap().count(programName))
            {
                return resolveOwnIdentifier(location, programName, genContext);
            }
        }

        if (getGenericFunctionMap().count(name))
        {
            auto genericFunctionInfo = getGenericFunctionMap().lookup(name);

            auto funcSymbolOp = builder.create<mlir_ts::SymbolRefOp>(
                location, genericFunctionInfo->funcType,
                mlir::FlatSymbolRefAttr::get(builder.getContext(), genericFunctionInfo->name));
            funcSymbolOp->setAttr(GENERIC_ATTR_NAME, mlir::BoolAttr::get(builder.getContext(), true));
            return funcSymbolOp;
        }

        auto value = resolveFunctionNameInNamespace(location, name, genContext);
        if (value)
        {
            return value;
        }

        if (getGlobalsMap().count(name))
        {
            auto value = getGlobalsMap().lookup(name);
            // (a block's local of the module's code, left by the pass over the module's declarations: in the block it is in the
            // symbol table. Read out of the block there is no name, #1924, or what else has it - known yet or not, as an
            // enum is not where a function above it is generated: `class A {} { const A = 5; } new A()`)
            // (getGlobalsMap is the file's in a function too, the other maps are each namespace's own)
            auto isNamedElsewhere = [&]() {
                for (auto around = currentNamespace; around; around = around->parentNamespace)
                {
                    if (around->enumsMap.count(name) || around->classesMap.count(name) || around->namespacesMap.count(name)
                        || around->genericClassesMap.count(name) || around->importEqualsMap.count(name))
                    {
                        return true;
                    }
                }

                return false;
            };
            if (!value->getModuleBlockLocal() || (genContext.moduleDiscovery && (isShadowedInDiscovery(name) || !isNamedElsewhere())))
            {
                return globalVariableAccess(location, value, false, genContext);
            }
        }

        // check if we have enum
        if (getEnumsMap().count(name))
        {
            auto enumTypeInfo = getEnumsMap().lookup(name);
            return builder.create<mlir_ts::ConstantOp>(
                location, 
                getEnumType(
                    mlir::FlatSymbolRefAttr::get(builder.getContext(), concatFullNamespaceName(name)),
                    enumTypeInfo.first, 
                    enumTypeInfo.second), 
                enumTypeInfo.second);
        }

        // a namespace merged with a class of its name (`class C {} namespace C { export var x }`): the name is the
        // class, whose members a namespace member is found after (`C.x`, mlirGenPropertyAccessExpression). As the
        // namespace, `new C()` was "'C' is a namespace, not a class".
        if (getNamespaceMap().count(name) && !getClassesMap().count(name))
        {
            auto namespaceInfo = getNamespaceMap().lookup(name);
            assert(namespaceInfo);
            auto nsName = mlir::FlatSymbolRefAttr::get(builder.getContext(), namespaceInfo->fullName);
            return builder.create<mlir_ts::NamespaceRefOp>(location, namespaceInfo->namespaceType, nsName);
        }

        if (getImportEqualsMap().count(name))
        {
            auto fullName = getImportEqualsMap().lookup(name);
            // a class merged with a namespace of its name (`class C {} namespace C {}`, `import A = M.C`): the name is
            // the class, whose members a namespace member is found after (`new A()` was "'M.C' is a namespace, not a
            // class", TSLANG 191)
            if (auto classInfo = getClassInfoByFullName(fullName); classInfo && classInfo->classType)
            {
                return builder.create<mlir_ts::ClassRefOp>(
                    location, classInfo->classType,
                    mlir::FlatSymbolRefAttr::get(builder.getContext(), classInfo->classType.getName().getValue()));
            }

            auto namespaceInfo = getNamespaceByFullName(fullName);
            if (namespaceInfo)
            {
                assert(namespaceInfo);
                auto nsName = mlir::FlatSymbolRefAttr::get(builder.getContext(), namespaceInfo->fullName);
                return builder.create<mlir_ts::NamespaceRefOp>(location, namespaceInfo->namespaceType, nsName);
            }
        }

        if (auto it = currentNamespace->importEqualsValueMap.find(name); it != currentNamespace->importEqualsValueMap.end())
        {
            auto result = mlirGenModuleReference(it->second, genContext);
            if (result.failed_or_no_value())
            {
                return mlir::Value();
            }

            return V(result);
        }

        // `import { a as b }`: b is a - one step, so `import { a as b, b as a }` cannot loop.
        // Before the type lookup below, which follows the alias too and would make an aliased
        // enum or class the type rather than the value.
        if (auto target = resolveImportAlias(name); !target.empty() && !resolvingImportAlias)
        {
            MLIRValueGuard<bool> aliasGuard(resolvingImportAlias, true);
            return resolveOwnIdentifier(location, target, genContext);
        }

        auto type = resolveOwnTypeByName(location, name, genContext);

        // a type parameter is no value: `new A()` in `<A,>(x: A) => new A()` is the class `A` of this namespace or one
        // around it, not the type the parameter is given ("'new' on a value of type 'any'", TSLANG 191). One given a
        // class is that class, as before.
        if (type && !isa<mlir_ts::ClassType>(type) && genContext.typeParamsWithArgs.count(name))
        {
            MLIRNamespaceGuard ng(currentNamespace);
            for (auto namespaceInfo = currentNamespace; namespaceInfo; namespaceInfo = namespaceInfo->parentNamespace)
            {
                currentNamespace = namespaceInfo;
                if (auto classInfo = getClassesMap().count(name) ? getClassesMap().lookup(name) : ClassInfo::TypePtr();
                    classInfo && classInfo->classType && !classInfo->isValue)
                {
                    type = classInfo->classType;
                    break;
                }
            }
        }

        // as a value, a @value class's name is the class (`V.plus`, `new V()`), as any class's is -
        // before its fields are laid out too, when it has no type yet
        if (auto valueClassInfo = getValueClassInfo(type))
        {
            type = valueClassInfo->classType;
        }
        else if (auto classInfo = !type && getClassesMap().count(name) ? getClassesMap().lookup(name) : ClassInfo::TypePtr();
                 classInfo && classInfo->isValue && classInfo->classType)
        {
            type = classInfo->classType;
        }

        if (type)
        {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
            {
                return builder.create<mlir_ts::ClassRefOp>(
                    location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), classType.getName().getValue()));
            }

            if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
            {
                return builder.create<mlir_ts::InterfaceRefOp>(
                    location, interfaceType, mlir::FlatSymbolRefAttr::get(builder.getContext(), interfaceType.getName().getValue()));
            }

            return builder.create<mlir_ts::TypeRefOp>(location, type);
        }

        return mlir::Value();
    }

    mlir::Value MLIRGenImpl::resolveFullNameIdentifier(mlir::Location location, StringRef name, bool asAddess,
                                          const GenContext &genContext)
    {
        if (fullNameGlobalsMap.count(name))
        {
            auto value = fullNameGlobalsMap.lookup(name);
            return globalVariableAccess(location, value, asAddess, genContext);
        }

        return mlir::Value();
    }

    // `.NaN`, `.TypeError`...: a value of JavaScript a helper's source names (isLibraryNameOfHelpers), whatever the program
    // calls by that name. As the default library's own code names them, a generic of it made in the program
    // (JSON.stringify with `const TypeError = 1;`). None for any other name
    mlir::Value MLIRGenImpl::resolveLibraryName(mlir::Location location, StringRef name)
    {
        if ((!name.consume_front(".") && !isGeneratingDefaultLib()) || !isLibraryNameOfHelpers(stows(name.str())))
        {
            return mlir::Value();
        }

        if (name == NAN_NAME)
        {
            return getNaN(location);
        }

        if (name == INFINITY_NAME)
        {
            return getInfinity(location);
        }

        auto classInfo = getClassInfoByFullName(name);
        if (!classInfo || !classInfo->classType)
        {
            return mlir::Value();
        }

        return builder.create<mlir_ts::ClassRefOp>(
            location, classInfo->classType,
            mlir::FlatSymbolRefAttr::get(builder.getContext(), classInfo->classType.getName().getValue()));
    }

    // `const n = 5; function f() { m(3); function m(x) { return n(x); } function n(x) { ... } }`: `n` in `f` is its function,
    // known yet or not, and no variable or function of the name around it (it was "not a function to call: a value of type
    // '5'", or the call of the outer `n`). No value where it is not known yet; nothing where no other `n` is around.
    std::optional<mlir::Value> MLIRGenImpl::functionOfBlock(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        for (auto &block : llvm::reverse(blockFunctions))
        {
            auto found = block.outer.find(name);
            if (found == block.outer.end())
            {
                continue;
            }

            // (a variable of a block in it, in the pass over the module's declarations: `{ function f(a: number) {} { const f =
            // (q: number[]) => q[0]; f([5]); } }` gave the array to the outer `f`, #2915)
            for (auto index = block.shadowedBefore; index < shadowedInDiscovery.size(); index++)
            {
                if (shadowedInDiscovery[index].name == name)
                {
                    return std::nullopt;
                }
            }

            // (a variable or a parameter in the block, or in a function of it)
            auto variable = symbolTable.lookup(name).first;
            if (variable != found->getValue() || block.nameSpace->genericFunctionMap.count(name))
            {
                return std::nullopt;
            }

            auto declares = [&](const NamespaceInfo::TypePtr &outer) {
                return outer->functionMap.count(name) || outer->genericFunctionMap.count(name) || outer->globalsMap.count(name);
            };
            auto around = !!variable || declares(rootNamespace);
            for (auto outer = block.nameSpace->parentNamespace; outer && !around; outer = outer->parentNamespace)
            {
                around = declares(outer);
            }

            if (around && block.nameSpace->functionMap.count(name))
            {
                MLIRNamespaceGuard ng(currentNamespace);
                currentNamespace = block.nameSpace;
                return resolveFunctionNameInNamespace(location, name, genContext);
            }

            return around ? std::optional<mlir::Value>(mlir::Value()) : std::nullopt;
        }

        return std::nullopt;
    }

    mlir::Value MLIRGenImpl::resolveIdentifier(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        if (auto value = resolveLibraryName(location, name))
        {
            return value;
        }

        if (!blockFunctions.empty())
        {
            if (auto value = functionOfBlock(location, name, genContext))
            {
                return *value;
            }
        }

        auto value = resolveIdentifierAsVariable(location, name, genContext);
        if (value)
        {
            return value;
        }

        value = resolveIdentifierInNamespace(location, name, genContext);
        if (value)
        {
            return value;
        }

        {
            MLIRNamespaceGuard ng(currentNamespace);

            // search in outer namespaces: every one around this one, a function's or not - a namespace nested in
            // another names the outer one's variables, functions and types unqualified (#1218); it went up
            // through functions' namespaces only, then to the root
            auto rootSearched = false;
            while (currentNamespace->parentNamespace)
            {
                currentNamespace = currentNamespace->parentNamespace;
                rootSearched |= currentNamespace == rootNamespace;
                value = resolveIdentifierInNamespace(location, name, genContext);
                if (value)
                {
                    return value;
                }
            }

            // search in root namespace
            if (!rootSearched)
            {
                currentNamespace = rootNamespace;
                value = resolveIdentifierInNamespace(location, name, genContext);
                if (value)
                {
                    return value;
                }
            }
        }

        // try to resolve 'this' if not resolved yet
        if (genContext.thisType && name == THIS_NAME)
        {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(genContext.thisType)) {
                return builder.create<mlir_ts::ClassRefOp>(
                    location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), 
                    classType.getName().getValue()));
            }

            return builder.create<mlir_ts::TypeRefOp>(location, genContext.thisType);
        }

        if (genContext.thisType && name == SUPER_NAME)
        {
            mlir::Value thisValue;
            auto thisType = genContext.thisType;
            if (!isa<mlir_ts::ClassType>(genContext.thisType) && !isa<mlir_ts::ClassStorageType>(genContext.thisType))
            {
                auto result = mlirGen(location, THIS_ALIAS, genContext);
                if (result.failed_or_no_value()) {
                    return mlir::Value();
                }

                thisValue = V(result);
                thisType = thisValue.getType();
                if (!isa<mlir_ts::ClassType>(thisType) && !isa<mlir_ts::ClassStorageType>(thisType)) {
                    return mlir::Value();
                }
            }
            else
            {
                auto result = mlirGen(location, THIS_NAME, genContext);
                thisValue = V(result);
            }

            auto fullName = isa<mlir_ts::ClassStorageType>(thisType) 
                ? mlir::cast<mlir_ts::ClassStorageType>(thisType).getName().getValue() 
                : mlir::cast<mlir_ts::ClassType>(thisType).getName().getValue();
            auto classInfo = getClassInfoByFullName(fullName);
            // `super` in a class that extends nothing (`superNoModifiersCrash.ts`): read the base of an empty list
            if (!classInfo || classInfo->baseClasses.empty())
            {
                emitError(location) << TSLANG_CODE(20767) << "'super' can only be used in a class that extends another";
                return mlir::Value();
            }

            auto baseClassInfo = classInfo->baseClasses.front();

            // this is access to static base class
            if (thisValue.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                return builder.create<mlir_ts::ClassRefOp>(
                    location, baseClassInfo->classType,
                    mlir::FlatSymbolRefAttr::get(builder.getContext(),
                                                baseClassInfo->classType.getName().getValue()));                   
            }

            return mlirGenPropertyAccessExpression(location, thisValue, baseClassInfo->fullName, genContext);
        }

        // `super` in an arrow in a method (`() => super.m()`): the arrow has the method's `this`, captured, and
        // no type of `this` of its own; `super` is that object's base (it was "can't resolve name: super")
        if (!genContext.thisType && name == SUPER_NAME)
        {
            if (auto thisValue = resolveIdentifier(location, THIS_NAME, genContext))
            {
                auto thisType = thisValue.getType();
                if (auto refType = dyn_cast<mlir_ts::RefType>(thisType))
                {
                    thisType = refType.getElementType();
                    thisValue = builder.create<mlir_ts::LoadOp>(location, thisType, thisValue);
                }

                if (auto classType = dyn_cast<mlir_ts::ClassType>(thisType))
                {
                    auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                    if (classInfo && !classInfo->baseClasses.empty())
                    {
                        return mlirGenPropertyAccessExpression(location, thisValue, classInfo->baseClasses.front()->fullName,
                                                               genContext);
                    }
                }
            }
        }

        // built-in types
        if (name == UNDEFINED_NAME)
        {
            return getUndefined(location);
        }

        if (name == INFINITY_NAME)
        {
            return getInfinity(location);
        }

        if (name == NAN_NAME)
        {
            return getNaN(location);
        }

        // end of built-in types

        value = resolveFullNameIdentifier(location, name, false, genContext);
        if (value)
        {
            return value;
        }

        return mlir::Value();
    }

} // namespace mlirgen
} // namespace typescript
