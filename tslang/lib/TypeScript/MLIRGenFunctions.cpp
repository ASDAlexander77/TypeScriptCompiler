// Function declaration/prototype/body/capture code generation methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"

#include "llvm/ADT/ScopeExit.h"

namespace typescript
{
namespace mlirgen
{

    // Whether control can reach the end of a statement: of a function's body, that is falling off its end, which returns
    // undefined. As TypeScript tells it: by the statements that jump, a condition written `true` or `false`, a switch whose
    // cases are every member of a union (`coveredSwitches`) and a call of a function that never returns (`neverCalls`).
    class NormalCompletion
    {
        const llvm::DenseSet<const void *> &coveredSwitches;
        const llvm::DenseSet<const void *> &neverCalls;

        // a statement a `break` leaves or a `continue` goes on with, and whether one that can be reached does
        struct Target
        {
            SmallVector<std::string> labels;
            bool isLoop;
            bool isSwitch;
            bool left = false;
            bool continued = false;
        };

        SmallVector<Target> targets;
        // the labels written in front of the statement that comes next
        SmallVector<std::string> labels;

        static bool isKeyword(ts::Expression expression, SyntaxKind kind)
        {
            while (expression && expression == SyntaxKind::ParenthesizedExpression)
            {
                expression = expression.as<ts::ParenthesizedExpression>()->expression;
            }

            return expression && expression == kind;
        }

        void jump(ts::Identifier label, bool isBreak)
        {
            auto name = label ? MLIRHelper::getName(label) : std::string();
            for (auto &target : llvm::reverse(targets))
            {
                if (label ? llvm::is_contained(target.labels, name) : target.isLoop || (isBreak && target.isSwitch))
                {
                    (isBreak ? target.left : target.continued) = true;
                    return;
                }
            }
        }

        // `whenDone` is told whether the body's end, or a `continue` of it, is reached
        bool completesLoop(ts::Statement body, llvm::function_ref<bool(bool)> whenDone)
        {
            targets.push_back({std::move(labels), true, false});
            labels.clear();
            auto ends = completes(body);
            auto target = targets.pop_back_val();
            return target.left || whenDone(ends || target.continued);
        }

        bool completesAll(ts::NodeArray<ts::Statement> statements)
        {
            for (auto statement : statements)
            {
                if (!completes(statement))
                {
                    return false;
                }
            }

            return true;
        }

      public:
        NormalCompletion(const llvm::DenseSet<const void *> &coveredSwitches, const llvm::DenseSet<const void *> &neverCalls)
            : coveredSwitches(coveredSwitches), neverCalls(neverCalls)
        {
        }

        bool completes(ts::Statement statement)
        {
            if (!statement)
            {
                return true;
            }

            SyntaxKind kind = statement;
            if (kind != SyntaxKind::LabeledStatement && kind != SyntaxKind::WhileStatement && kind != SyntaxKind::DoStatement
                && kind != SyntaxKind::ForStatement && kind != SyntaxKind::ForInStatement && kind != SyntaxKind::ForOfStatement)
            {
                // `a: { ... break a; ... }`
                if (!labels.empty())
                {
                    targets.push_back({std::move(labels), false, false});
                    labels.clear();
                    auto ends = completes(statement);
                    return targets.pop_back_val().left || ends;
                }
            }

            switch (kind)
            {
            case SyntaxKind::ReturnStatement:
            case SyntaxKind::ThrowStatement:
                return false;
            case SyntaxKind::BreakStatement:
                jump(statement.as<ts::BreakStatement>()->label, true);
                return false;
            case SyntaxKind::ContinueStatement:
                jump(statement.as<ts::ContinueStatement>()->label, false);
                return false;
            case SyntaxKind::ExpressionStatement:
                return !neverCalls.contains(static_cast<const void *>(Node(statement).operator->()));
            case SyntaxKind::Block:
                return completesAll(statement.as<ts::Block>()->statements);
            case SyntaxKind::WithStatement:
                return completes(statement.as<ts::WithStatement>()->statement);
            case SyntaxKind::LabeledStatement:
            {
                auto labeled = statement.as<ts::LabeledStatement>();
                labels.push_back(MLIRHelper::getName(labeled->label));
                return completes(labeled->statement);
            }
            case SyntaxKind::IfStatement:
            {
                auto ifStatement = statement.as<ts::IfStatement>();
                auto thenEnds = !isKeyword(ifStatement->expression, SyntaxKind::FalseKeyword) && completes(ifStatement->thenStatement);
                auto elseEnds = !isKeyword(ifStatement->expression, SyntaxKind::TrueKeyword) && completes(ifStatement->elseStatement);
                return thenEnds || elseEnds;
            }
            case SyntaxKind::TryStatement:
            {
                auto tryStatement = statement.as<ts::TryStatement>();
                auto before = targets;
                auto ends = completes(tryStatement->tryBlock.as<ts::Statement>());
                if (tryStatement->catchClause)
                {
                    ends = completes(tryStatement->catchClause->block.as<ts::Statement>()) || ends;
                }

                if (tryStatement->finallyBlock)
                {
                    // (a `finally` that does not end takes the place of the jumps through it)
                    auto after = targets;
                    targets = before;
                    if (!completes(tryStatement->finallyBlock.as<ts::Statement>()))
                    {
                        return false;
                    }

                    for (size_t index = 0; index < targets.size(); index++)
                    {
                        targets[index].left |= after[index].left;
                        targets[index].continued |= after[index].continued;
                    }
                }

                return ends;
            }
            case SyntaxKind::WhileStatement:
            {
                auto whileStatement = statement.as<ts::WhileStatement>();
                return completesLoop(whileStatement->statement,
                                     [&](bool) { return !isKeyword(whileStatement->expression, SyntaxKind::TrueKeyword); });
            }
            case SyntaxKind::DoStatement:
            {
                auto doStatement = statement.as<ts::DoStatement>();
                return completesLoop(doStatement->statement, [&](bool tests) {
                    return tests && !isKeyword(doStatement->expression, SyntaxKind::TrueKeyword);
                });
            }
            case SyntaxKind::ForStatement:
            {
                auto forStatement = statement.as<ts::ForStatement>();
                return completesLoop(forStatement->statement, [&](bool) {
                    return forStatement->condition && !isKeyword(forStatement->condition, SyntaxKind::TrueKeyword);
                });
            }
            case SyntaxKind::ForInStatement:
                return completesLoop(statement.as<ts::ForInStatement>()->statement, [](bool) { return true; });
            case SyntaxKind::ForOfStatement:
                return completesLoop(statement.as<ts::ForOfStatement>()->statement, [](bool) { return true; });
            case SyntaxKind::SwitchStatement:
            {
                // a clause falls through to the next one, so only the end of the last clause - or a break - leaves it;
                // without a default no clause may run at all, unless the cases are every value there is (#2310)
                auto clauses = statement.as<ts::SwitchStatement>()->caseBlock->clauses;
                auto ends = clauses.size() == 0 || !coveredSwitches.contains(static_cast<const void *>(Node(statement).operator->()));
                targets.push_back({{}, false, true});
                auto lastEnds = true;
                for (auto clause : clauses)
                {
                    ends &= clause != SyntaxKind::DefaultClause;
                    lastEnds = completesAll(clause->statements);
                }

                return targets.pop_back_val().left || ends || lastEnds;
            }
            default:
                return true;
            }
        }
    };

    // a function body whose end is reachable: falling off it returns undefined
    static bool bodyFallsOffEnd(ts::Node body, const llvm::DenseSet<const void *> &coveredSwitches,
                                const llvm::DenseSet<const void *> &neverCalls)
    {
        return body == SyntaxKind::Block && NormalCompletion(coveredSwitches, neverCalls).completes(body.as<ts::Statement>());
    }


    std::tuple<mlir::LogicalResult, bool, std::vector<std::shared_ptr<FunctionParamDOM>>> MLIRGenImpl::mlirGenParameters(
        SignatureDeclarationBase parametersContextAST, const GenContext &genContext)
    {
        // to remove variables such as "this" from scope after using it in params context
        SymbolTableScopeT varScope(symbolTable);

        auto isGenericTypes = false;
        std::vector<std::shared_ptr<FunctionParamDOM>> params;

        // a tag's strings, which have a `raw` (templateStringsArray)
        for (auto parameter : parametersContextAST->parameters)
        {
            if (parameter->initializer && !parameter->type)
            {
                makeNumbers(parameter, parameter->initializer, parameter->type, genContext);
            }

            if (parameter->name == SyntaxKind::Identifier && parameter->type && parameter->type == SyntaxKind::TypeReference)
            {
                auto typeName = parameter->type.as<TypeReferenceNode>()->typeName;
                if (typeName == SyntaxKind::Identifier && MLIRHelper::getName(typeName.as<ts::Identifier>()) == "TemplateStringsArray")
                {
                    templateStringsParameters.insert(MLIRHelper::getName(parameter->name.as<ts::Identifier>()));
                }
            }
        }

        SyntaxKind kind = parametersContextAST;
        // add this param
        auto isStatic = 
            hasModifier(parametersContextAST->parent, SyntaxKind::StaticKeyword) 
            || hasModifier(parametersContextAST, SyntaxKind::StaticKeyword);

        if (parametersContextAST->parent == SyntaxKind::InterfaceDeclaration)
        {
            params.push_back(std::make_shared<FunctionParamDOM>(THIS_NAME, getOpaqueType(), loc(parametersContextAST)));
        }
        else if (!isStatic &&
            (kind == SyntaxKind::MethodDeclaration || kind == SyntaxKind::Constructor ||
             kind == SyntaxKind::GetAccessor || kind == SyntaxKind::SetAccessor))
        {
            if (kind == SyntaxKind::GetAccessor || kind == SyntaxKind::SetAccessor)
            {
                accessorNames.insert(MLIRHelper::getName(parametersContextAST->name));
            }

            params.push_back(
                std::make_shared<FunctionParamDOM>(THIS_NAME, genContext.thisType, loc(parametersContextAST)));

            // A `this:` written on a method naming another type (`doSomething(this: Example)`) is what its body,
            // and its parameters' default values, see `this` as (USER RULING on #1469). The receiver stays the
            // method's class: it is cast to that type in the body when the class converts to it, and a call on an
            // instance of a class that does not is refused (checkWrittenThisOfMethodCall).
            // Only a method with a body: a declared one's `this:` (`declare class String { charAt(this: string, ...) }`
            // of lib.d.ts) annotates the receiver its implementation already has, the String object.
            auto bodyThisType = genContext.thisType;
            if (kind == SyntaxKind::MethodDeclaration && genContext.thisType
                && isa<mlir_ts::ClassType>(genContext.thisType)
                && !!parametersContextAST.as<MethodDeclaration>()->body)
            {
                for (auto formalParam : parametersContextAST->parameters)
                {
                    if (formalParam->name == SyntaxKind::Identifier
                        && MLIRHelper::getName(formalParam->name) == THIS_NAME && formalParam->type
                        && formalParam->type != SyntaxKind::VoidKeyword && formalParam->type != SyntaxKind::ThisType)
                    {
                        auto writtenThisType = getType(formalParam->type, genContext);
                        if (writtenThisType && writtenThisType != genContext.thisType)
                        {
                            params.front()->setWrittenThisType(writtenThisType);
                            bodyThisType = writtenThisType;
                        }
                    }
                }
            }

            // a parameter's default value is evaluated here for its type, and may read `this` - in an arrow too
            // (`bar(f = () => this)`), which captures it: named, as an explicit `this:` is below ("can't resolve
            // name: this")
            if (genContext.thisType && isa<mlir_ts::ClassType>(genContext.thisType)
                && llvm::any_of(parametersContextAST->parameters, [](auto parameter) { return !!parameter->initializer; }))
            {
                auto location = loc(parametersContextAST);
                auto varDecl = std::make_shared<VariableDeclarationDOM>(THIS_NAME, bodyThisType, location);
                auto typeRefVal = builder.create<mlir_ts::TypeRefOp>(location, bodyThisType);
                declare(location, varDecl, typeRefVal, genContext);
            }
        }
        // (not an arrow's in a static method, whose `this` is the class itself, known by its type: no value of it is given)
        else if (!isStatic && genContext.thisType && !!parametersContextAST->parent &&
            !(genContext.staticThis && isa<mlir_ts::ClassType>(genContext.thisType) && kind == SyntaxKind::ArrowFunction) &&
            (kind == SyntaxKind::FunctionExpression ||
             kind == SyntaxKind::ArrowFunction))
        {            
            // TODO: this is very tricky code, if we rediscover function again and if by any chance thisType is not null, it will append thisType to lambda which very wrong code
            params.push_back(
                std::make_shared<FunctionParamDOM>(THIS_NAME, genContext.thisType, loc(parametersContextAST)));
        }

        auto formalParams = parametersContextAST->parameters;
        // two parameters of one name (`function f(a, a)`): a SyntaxError of strict code, which tslang's is, as tsc's
        // "Duplicate identifier" (#1906: the second was taken)
        llvm::StringSet<> parameterNames;
        for (auto arg : formalParams)
        {
            if (arg->name != SyntaxKind::Identifier)
            {
                continue;
            }

            auto name = MLIRHelper::getName(arg->name);
            if (!name.empty() && !parameterNames.insert(name).second)
            {
                emitError(loc(arg)) << TSLANG_CODE(20872) << "duplicate parameter name '" << name << "'";
                return {mlir::failure(), false, params};
            }
        }

        // a "use strict" of a body whose parameters are not simple (a default value, a rest, a pattern): a SyntaxError in
        // JavaScript, tsc's TS1346 (#1905)
        if (auto kind = (SyntaxKind)parametersContextAST;
            kind == SyntaxKind::FunctionDeclaration || kind == SyntaxKind::FunctionExpression || kind == SyntaxKind::ArrowFunction
            || kind == SyntaxKind::MethodDeclaration || kind == SyntaxKind::Constructor)
        {
            auto nonSimple = llvm::any_of(formalParams, [](auto arg) {
                return !!arg->initializer || !!arg->dotDotDotToken || arg->name != SyntaxKind::Identifier;
            });
            auto body = parametersContextAST.as<FunctionLikeDeclarationBase>()->body;
            if (nonSimple && body && body == SyntaxKind::Block)
            {
                for (auto statement : body.as<ts::Block>()->statements)
                {
                    if (statement != SyntaxKind::ExpressionStatement
                        || statement.as<ExpressionStatement>()->expression != SyntaxKind::StringLiteral)
                    {
                        break;
                    }

                    if (statement.as<ExpressionStatement>()->expression.as<ts::StringLiteral>()->text == S("use strict"))
                    {
                        emitError(loc(statement)) << TSLANG_CODE(20873) << "a function whose parameters have a default value, a rest or a pattern can't "
                                                  << "have a \"use strict\" directive";
                        return {mlir::failure(), false, params};
                    }
                }
            }
        }

        for (auto [index, arg] : enumerate(formalParams))
        {
            if (MLIRHelper::hasDecorator(arg, WEAK_DECORATOR))
            {
                return {refuseWeakDecorator(arg), false, params};
            }

            auto namePtr = MLIRHelper::getName(arg->name, stringAllocator);
            if (namePtr.empty())
            {
                namePtr = getArgumentName(index);
            }

            // A written `this:` on a method only annotates the receiver the method already has; as a
            // parameter of its own it shifted every argument by one slot.
            if (namePtr == THIS_NAME && !params.empty() && params.front()->getName() == THIS_NAME)
            {
                continue;
            }

            // ...and on a static method (`static create(this: typeof Model, n: string)`): its `this` is the class, known by
            // its type, which no argument gives (#1880: "Expected 2 arguments, but got 1"). Only one of `typeof` a class: a
            // `static class Number { static toString(this: number) }` adds a method to its type's values, `this` given
            if (namePtr == THIS_NAME && isStatic && arg->type && arg->type == SyntaxKind::TypeQuery
                && (kind == SyntaxKind::MethodDeclaration || kind == SyntaxKind::GetAccessor || kind == SyntaxKind::SetAccessor))
            {
                continue;
            }

            // `this: void` says the function uses no `this`: no parameter at all ("'Void' can't be used as
            // parameter type")
            if (namePtr == THIS_NAME && arg->type && arg->type == SyntaxKind::VoidKeyword)
            {
                continue;
            }

            auto isBindingPattern = arg->name == SyntaxKind::ObjectBindingPattern || arg->name == SyntaxKind::ArrayBindingPattern;

            mlir::Type type;
            auto isMultiArgs = !!arg->dotDotDotToken;
            auto isOptional = !!arg->questionToken;
            restTypeAsArray(arg);
            auto typeParameter = arg->type;

            // (an untyped parameter, `item => ...`, is where its errors are: they were at "<unknown>:0")
            auto location = typeParameter ? loc(typeParameter) : loc(arg);

            if (typeParameter)
            {
                type = getType(typeParameter, genContext);

                // a C function's callback is a bare code pointer (CDECL_DECORATOR)
                if (auto hybridFuncType = dyn_cast_or_null<mlir_ts::HybridFunctionType>(type))
                {
                    if (MLIRHelper::hasDecorator(parametersContextAST, CDECL_DECORATOR))
                    {
                        type = mlir_ts::FunctionType::get(builder.getContext(), hybridFuncType.getInputs(),
                                                          hybridFuncType.getResults(), hybridFuncType.isVarArg());
                    }
                }

                // a GPU kernel's typed array (`a: Float32Array`) is an array of its elements there (docs/gpu.md):
                // a launch, and a call on the CPU, give it the typed array's view (mlirGenTypedArrayView)
                if (auto typedElement = typedArrayElementType(type);
                    typedElement && (MLIRHelper::hasDecorator(parametersContextAST, "kernel") ||
                                     MLIRHelper::hasDecorator(parametersContextAST, "gpu") ||
                                     MLIRHelper::hasDecorator(parametersContextAST, "npu")))
                {
                    // a Uint8ClampedArray is a u8[] there whose writes are clamped (mlirGenClampedWrite)
                    if (isClampedTypedArray(type))
                    {
                        gpuClampedParams[MLIRHelper::getName(parametersContextAST->name, stringAllocator).str()]
                            .insert(namePtr.str());
                    }

                    type = mlir_ts::ArrayType::get(typedElement);
                }

                // ...and an array of an object type (`ps: { x: number, y: number }[]`) an array of its fields' tuples
                // there, held by value as the GPU has them (object-literal references stage 5): a launch copies each
                // object's fields in and back (gpuObjectArrayCopiers)
                if (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(type);
                    arrayType && isa<mlir_ts::ObjectType>(arrayType.getElementType()) &&
                    (MLIRHelper::hasDecorator(parametersContextAST, "kernel") ||
                     MLIRHelper::hasDecorator(parametersContextAST, "gpu") ||
                     MLIRHelper::hasDecorator(parametersContextAST, "npu")))
                {
                    if (auto valueTuple = gpuValueTupleOf(arrayType.getElementType());
                        valueTuple != arrayType.getElementType())
                    {
                        type = mlir_ts::ArrayType::get(valueTuple);
                    }
                }
            }

            // special case, setup 'this' and type provided
            if (namePtr == THIS_NAME && type) 
            {
                // NOTE: upward mailbox: explicit this-parameter type must reach the prototype chain - see GenContext
                const_cast<GenContext &>(genContext).thisType = type;
                LLVM_DEBUG(dbgs() << "\n!! param " << THIS_NAME << " mapped to type " << type << "\n");

                auto varDecl = std::make_shared<VariableDeclarationDOM>(THIS_NAME, type, location);
                auto typeRefVal = builder.create<mlir_ts::TypeRefOp>(location, type);
                declare(location, varDecl, typeRefVal, genContext);
            }

            // process init value
            auto initializer = arg->initializer;
            if (initializer)
            {
                GenContext defaultGenContext(genContext);
                defaultGenContext.evaluatingParameterDefault = true;
                setReceiverOfFunctionType(defaultGenContext, type);
                // (`k: (x: T) => number = (v) => 1` of a T not known yet: made now, with nothing to type its `v`, the callback was
                // taken for a generic function for good, #3009)
                auto isOfGenericFunction = type && mth.isAnyFunctionType(mth.stripOptionalType(type)) && mth.isGenericType(type);
                auto evalType = isOfGenericFunction ? type : evaluate(initializer, defaultGenContext);
                // a default of no value (`x: number = (() => { throw e; })()`, a call of a function returning nothing)
                // with its type written: the parameter may still be left out (it was "Expected 1 arguments", #1911)
                if ((!evalType || isa<mlir_ts::VoidType>(evalType)) && !mth.isNoneType(type))
                {
                    isOptional = true;
                }

                if (evalType && isa<mlir_ts::VoidType>(evalType))
                {
                    evalType = mlir::Type();
                }

                if (evalType)
                {
                    evalType = mth.wideStorageType(evalType);

                    // a function given as the default (`f = () => this.n`) may be a closure, which a plain function
                    // type has no room for: held as a hybrid one, as a `let` given an arrow is (cast to the plain
                    // type, the closure lost its captures - "invalid cast" in lowering)
                    if (auto funcType = dyn_cast<mlir_ts::FunctionType>(evalType); funcType && !funcType.isCVarArg())
                    {
                        evalType = mlir_ts::HybridFunctionType::get(builder.getContext(), funcType);
                    }
                    // ...and so is the closure itself, as the default is evaluated where it captures (a bound function
                    // whose first input is its capture box): typed so, the parameter disagreed with the signature, and a
                    // plain function given for it was called with the box - "function signature mismatch" in wasm
                    else if (auto boundFuncType = dyn_cast<mlir_ts::BoundFunctionType>(evalType);
                             boundFuncType && boundFuncType.getInputs().size() > 0)
                    {
                        evalType = mlir_ts::HybridFunctionType::get(
                            builder.getContext(),
                            mlir_ts::FunctionType::get(builder.getContext(), boundFuncType.getInputs().drop_front(),
                                                       boundFuncType.getResults(), boundFuncType.isVarArg()));
                    }
                    // a class given as the default (`zz = C`, a static method's `zz = this`) is the class's value, as
                    // `var k = C` is; the evaluated type alone is that of an instance ("failed to legalize 'ts.ClassRef'")
                    else if (isa<mlir_ts::ClassType>(evalType))
                    {
                        evaluate(
                            initializer,
                            [&](mlir::Value value) {
                                if (auto classRefOp = value.getDefiningOp<mlir_ts::ClassRefOp>();
                                    classRefOp && !getValueClassInfo(classRefOp.getType()))
                                {
                                    evalType = mlir_ts::ClassValueType::get(classRefOp.getType());
                                }
                            },
                            defaultGenContext);
                    }

                    // TODO: set type if not provided
                    isOptional = true;
                    // `{ x = 2, y = 3 } = {}`, `[a = 1, b = 2] = []`: of the type the pattern gives, as TypeScript types
                    // it - the empty default has no fields to read ("Can't resolve property 'x' of type {}", #1859)
                    auto emptyDefault = (arg->name == SyntaxKind::ObjectBindingPattern && initializer == SyntaxKind::ObjectLiteralExpression
                                         && initializer.as<ObjectLiteralExpression>()->properties.empty())
                        || (arg->name == SyntaxKind::ArrayBindingPattern && initializer == SyntaxKind::ArrayLiteralExpression
                            && initializer.as<ArrayLiteralExpression>()->elements.empty());
                    if (mth.isNoneType(type) && emptyDefault)
                    {
                        type = mlirGenParameterObjectOrArrayBinding(arg->name, genContext);
                    }

                    if (mth.isNoneType(type))
                    {
                        type = evalType;

                        // `by = end > start ? 1 : -1`: of the type its literals are of, as one literal's is (a union of
                        // the two took no other argument, #1972)
                        if (isa<mlir_ts::UnionType>(type))
                        {
                            type = mth.mergeUnionType(location, type);
                        }

                        // `(ctx, max = 3) => ...` given where the type says `max` is a number: a number, as TypeScript
                        // types it from there, not the integer its default is - which a 2.5 given for it would lose
                        // its fraction in (#1502)
                        if (isa<mlir::IntegerType>(evalType) && genContext.receiverFuncType
                            && mth.isAnyFunctionType(genContext.receiverFuncType))
                        {
                            auto receiverInputs = mth.getParamsFromFuncRef(genContext.receiverFuncType);
                            mlir::Type receiverType;
                            if (mth.getVarArgFromFuncRef(genContext.receiverFuncType) && !receiverInputs.empty()
                                && index >= receiverInputs.size() - 1)
                            {
                                auto restIndex = index - (receiverInputs.size() - 1);
                                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(receiverInputs.back()))
                                {
                                    receiverType = arrayType.getElementType();
                                }
                                else if (auto tupleType = dyn_cast<mlir_ts::TupleType>(receiverInputs.back());
                                         tupleType && restIndex < tupleType.size())
                                {
                                    receiverType = tupleType.getFieldInfo(restIndex).type;
                                }
                            }
                            else if (index < receiverInputs.size())
                            {
                                receiverType = receiverInputs[index];
                            }

                            if (receiverType && isa<mlir_ts::NumberType>(mth.stripOptionalType(receiverType)))
                            {
                                type = mth.stripOptionalType(receiverType);
                            }
                        }
                    }
                }
            }

            if (mth.isNoneType(type) && genContext.receiverFuncType && mth.isAnyFunctionType(genContext.receiverFuncType))
            {
                type = receiverParameterType(genContext.receiverFuncType, index, isMultiArgs);
                if (!type)
                {
                    emitError(location) << TSLANG_CODE(20509) << "can't resolve type for parameter '" << namePtr << "', the receiver function has less parameters.";
                    return {mlir::failure(), isGenericTypes, params};                    
                }

                LLVM_DEBUG(dbgs() << "\n!! param " << namePtr << " mapped to type " << type << "\n");

                isGenericTypes |= mth.isGenericType(type);
            }

            // an untyped rest parameter is an `any[]`, and a pattern over it (`...[a, b]`) reads that
            if (mth.isNoneType(type) && isBindingPattern && isMultiArgs && !initializer)
            {
                type = getArrayType(getAnyType());
            }

            // in case of binding
            if (mth.isNoneType(type) && isBindingPattern)
            {
                type = mlirGenParameterObjectOrArrayBinding(arg->name, genContext);
                LLVM_DEBUG(dbgs() << "\n!! binding param " << namePtr << " is type " << type << "\n");
            }

            // a set accessor's value without a type is of the type its get accessor returns
            if (mth.isNoneType(type) && kind == SyntaxKind::SetAccessor && !typeParameter && !initializer)
            {
                auto [result, getAccessorType] = getPairedGetAccessorType(parametersContextAST, genContext);
                if (mlir::failed(result))
                {
                    return {mlir::failure(), isGenericTypes, params};
                }

                if (getAccessorType)
                {
                    type = getAccessorType;
                    isGenericTypes |= mth.isGenericType(type);
                }
            }

            if (mth.isNoneType(type))
            {
                if (!typeParameter && !initializer)
                {
#ifndef ANY_AS_DEFAULT
                    if (!genContext.allowPartialResolve && !genContext.dummyRun)
                    {
                        auto funcName = MLIRHelper::getName(parametersContextAST->name);
                        emitError(loc(arg)) << TSLANG_CODE(20510)
                            << "type of parameter '" << namePtr
                            << "' is not provided, parameter must have type or initializer, function: " << funcName;
                    }
                    return {mlir::failure(), isGenericTypes, params};
#else
                    emitWarning(loc(parametersContextAST)) << TSLANG_CODE(20511) << "type for parameter '" << namePtr << "' is any";
                    type = getAnyType();
#endif
                }
                else
                {
                    emitError(location) << TSLANG_CODE(20512) << "can't resolve type for parameter '" << namePtr << "'";
                    return {mlir::failure(), isGenericTypes, params};
                }
            }

            // `p: E[K]` of a member that is void (`{ logout: void }`): given `undefined`, or nothing (#2247). Not a parameter
            // written `void`
            // (`next(value?: TNext)` of a `Generator<T, void, void>` too, #3007)
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type);
                optionalType && isa<mlir_ts::VoidType>(optionalType.getElementType()) && arg->type && arg->type != SyntaxKind::VoidKeyword)
            {
                type = getOptionalType(getUndefinedType());
            }
            else if (isa<mlir_ts::VoidType>(type) && arg->type && arg->type != SyntaxKind::VoidKeyword)
            {
                type = getUndefinedType();
            }

            if (isa<mlir_ts::VoidType>(type))
            {
                emitError(location) << TSLANG_CODE(20513) << "'Void' can't be used as parameter type";
                return {mlir::failure(), isGenericTypes, params};
            }

            // `function assertNever(x: never)`: only a value narrowed to nothing can be given for it, so a
            // call that compiles is never reached. A `never` tslang computed (an intersection it can't
            // express) stays an error.
            if (isa<mlir_ts::NeverType>(type) && !(typeParameter && typeParameter == SyntaxKind::NeverKeyword))
            {
                emitError(location) << TSLANG_CODE(20514) << "'Never' can't be used as parameter type";
                return {mlir::failure(), isGenericTypes, params};
            }

            // the arguments a rest parameter takes are put in an array: one of a number type only
            // failed the module's verification
            auto restBaseType = mth.getBaseType(type);
            if (isMultiArgs
                && (mth.isNumericType(restBaseType) || isa<mlir_ts::StringType>(restBaseType)
                    || isa<mlir_ts::BooleanType>(restBaseType) || isa<mlir_ts::BigIntType>(restBaseType)
                    || isa<mlir_ts::CharType>(restBaseType)))
            {
                emitError(loc(arg)) << TSLANG_CODE(20515) << "A rest parameter must be of an array type, not '" << to_print(type) << "'";
                return {mlir::failure(), isGenericTypes, params};
            }

            if (isBindingPattern)
            {
                params.push_back(
                    std::make_shared<FunctionParamDOM>(
                        namePtr, type, loc(arg), isOptional, isMultiArgs, initializer, arg->name));
            }
            else
            {
                params.push_back(
                    std::make_shared<FunctionParamDOM>(
                        namePtr, type, loc(arg), isOptional, isMultiArgs, initializer));

                // a later parameter's default may read this one (`function f(x: number, y = x * 2)`): its type is
                // evaluated here, so the name has to be known by then
                // ...and so may its type (`function f(a: number, b: typeof a)`)
                auto laterHasInitializer = std::any_of(formalParams.begin() + index + 1, formalParams.end(),
                                                       [](auto later) {
                                                           return !!later->initializer
                                                               || (later->type && later->type == SyntaxKind::TypeQuery);
                                                       });
                if (laterHasInitializer)
                {
                    auto varDecl = std::make_shared<VariableDeclarationDOM>(namePtr, type, loc(arg));
                    auto typeRefVal = builder.create<mlir_ts::TypeRefOp>(loc(arg), type);
                    declare(loc(arg), varDecl, typeRefVal, genContext);
                }
            }
        }

        return {mlir::success(), isGenericTypes, params};
    }

    // A function's declared return type, its parameters names in it when it queries them (`(a: number): typeof a`,
    // `{ a: typeof a }`). Only then: the type references made for them stay in the module as they are made here.
    // Each place that works the return type out again (a generic's instance, a body's discovery) has them too: a
    // generic's instance could not resolve `typeof a` of `g<T>(a: T): { a: typeof a }` (GitHub #1444)
    mlir::Type MLIRGenImpl::getReturnTypeQueryingParams(TypeNode returnTypeAST, const FunctionPrototypeDOM::TypePtr &funcProto,
                                                        const GenContext &genContext)
    {
        GenContext paramsGenContext(genContext);
        paramsGenContext.funcProto = funcProto;

        auto queriesNames = false;
        {
            ts::FuncT<> visitNode;
            ts::ArrayFuncT<> visitArray;
            visitNode = [&](Node node) -> Node {
                if (!node || queriesNames)
                {
                    return undefined;
                }

                if (node == SyntaxKind::TypeQuery)
                {
                    queriesNames = true;
                    return undefined;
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
            visitNode(returnTypeAST);
        }

        SymbolTableScopeT paramsScope(symbolTable);
        if (queriesNames && funcProto)
        {
            for (const auto &param : funcProto->getParams())
            {
                if (param->getName().empty() || param->getName() == THIS_NAME || !param->getType())
                {
                    continue;
                }

                auto varDecl = std::make_shared<VariableDeclarationDOM>(param->getName(), param->getType(), param->getLoc());
                auto typeRefVal = builder.create<mlir_ts::TypeRefOp>(param->getLoc(), param->getType());
                declare(param->getLoc(), varDecl, typeRefVal, paramsGenContext);
            }
        }

        return getType(returnTypeAST, paramsGenContext);
    }

    // the type a class's set accessor takes when its parameter has none: what the get accessor of the
    // same name returns. No type when the class has no such get accessor; a failure while the get
    // accessor, declared after the set accessor, is not resolved yet (mlirGenClassMembers retries it).
    std::tuple<mlir::LogicalResult, mlir::Type> MLIRGenImpl::getPairedGetAccessorType(
        SignatureDeclarationBase setAccessorAST, const GenContext &genContext)
    {
        auto parent = setAccessorAST->parent;
        if (parent != SyntaxKind::ClassDeclaration && parent != SyntaxKind::ClassExpression)
        {
            return {mlir::success(), mlir::Type()};
        }

        auto [name, nameResult] = getNameForMethod(setAccessorAST, genContext);
        if (!nameResult || name.empty())
        {
            return {mlir::success(), mlir::Type()};
        }

        auto isStatic = hasModifier(setAccessorAST, SyntaxKind::StaticKeyword);
        FunctionLikeDeclarationBase getAccessorAST;
        for (auto &classMember : parent.as<ClassLikeDeclaration>()->members)
        {
            if (classMember != SyntaxKind::GetAccessor || hasModifier(classMember, SyntaxKind::StaticKeyword) != isStatic)
            {
                continue;
            }

            auto getAccessor = classMember.as<FunctionLikeDeclarationBase>();
            auto [getName, getNameResult] = getNameForMethod(getAccessor, genContext);
            if (getNameResult && getName == name)
            {
                getAccessorAST = getAccessor;
                break;
            }
        }

        if (!getAccessorAST)
        {
            return {mlir::success(), mlir::Type()};
        }

        if (getAccessorAST->type)
        {
            auto type = getType(getAccessorAST->type, genContext);
            return {type ? mlir::success() : mlir::failure(), type};
        }

        // the type the get accessor's body gives it, once the get accessor is registered
        if (genContext.thisClassType)
        {
            if (auto classInfo = getClassInfoByFullName(genContext.thisClassType.getName().getValue()))
            {
                auto accessorIndex = classInfo->getAccessorIndex(name);
                if (accessorIndex >= 0)
                {
                    auto &getFunc = classInfo->accessors[accessorIndex].get;
                    if (getFunc)
                    {
                        return {mlir::success(), getFunc.funcType.getNumResults() > 0
                                                     ? getFunc.funcType.getResult(0)
                                                     : mlir::Type()};
                    }
                }
            }
        }

        return {mlir::failure(), mlir::Type()};
    }

    std::tuple<std::string, std::string> MLIRGenImpl::getNameOfFunction(SignatureDeclarationBase signatureDeclarationBaseAST,
                                                           const GenContext &genContext)
    {
        auto name = getNameWithArguments(signatureDeclarationBaseAST, genContext);
        std::string objectOwnerName;
        if (signatureDeclarationBaseAST->parent == SyntaxKind::ClassDeclaration ||
            signatureDeclarationBaseAST->parent == SyntaxKind::ClassExpression)
        {
            objectOwnerName =
                getNameWithArguments(signatureDeclarationBaseAST->parent.as<ClassDeclaration>(), genContext);
        }
        else if (signatureDeclarationBaseAST->parent == SyntaxKind::InterfaceDeclaration)
        {
            objectOwnerName =
                getNameWithArguments(signatureDeclarationBaseAST->parent.as<InterfaceDeclaration>(), genContext);
        }
        else if (signatureDeclarationBaseAST->parent == SyntaxKind::ObjectLiteralExpression
                 && isa_and_nonnull<mlir_ts::ObjectType>(genContext.thisType)
                 && isa<mlir_ts::ObjectStorageType>(mlir::cast<mlir_ts::ObjectType>(genContext.thisType).getStorageType()))
        {
            // (an object literal whose type is not made yet has no `this` type: it is named by the function, below)
            objectOwnerName = mlir::cast<mlir_ts::ObjectStorageType>(
                mlir::cast<mlir_ts::ObjectType>(genContext.thisType).getStorageType()).getName().getValue();
        }
        else if (genContext.funcOp)
        {
            mlir_ts::FuncOp funcOp = genContext.funcOp;
            objectOwnerName = funcOp.getSymName().str();
        }

        // A static method or accessor whose class has an instance one of the same name (TypeScript allows
        // `compare(other)` beside `static compare(a, b)`): the two are two functions, and the static one's
        // symbol says so. A static member with no such twin keeps its plain name, which a library built
        // before has.
        auto staticTwin = [&]() {
            if (!hasModifier(signatureDeclarationBaseAST, SyntaxKind::StaticKeyword)
                || (signatureDeclarationBaseAST->parent != SyntaxKind::ClassDeclaration
                    && signatureDeclarationBaseAST->parent != SyntaxKind::ClassExpression))
            {
                return false;
            }

            SyntaxKind kind = signatureDeclarationBaseAST;
            auto memberName = MLIRHelper::getName(signatureDeclarationBaseAST->name);
            for (auto member : signatureDeclarationBaseAST->parent.as<ClassLikeDeclaration>()->members)
            {
                if (member != kind || hasModifier(member, SyntaxKind::StaticKeyword) || !member->name)
                {
                    continue;
                }

                if (MLIRHelper::getName(member->name) == memberName)
                {
                    return true;
                }
            }

            return false;
        };
        auto staticPrefix = staticTwin() ? std::string(STATIC_NAME) + "_" : std::string();

        // A method of a class merged with a namespace that has a function of the same name (`class C { foo() }` and
        // `namespace C { export function foo() }`): both were the symbol `C.foo` ("redefinition of symbol named
        // 'C.foo'"). The namespace's function keeps it, which is how its namespace finds it; the method is named
        // with a `.` (TSLANG 178).
        auto namespaceTwin = [&]() {
            if (signatureDeclarationBaseAST != SyntaxKind::MethodDeclaration
                || signatureDeclarationBaseAST->parent != SyntaxKind::ClassDeclaration)
            {
                return false;
            }

            if (!namespaceTwinMethods)
            {
                // (the parents of statements are not kept: the source file is looked through once, by name)
                llvm::StringSet<> methods;
                llvm::StringSet<> namespaceFunctions;
                if (sourceFile)
                {
                    ts::VisitorAST visitor([&](ts::Node node) {
                        if (node == SyntaxKind::ClassDeclaration && node.as<ClassDeclaration>()->name)
                        {
                            auto className = MLIRHelper::getName(node.as<ClassDeclaration>()->name);
                            for (auto member : node.as<ClassDeclaration>()->members)
                            {
                                if (member == SyntaxKind::MethodDeclaration && member->name)
                                {
                                    methods.insert(className + "." + MLIRHelper::getName(member->name));
                                }
                            }
                        }
                        else if (node == SyntaxKind::ModuleDeclaration
                                 && node.as<ModuleDeclaration>()->body == SyntaxKind::ModuleBlock)
                        {
                            auto namespaceName = MLIRHelper::getName(node.as<ModuleDeclaration>()->name);
                            for (auto inner : node.as<ModuleDeclaration>()->body.as<ModuleBlock>()->statements)
                            {
                                if (inner == SyntaxKind::FunctionDeclaration && inner.as<FunctionDeclaration>()->name)
                                {
                                    namespaceFunctions.insert(namespaceName + "."
                                                              + MLIRHelper::getName(inner.as<FunctionDeclaration>()->name));
                                }
                            }
                        }
                    });
                    visitor.visit(sourceFile);
                }

                namespaceTwinMethods.emplace();
                for (auto &method : methods)
                {
                    if (namespaceFunctions.contains(method.getKey()))
                    {
                        namespaceTwinMethods->insert(method.getKey());
                    }
                }
            }

            auto classDeclaration = signatureDeclarationBaseAST->parent.as<ClassDeclaration>();
            if (!classDeclaration->name || namespaceTwinMethods->empty())
            {
                return false;
            }

            return namespaceTwinMethods->contains(MLIRHelper::getName(classDeclaration->name) + "."
                                                  + MLIRHelper::getName(signatureDeclarationBaseAST->name));
        };
        if (namespaceTwin())
        {
            staticPrefix = "." + staticPrefix;
        }

        if (signatureDeclarationBaseAST == SyntaxKind::MethodDeclaration)
        {
            if (!objectOwnerName.empty())
            {
                // class method name
                name = objectOwnerName + "." + staticPrefix + name;
            }
            else
            {
                name = MLIRHelper::getAnonymousName(loc_check(signatureDeclarationBaseAST), ".md", "");
            }
        }
        // TODO: for new () interfaces
        else if (signatureDeclarationBaseAST == SyntaxKind::MethodSignature 
                || signatureDeclarationBaseAST == SyntaxKind::ConstructSignature)
        {
            // class method name
            name = objectOwnerName + "." + name;
        }
        else if (signatureDeclarationBaseAST == SyntaxKind::GetAccessor)
        {
            // class method name
            name = objectOwnerName + "." + staticPrefix + "get_" + name;
        }
        else if (signatureDeclarationBaseAST == SyntaxKind::SetAccessor)
        {
            // class method name
            name = objectOwnerName + "." + staticPrefix + "set_" + name;
        }
        else if (signatureDeclarationBaseAST == SyntaxKind::Constructor)
        {
            // class method name
            auto isStatic = 
                hasModifier(signatureDeclarationBaseAST->parent, SyntaxKind::StaticKeyword)
                || hasModifier(signatureDeclarationBaseAST, SyntaxKind::StaticKeyword);
            if (isStatic)
            {
                name = objectOwnerName + "." + STATIC_NAME + "_" + name;
            }
            else
            {
                name = objectOwnerName + "." + name;
            }
        }

        // a function of the program named as a function of the default library (`function log(n) {}` beside the
        // library's `declare function log(x: number): number`, the C function; `function sleep(ms: number): string`
        // beside its generic `sleep<T>`) is a function of its own, `.u.log`: the program's code calls it by its name,
        // and the library's code the library's (resolveIdentifierInNamespace). Under the library's name it was
        // "redefinition of symbol named 'log'", or took the library function's type, or a call of it called the
        // library's. (A generic one's instances are `.u.sleep<s32>`, apart from the library's `sleep<s32>`.)
        auto plainName = keepsPlainFunctionName(signatureDeclarationBaseAST);
        if (signatureDeclarationBaseAST == SyntaxKind::FunctionDeclaration
            && signatureDeclarationBaseAST.as<FunctionDeclaration>()->body
            && !libraryFunctionNames.empty() && !isGeneratingDefaultLib())
        {
            auto baseName = MLIRHelper::getName(signatureDeclarationBaseAST->name);
            if (!baseName.empty() && libraryFunctionNames.contains(plainName ? baseName : concatFullNamespaceName(baseName)))
            {
                shadowedLibraryFunctionNames.insert(baseName);
                name = ".u." + name;
            }
        }

        // the main file's `main` its top-level code calls itself (`function main() {} ... main();`, #1215) is a function
        // of its own, `.u.main`, run by that call (resolveIdentifierInNamespace), so not the program's entry point,
        // which is the top-level code (generateGlobalEntryCode): `main` ran twice, as the entry point after the code
        if (mainCalledByFile && signatureDeclarationBaseAST == SyntaxKind::FunctionDeclaration
            && signatureDeclarationBaseAST.as<FunctionDeclaration>()->body && isAtFileLevel()
            && name == MAIN_ENTRY_NAME)
        {
            shadowedLibraryFunctionNames.insert(name);
            name = ".u." + name;
        }

        auto fullName = plainName ? name : concatFullNamespaceName(name);

        // a named function expression held by a variable of its name (`namespace N { export let f = function f() {} }`,
        // `example.isFoo = function isFoo() {}`): the variable is the symbol `N.f` already ("redefinition of symbol
        // named 'N.f'"). The function's symbol is one of its own; its name, by which it calls itself, stays.
        if (signatureDeclarationBaseAST == SyntaxKind::FunctionExpression && signatureDeclarationBaseAST->name)
        {
            if (auto *existing = theModule.lookupSymbol(fullName); existing && !isa<mlir_ts::FuncOp>(existing))
            {
                fullName = concatFullNamespaceName(".fn." + name);
            }
        }

        return std::make_tuple(fullName, name);
    }

    std::tuple<mlir_ts::FuncOp, FunctionPrototypeDOM::TypePtr, mlir::LogicalResult, bool> MLIRGenImpl::mlirGenFunctionPrototype(
        FunctionLikeDeclarationBase functionLikeDeclarationBaseAST, const GenContext &genContext)
    {
        auto location = loc(functionLikeDeclarationBaseAST);

        mlir_ts::FuncOp funcOp;

        auto [funcProto, funcType, argTypes] =
            mlirGenFunctionSignaturePrototype(
                functionLikeDeclarationBaseAST, 
                hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::DeclareKeyword), 
                genContext);
        if (!funcProto)
        {
            return std::make_tuple(funcOp, funcProto, mlir::failure(), false);
        }

        GenContext funcProtoGenContext(genContext);
        funcProtoGenContext.funcProto = funcProto;

        auto fullName = funcProto->getName();
        functionLengths[fullName] = functionLengthOf(functionLikeDeclarationBaseAST->parameters);
        // (tuplesAsReadonlyArrays)
        if (auto given = readonlyArrayParametersOf(functionLikeDeclarationBaseAST->parameters);
            llvm::any_of(given.types, [](auto type) { return !!type; }))
        {
            readonlyArrayParameters[fullName] = given;
        }

        // (`async function f(): Promise<readonly number[]>` returns one)
        auto returnedType = functionLikeDeclarationBaseAST->type;
        if (returnedType && returnedType == SyntaxKind::TypeReference && returnedType.as<TypeReferenceNode>()->typeArguments.size() == 1
            && hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword))
        {
            returnedType = returnedType.as<TypeReferenceNode>()->typeArguments.front();
        }

        if (hasReadonlyArray(returnedType))
        {
            readonlyArrayResults[fullName] = returnedType;
        }

        if (functionLikeDeclarationBaseAST == SyntaxKind::FunctionDeclaration
            || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression
            || functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction)
        {
            auto writtenName = functionLikeDeclarationBaseAST->name ? MLIRHelper::getName(functionLikeDeclarationBaseAST->name)
                               : declaredConstFunction.pos == (int64_t)functionLikeDeclarationBaseAST->pos.pos
                                   ? declaredConstFunction.name : std::string();
            // (a helper's name is the compiler's)
            if (!writtenName.empty() && !StringRef(writtenName).starts_with("."))
            {
                functionNames[fullName] = writtenName;
            }
        }
        // (warnGivenToIntegers)
        if (!isGeneratingDefaultLib())
        {
            SmallVector<std::pair<size_t, std::string>, 1> integers;
            for (auto [index, param] : llvm::enumerate(funcProto->getParams()))
            {
                auto paramType = param->getType() ? mth.stripLiteralType(mth.stripOptionalType(param->getType())) : mlir::Type();
                if (!paramType || (!paramType.isSignedInteger(32) && !paramType.isSignedInteger(64) && !isa<mlir::IndexType>(paramType)))
                {
                    continue;
                }

                for (auto parameter : functionLikeDeclarationBaseAST->parameters)
                {
                    if (parameter->name != SyntaxKind::Identifier || MLIRHelper::getName(parameter->name) != param->getName())
                    {
                        continue;
                    }

                    if (!parameter->type && parameter->initializer)
                    {
                        // (a `number` the body stores in it is an error: checkStoredInWholeNumber)
                        param->integerPlaces = {{std::string(), std::string(), std::string()}};
                    }

                    integers.push_back({index, param->getName().str()});
                }
            }

            if (!integers.empty())
            {
                integerParameters[fullName] = {funcProto->getParams().size(), integers};
            }
        }

        // (what a call of it gives is a promise, of an `any` as well: `a().then(f)`, mlirGenPropertyAccessExpressionLogic)
        if (hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword))
        {
            asyncFunctionNames.insert(fullName);
        }

        mlir_ts::FunctionType functionDiscovered;
        auto funcTypeIt = getFunctionTypeMap().find(fullName);
        if (funcTypeIt != getFunctionTypeMap().end())
        {
            functionDiscovered = (*funcTypeIt).second;

            // found when its untyped parameters had no type to take (`ap({ add: a => a * 2 })` of an `ap` declared further
            // down), they were `any`: found again now that they have. Kept, the function took a box it was not given (#1723)
            auto untyped = llvm::any_of(functionLikeDeclarationBaseAST->parameters,
                                        [](auto parameter) { return !parameter->type && !parameter->initializer; });
            if (untyped && functionDiscovered && functionDiscovered.getNumInputs() >= argTypes.size())
            {
                auto discoveredInputs = functionDiscovered.getInputs().take_back(argTypes.size());
                if (llvm::any_of(llvm::zip(discoveredInputs, argTypes), [](auto pair) {
                        auto [discovered, actual] = pair;
                        return isa_and_nonnull<mlir_ts::AnyType>(discovered) && actual && !isa<mlir_ts::AnyType>(actual);
                    }))
                {
                    functionDiscovered = mlir_ts::FunctionType();
                }
            }
        }

        // discover type & args
        // seems we need to discover it all the time due to captured vars
        auto rediscoverReturnType = functionsWithUnresolvedReturn.contains(fullName);
        auto detectReturnType = (!funcType || funcProtoGenContext.forceDiscover || !functionDiscovered || rediscoverReturnType)
            && !funcProto->getIsGeneric();        // An instance of a generic function (countDown<string>) whose return type is declared: its type is known
        // before its body is, and a call of itself in the body (`return countDown(value, n - 1) + 1`) takes it
        // from here (instantiateSpecializedFunction). A function at the top level was registered by the pass
        // over the module's declarations before its body was discovered; an instance is made only when called.
        auto isGenericInstance =
            functionLikeDeclarationBaseAST->typeParameters.size() > 0 && !genContext.typeParamsWithArgs.empty();
        if (detectReturnType && isGenericInstance && funcType && !functionDiscovered)
        {
            getFunctionTypeMap().insert({fullName, funcType});
        }

        // A generator that names itself (`function* walk(n) { ... yield* walk(n - 1); }`, a method's
        // `yield* this.left.walk()`): its body is next() of the object its wrapper returns, and the variables of
        // that body are fields of the object, so they must all have their types before the wrapper has its own -
        // while a function is known by its name only once its type is found ("can't resolve name: walk", "Class
        // member 'walk' can't be found"). With a declared type (`: Generator<number>`) the wrapper's type is known
        // before its body is: it is known by its name, or as its class's method, while the body is discovered.
        // (Without one the type of the call is what is being found.)
        // The entry stays when the body can't be generated yet - it names another generator that is declared after
        // it, and names this one - so that the other finds this one, and this one is done on the next try. A
        // function's entry is the one it is registered with; a method's is taken out by mlirGenClassMethodMember,
        // which registers the method as what it is (GENERATOR_SELF_METHOD_ORDER marks it).
        // An instance of a generic method has no such entry: nothing would take it out, and every later call of the method,
        // of other types too, was a call of that instance (#2120). It is found by the types given, as any instance.
        if (detectReturnType
            && (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::GeneratorWrapper) == InternalFlags::GeneratorWrapper
            && functionLikeDeclarationBaseAST->type && funcType && funcType.getNumResults() > 0
            && !mth.isNoneType(funcType.getResult(0)))
        {
            SyntaxKind wrapperKind = functionLikeDeclarationBaseAST;
            auto classType = genContext.thisType ? dyn_cast<mlir_ts::ClassType>(genContext.thisType) : mlir_ts::ClassType();
            if (wrapperKind == SyntaxKind::MethodDeclaration && classType)
            {
                auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                auto methodName = MLIRHelper::getName(functionLikeDeclarationBaseAST->name);
                // (`*[Symbol.iterator](): Generator<number> { if (this.l) yield* this.l; ... }`, #2226)
                if (methodName.empty() && functionLikeDeclarationBaseAST->name == SyntaxKind::ComputedPropertyName)
                {
                    if (auto computedName = dyn_cast_or_null<mlir::StringAttr>(TupleFieldName(functionLikeDeclarationBaseAST->name, genContext)))
                    {
                        methodName = computedName.getValue().str();
                    }
                }

                auto isStatic = hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::StaticKeyword);
                if (classInfo && !methodName.empty() && !isGenericInstance && classInfo->getMethodIndexExact(methodName, isStatic) < 0)
                {
                    classInfo->methods.push_back({methodName, funcType, fullName.str(), isStatic, false, false, -1,
                                                  GENERATOR_SELF_METHOD_ORDER, mlir_ts::AccessLevel::Public, std::string()});
                }
            }
            // (one declared in a function may capture: discoverWithItself takes its entry back then, #3028)
            else if (wrapperKind == SyntaxKind::FunctionDeclaration
                     && (!genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp)
                     && (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::InModuleBlock) != InternalFlags::InModuleBlock
                     && !getFunctionMap().count(funcProto->getNameWithoutNamespace()))
            {
                getFunctionMap().insert({funcProto->getNameWithoutNamespace(), FunctionEntry{fullName.str(), funcType, std::string()}});
            }
        }
        // A method that calls itself in a function of its body (`walk(f): void { this.kids.forEach(k => k.walk(f)); }`)
        // and whose type is declared: the arrow's type is the call's ("Class member 'walk' can't be found", #1576)
        else if (detectReturnType && functionLikeDeclarationBaseAST == SyntaxKind::MethodDeclaration
                 && (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::NamesItselfInFunction) == InternalFlags::NamesItselfInFunction
                 && functionLikeDeclarationBaseAST->type && funcType && !funcProto->getIsGeneric()
                 && (funcType.getNumResults() == 0 || !mth.isNoneType(funcType.getResult(0))))
        {
            auto classType = genContext.thisType ? dyn_cast<mlir_ts::ClassType>(genContext.thisType) : mlir_ts::ClassType();
            auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
            auto methodName = MLIRHelper::getName(functionLikeDeclarationBaseAST->name);
            auto isStatic = hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::StaticKeyword);
            if (classInfo && !methodName.empty() && !isGenericInstance && classInfo->getMethodIndexExact(methodName, isStatic) < 0)
            {
                classInfo->methods.push_back({methodName, funcType, fullName.str(), isStatic, false, false, -1,
                                              GENERATOR_SELF_METHOD_ORDER, mlir_ts::AccessLevel::Public, std::string()});
            }
        }
        // ...and so is a function of the module's top level whose type is declared, parameters and result: two that
        // read each other as values (`function fa(): F { return fb; }`, `function fb(): G { return fa; }`) each
        // failed the discovery of its body for want of the other, and neither was ever known by its name ("can't
        // resolve name: fb"). A call of one not known yet is put off, a value of it was not. Such a function captures
        // nothing (none of a function in a block of the module's code: InModuleBlock), so its declared type is the one
        // it has
        // (one with a body: a declaration - another module's, `declare function f(): T` - is registered as the external
        // function it is, by its own name, and an entry here named a function this module never makes: "'ts.Call' op
        // 'chain20' does not reference a valid function" of a shared library's import)
        // (...and a `const` arrow of the module read by a function in it, `const sum = (t: Tree): number => ... t.children.map(c
        // => sum(c))`, #1608)
        else if (detectReturnType
                 && (functionLikeDeclarationBaseAST == SyntaxKind::FunctionDeclaration
                     || ((functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                          || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression)
                         && (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::NamesItselfInFunction)
                                == InternalFlags::NamesItselfInFunction))
                 && functionLikeDeclarationBaseAST->body && !hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::DeclareKeyword)
                 && functionLikeDeclarationBaseAST->type && funcType && funcType.getNumResults() > 0
                 && !mth.isNoneType(funcType.getResult(0)) && !genContext.funcOp && !funcProto->getIsGeneric()
                 && (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::InModuleBlock) != InternalFlags::InModuleBlock
                 && (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::GeneratorWrapper) != InternalFlags::GeneratorWrapper
                 // (an async one too, `const run = async (n: number): Promise<void> => ... xs.map(run)`, #2317)
                 && !functionLikeDeclarationBaseAST->asteriskToken
                 && llvm::all_of(functionLikeDeclarationBaseAST->parameters, [](auto parameter) { return (bool)parameter->type || (bool)parameter->initializer; })
                 && (!getFunctionMap().count(funcProto->getNameWithoutNamespace())
                     || preRegisteredFunctions.contains(funcProto->getNameWithoutNamespace())))
        {
            // (again on each pass that discovers it, with the type worked out on that pass)
            getFunctionMap()[funcProto->getNameWithoutNamespace()] = FunctionEntry{fullName.str(), funcType, std::string()};
            // (until the function is made: registerFunctionOp puts its own entry in, with the name and the dll name its
            // decorators give it, and the type its body is generated with)
            preRegisteredFunctions.insert(funcProto->getNameWithoutNamespace());
        }

        // A getter with a declared type that reads itself (`get p(): number { return this.p; }`): it is known as its
        // class's accessor while its body is discovered, as a method is ("Class member 'p' can't be found", TSLANG
        // 175). addAccessor registers it as what it is. If its body fails, the entry is taken back: a getter no function
        // stands behind crashed a use of the property once a setter had joined it.
        ClassInfo::TypePtr preRegisteredAccessorClass;
        std::string preRegisteredAccessorName;
        auto preRegisteredAccessorStatic = false;
        if (detectReturnType && functionLikeDeclarationBaseAST == SyntaxKind::GetAccessor
            && functionLikeDeclarationBaseAST->type && funcType && funcType.getNumResults() > 0
            && !mth.isNoneType(funcType.getResult(0)))
        {
            auto classType = genContext.thisType ? dyn_cast<mlir_ts::ClassType>(genContext.thisType) : mlir_ts::ClassType();
            auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
            auto propertyName = MLIRHelper::getName(functionLikeDeclarationBaseAST->name);
            auto isStatic = hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::StaticKeyword);
            if (classInfo && !propertyName.empty() && classInfo->getAccessorIndexExact(propertyName, isStatic) < 0)
            {
                classInfo->accessors.push_back({propertyName, FunctionEntry{fullName.str(), funcType, std::string()}, {},
                                                isStatic, false, false, mlir_ts::AccessLevel::Public,
                                                mlir_ts::AccessLevel::Public});
                preRegisteredAccessorClass = classInfo;
                preRegisteredAccessorName = propertyName;
                preRegisteredAccessorStatic = isStatic;
            }
        }

        auto takeBackPreRegisteredAccessor = [&]() {
            if (!preRegisteredAccessorClass)
            {
                return;
            }

            auto &accessors = preRegisteredAccessorClass->accessors;
            auto index = preRegisteredAccessorClass->getAccessorIndexExact(preRegisteredAccessorName, preRegisteredAccessorStatic);
            if (index < 0)
            {
                return;
            }

            if (accessors[index].set.name.empty())
            {
                accessors.erase(accessors.begin() + index);
            }
            else
            {
                accessors[index].get = {};
            }
        };

        if (detectReturnType)
        {
            // register function to be able to call it if used in recursive call
            // auto funcTypeTemp = getFunctionType(argTypes, builder.getNoneType(), funcProto->isMultiArgs());
            // auto funcOpTemp = mlir_ts::FuncOp::create(location, fullName, funcTypeTemp, {});
            // registerFunctionOp(funcProto, funcOpTemp);

            // A function whose return type is declared and that captures nothing (discoveryTeachesNothing): a dry run
            // of its body would find no captures and keep the declared type, so it is taken as discovered without one
            // (cheap dry runs 1a). What follows is what a successful dry run leads to for a declared type.
            // With no declared return type, one with no `return <value>` is taken as void the same way (phase 2 A);
            // TSLANG_CHECK_DRY_RUN_SKIP=1 has its dry run after all, and compares (checkDryRunSkip).
            auto declaredReturnType = !!functionLikeDeclarationBaseAST->type;
            auto skipDryRun = !rediscoverReturnType && !funcProto->getDiscovered() && (funcType || !declaredReturnType)
                && discoveryTeachesNothing(functionLikeDeclarationBaseAST, funcProto, funcProtoGenContext);
            static const bool checkDryRunSkip = !!std::getenv("TSLANG_CHECK_DRY_RUN_SKIP");
            auto checkSkippedDryRun = skipDryRun && !declaredReturnType && checkDryRunSkip;
            auto skippedDryRun = false;
            if (skipDryRun && !checkSkippedDryRun)
            {
                funcProto->setDiscovered(true);
                if (!declaredReturnType)
                {
                    // void: no result
                    funcProto->setReturnType(mlir::Type());
                }
                else if (funcType.getNumResults() > 0)
                {
                    funcProto->setReturnType(funcType.getResult(0));
                }
                else
                {
                    funcProto->setReturnType(getReturnTypeQueryingParams(functionLikeDeclarationBaseAST->type, funcProto, funcProtoGenContext));
                }

                getFunctionsDiscardingReturnValue()[fullName] = funcProto->getDiscardsReturnValue();
                funcType = funcProto->getReturnType()
                    ? getFunctionType(argTypes, funcProto->getReturnType(), funcProto->isMultiArgs())
                    : getFunctionType(argTypes, {}, funcProto->isMultiArgs());
                skippedDryRun = true;
            }

            // An arrow whose return type is declared: what it captures, from a scan of its names (phase 3). What a dry
            // run that found them leads to follows, as for one.
            llvm::StringMap<VariableDeclarationDOM::TypePtr> scannedVariables;
            llvm::StringMap<mlir::LocationAttr> scannedUses;
            auto scanned = !skipDryRun && !rediscoverReturnType && !funcProto->getDiscovered() && funcType
                && funcType.getNumResults() > 0
                && scanArrowCaptures(functionLikeDeclarationBaseAST, funcProto, funcProtoGenContext, scannedVariables,
                                     scannedUses);
            auto applyScannedCaptures = [&]() {
                stats.capturesScanned++;
                funcProto->setDiscovered(true);
                if (!scannedVariables.empty())
                {
                    MLIRCodeLogic mcl(builder, compileOptions);
                    argTypes.insert(argTypes.begin(), mcl.CaptureType(scannedVariables));
                    getCaptureVarsMap().insert({fullName, scannedVariables});
                    getCaptureUsesMap().insert({fullName, scannedUses});
                    funcProto->setHasCapturedVars(true);
                }

                return true;
            };

            // A function declared in another one, with its type declared (`function f(n: number): number[] { ... return
            // [...f(n - 1), n]; }`): known by its name in the dry run of its body, as one of the top level is by the pass
            // over the module's declarations; a spread of a call of itself failed there, "can't resolve name: f" (#1853).
            // Kept when it captures nothing - its declared type is the type it has - for the body around it too; one that
            // captures is discovered again on each pass, and an entry would take it as discovered
            auto discoverWithItself = [&]() {
                auto itself = functionLikeDeclarationBaseAST == SyntaxKind::FunctionDeclaration
                    && functionLikeDeclarationBaseAST->type && !functionLikeDeclarationBaseAST->asteriskToken && genContext.funcOp
                    && !funcProto->getIsGeneric() && funcType && funcType.getNumResults() > 0
                    && !mth.isNoneType(funcType.getResult(0));
                auto shortName = funcProto->getNameWithoutNamespace();
                auto &functions = getFunctionMap();
                itself = itself && functions.insert({shortName, FunctionEntry{fullName.str(), funcType, std::string()}}).second;
                auto discovered = discoverFunctionReturnTypeAndCapturedVars(functionLikeDeclarationBaseAST, fullName, argTypes,
                                                                           funcProto, funcProtoGenContext);
                if (itself && (mlir::failed(discovered) || funcProto->getHasCapturedVars()))
                {
                    functions.erase(shortName);
                }
                else if (itself)
                {
                    // (until the function is made: registerFunctionOp puts its own entry in)
                    preRegisteredFunctions.insert(shortName);
                }

                return discovered;
            };

            if (skippedDryRun)
            {
                // taken as discovered above
            }
            else if ((scanned && !checkDryRunSkip && applyScannedCaptures()) || mlir::succeeded(discoverWithItself()))
            {

                if (scanned && checkDryRunSkip)
                {
                    // the dry run finds what the scan found: the same names, each first read where it was
                    stats.dryRunSkipsChecked++;
                    auto found = getCaptureVarsMap().lookup(fullName);
                    auto foundUses = getCaptureUsesMap().lookup(fullName);
                    auto same = found.size() == scannedVariables.size();
                    for (auto &variable : scannedVariables)
                    {
                        auto entry = found.find(variable.getKey());
                        same = same && entry != found.end() && entry->getValue() == variable.getValue()
                               && foundUses.lookup(variable.getKey()) == scannedUses.lookup(variable.getKey());
                    }

                    if (!same)
                    {
                        std::string scannedNames;
                        for (auto &variable : scannedVariables)
                        {
                            scannedNames += " " + variable.getKey().str();
                        }

                        std::string foundNames;
                        for (auto &variable : found)
                        {
                            foundNames += " " + variable.getKey().str();
                        }

                        emitError(loc(functionLikeDeclarationBaseAST)) << TSLANG_CODE(20516)
                            << "TSLANG_CHECK_DRY_RUN_SKIP: the captures of '" << fullName << "' scanned:" << scannedNames
                            << "; its dry run finds:" << foundNames << " (or other first reads)";
                    }
                }

                if (checkSkippedDryRun)
                {
                    // the dry run skipped finds what skipping it assumes: no result, nothing captured, no fields
                    stats.dryRunSkipsChecked++;
                    auto found = funcProto->getReturnType();
                    if ((found && !isa<mlir_ts::VoidType>(found)) || funcProto->getHasCapturedVars() || funcProto->getHasExtraFields())
                    {
                        emitError(loc(functionLikeDeclarationBaseAST)) << TSLANG_CODE(20517)
                            << "TSLANG_CHECK_DRY_RUN_SKIP: '" << fullName << "' was taken as void with no dry run, and its dry run finds "
                            << (found ? to_print(found) : std::string("no result"))
                            << (funcProto->getHasCapturedVars() ? ", captures" : "")
                            << (funcProto->getHasExtraFields() ? ", fields" : "");
                    }
                }

                if (!funcProtoGenContext.forceDiscover && !rediscoverReturnType && funcType && funcType.getNumResults() > 0)
                {
                    funcProto->setReturnType(funcType.getResult(0));
                }
                else if (auto typeParameter = functionLikeDeclarationBaseAST->type)
                {
                    // rewrite ret type with actual value in case of specialized generic
                    auto returnType = getReturnTypeQueryingParams(typeParameter, funcProto, funcProtoGenContext);
                    funcProto->setReturnType(returnType);
                }
                else if (funcProtoGenContext.callbackResultType
                    && funcProtoGenContext.callbackResultFor == functionLikeDeclarationBaseAST.operator->())
                {
                    funcProto->setReturnType(funcProtoGenContext.callbackResultType);
                }
                else if (funcProtoGenContext.overriddenReturnType
                    && funcProtoGenContext.overriddenReturnFor == functionLikeDeclarationBaseAST.operator->()
                    && mth.isNumericType(funcProto->getReturnType()))
                {
                    funcProto->setReturnType(funcProtoGenContext.overriddenReturnType);
                }
                else if (funcProtoGenContext.receiverFuncType)
                {
                    // rewrite ret type with actual value
                    auto &argTypeDestFuncType = funcProtoGenContext.receiverFuncType;
                    auto retTypeFromReceiver = mth.isAnyFunctionType(argTypeDestFuncType) 
                        ? mth.getReturnTypeFromFuncRef(argTypeDestFuncType)
                        : mlir::Type();
                    auto ownReturnType = funcProto->getReturnType();
                    if (ownReturnType
                        && !isa<mlir_ts::VoidType>(ownReturnType)
                        && mth.isAnyFunctionType(argTypeDestFuncType)
                        // a declared `void` only: a receiver with no result, or a null one, is one whose
                        // result is not known yet (`(i: T) => R` while R is inferred from this arrow,
                        // a builtin array method's callback)
                        && isa_and_nonnull<mlir_ts::VoidType>(retTypeFromReceiver)
                        && (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                            || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression
                            // (an object literal's: `{ n: 1, h() { return ++this.n; } }` for `{ n: number; h(): void }`)
                            || functionLikeDeclarationBaseAST == SyntaxKind::MethodDeclaration))
                    {
                        // `(x: string) => void` given `n => n`: TS lets a callback whose result is
                        // ignored return one. Generated as returning nothing, its returns drop the value.
                        funcProto->setReturnType(mlir::Type());
                        funcProto->setDiscardsReturnValue(true);
                    }
                    // `g = () => k` of a `let g = () => 1`: what gives a number says so, and is cut, or not, where it is stored
                    // (checkStoredInWholeNumber), not silently here (#2946). A C function pointer has no adapter: it is made
                    // the one asked for, as is an argument, whose parameter says it gives an integer (`map` of an Int32Array)
                    else if (isa_and_nonnull<mlir_ts::NumberType>(ownReturnType)
                        && isa_and_nonnull<mlir::IntegerType, mlir::IndexType>(retTypeFromReceiver)
                        && (isa<mlir::IndexType>(retTypeFromReceiver) || retTypeFromReceiver.getIntOrFloatBitWidth() > 1)
                        && funcProtoGenContext.argumentFunction != functionLikeDeclarationBaseAST.operator->()
                        && (isa<mlir_ts::HybridFunctionType>(argTypeDestFuncType)
                            || (isa<mlir_ts::FunctionType>(argTypeDestFuncType) && madePlainPlaces && !closuresInPlaces)))
                    {
                        // (a plain function gives what it gives: the place is to hold a function of a number)
                        if (isa<mlir_ts::FunctionType>(argTypeDestFuncType))
                        {
                            noteClosureInPlace();
                        }
                    }
                    else if (retTypeFromReceiver 
                        && !mth.isNoneType(retTypeFromReceiver) 
                        && !mth.isGenericType(retTypeFromReceiver))
                    {
                        funcProto->setReturnType(retTypeFromReceiver);
                        LLVM_DEBUG(llvm::dbgs()
                                       << "\n!! set return type from receiver: " << retTypeFromReceiver << "\n";);
                    }
                }

                getFunctionsDiscardingReturnValue()[fullName] = funcProto->getDiscardsReturnValue();

                // create funcType
                if (funcProto->getReturnType())
                {
                    funcType = getFunctionType(argTypes, funcProto->getReturnType(), funcProto->isMultiArgs());
                }
                else
                {
                    // no return type
                    funcType = getFunctionType(argTypes, {}, funcProto->isMultiArgs());
                }
            }
            else
            {
                // false result
                takeBackPreRegisteredAccessor();
                return std::make_tuple(funcOp, funcProto, mlir::failure(), false);
            }
        }
        else if (functionDiscovered)
        {
            funcType = functionDiscovered;
        }

        if (!detectReturnType && getFunctionsDiscardingReturnValue().lookup(fullName))
        {
            funcProto->setDiscardsReturnValue(true);
        }

        // we need it, when we run rediscovery second time
        if (!funcProto->getHasExtraFields())
        {
            funcProto->setHasExtraFields(existLocalVarsInThisContextMap(funcProto->getName()));
        }

        // a concrete instantiation of a generic function (e.g. identity<number>) reprocesses
        // the SAME AST node as the bare template (`export function identity<T>(...)`), so
        // processFunctionAttributes's own getExportModifier check below would otherwise mark
        // this LOCAL, per-instantiation specialization as exported too - wrong for the same
        // two reasons the class-generic fix (class-generic-declaration-export-fix) suppresses
        // isExport on a specialized ClassInfo: (1) a specialization materialized by whichever
        // module instantiates it is local to that module, not a re-export of it (the bare
        // template's own export is handled separately via registerGenericFunctionLike /
        // addGenericFunctionDeclarationToExport); (2) a multi-type-param instantiation's
        // mangled name contains a raw comma (e.g. M.pair<!ts.number,!ts.string>), a
        // metacharacter in the linker's `/EXPORT:name[,option]` directive syntax - lld rejects
        // it outright ("invalid /export:"). NOTE: can't key this off
        // genContext.instantiateSpecializedFunction - mlirGenFunctionLikeDeclaration
        // deliberately clears that flag on funcDeclGenContext before calling
        // mlirGenFunctionPrototype (to stop nested generics being instantiated by mistake),
        // so by the time we get here it always reads false. typeParamsWithArgs is the
        // signal that actually survives - same one the class fix uses. Must be passed INTO
        // processFunctionAttributes (not applied to its return value afterward) because it
        // pushes the "export" attribute into `attrs` itself before returning.
        auto suppressExportForGenericInstantiation =
            functionLikeDeclarationBaseAST->typeParameters.size() > 0 && !genContext.typeParamsWithArgs.empty();

        if (mlir::failed(checkLinkNameDecorators(location, functionLikeDeclarationBaseAST, genContext)))
        {
            return std::make_tuple(funcOp, funcProto, mlir::failure(), false);
        }

        SmallVector<mlir::NamedAttribute> attrs;
        auto dllExport = processFunctionAttributes(location, fullName, functionLikeDeclarationBaseAST, attrs, funcProtoGenContext,
            suppressExportForGenericInstantiation);

        // A C variadic function (`@varargs`) says so in its type, so a call through a value of
        // it - `let p = printf`, a `typeof printf` parameter - is a variadic call too. The type
        // comes here from several places (discovered, cached, declared), so it is set here.
        if (funcType && !funcType.isCVarArg() && llvm::any_of(attrs, [](mlir::NamedAttribute &attr) {
                return attr.getName() == "func.varargs";
            }))
        {
            funcType = mlir_ts::FunctionType::get(builder.getContext(), funcType.getInputs(), funcType.getResults(),
                                                  funcType.isVarArg(), /*isCVarArg=*/true);
        }

        if (mlir::failed(processOwnParamMarkers(location, functionLikeDeclarationBaseAST, funcProto->getParams(), funcType,
                                                attrs, funcProtoGenContext)))
        {
            return std::make_tuple(funcOp, funcProto, mlir::failure(), false);
        }

        // known by its name from its first prototype on, before its type is: a method of a subclass whose result is a call
        // of it is typed in a discovery pass, maybe before this one's FuncOp is made (#1969)
        if ((functionLikeDeclarationBaseAST->type && functionLikeDeclarationBaseAST->type == SyntaxKind::ThisType)
            || returnsOnlyThis(functionLikeDeclarationBaseAST))
        {
            returnsThisFuncNames.insert(fullName);
        }

        if (!functionLikeDeclarationBaseAST->parameters.empty()
            && functionLikeDeclarationBaseAST->parameters[0]->name == SyntaxKind::Identifier
            && MLIRHelper::getName(functionLikeDeclarationBaseAST->parameters[0]->name.as<Identifier>()) == "this")
        {
            declaresThisFuncNames.insert(fullName);
        }

        if (funcType)
        {
            auto it = getCaptureVarsMap().find(funcProto->getName());
            auto hasCapturedVars = funcProto->getHasCapturedVars() || (it != getCaptureVarsMap().end());
            if (hasCapturedVars)
            {
                // important set when it is discovered and in process second type
                funcProto->setHasCapturedVars(true);
                funcOp = mlir_ts::FuncOp::create(location, fullName, funcType, attrs);
            }
            else
            {
                funcOp = mlir_ts::FuncOp::create(location, fullName, funcType, attrs);
            }

            funcProto->setFuncType(funcType);

            if (dllExport)
            {
                if (functionLikeDeclarationBaseAST == SyntaxKind::FunctionDeclaration
                    || functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction)
                {
                    auto dllNameAttr = funcOp->getAttrOfType<mlir::StringAttr>(DLL_NAME);
                    // (one that keeps its plain name in a module: the importer is told it, #1577)
                    auto plainName = currentNamespace->isModule && !StringRef(fullName).starts_with(currentNamespace->fullName);
                    addFunctionDeclarationToExport(
                        funcProto, currentNamespace,
                        dllNameAttr ? dllNameAttr.getValue() : plainName ? StringRef(fullName) : StringRef(), funcOp);
                }
            }
        }

        // An arrow or a function expression met by the module's discovery pass (a dummy run of the top-level
        // statements outside any function) is not registered: a local of the module's code it reads
        // (`{ let x = 1; let a = () => x; }`) is not one there, so what it captures is not known yet. Registered,
        // it was not discovered again where it is generated, captured nothing, and read `x` across its isolated
        // region ("'ts.Load' op using value defined outside the region", TSLANG 105).
        // So is a function declared in a block of the module's code (`{ let x = 1; function foo() { x } }`,
        // `for (let x; ;) { function foo() { x } }`): it reads the block's locals as well.
        // (marked by mlirGen(Block): the parser leaves no parent link to tell)
        // (and a member of a class declared there: its class marks it)
        auto isNestedInModuleBlock = (functionLikeDeclarationBaseAST == SyntaxKind::FunctionDeclaration
                                      || functionLikeDeclarationBaseAST == SyntaxKind::MethodDeclaration
                                      || functionLikeDeclarationBaseAST == SyntaxKind::Constructor
                                      || functionLikeDeclarationBaseAST == SyntaxKind::GetAccessor
                                      || functionLikeDeclarationBaseAST == SyntaxKind::SetAccessor)
            && (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::InModuleBlock) == InternalFlags::InModuleBlock;
        // And a method or an accessor of an object literal (`{ let x = 1; const o = { foo() { return x; } }; }`).
        auto memberParentKind = functionLikeDeclarationBaseAST->parent ? (SyntaxKind)functionLikeDeclarationBaseAST->parent
                                                                       : SyntaxKind::Unknown;
        auto isObjectLiteralMember = (functionLikeDeclarationBaseAST == SyntaxKind::MethodDeclaration
                                      || functionLikeDeclarationBaseAST == SyntaxKind::GetAccessor
                                      || functionLikeDeclarationBaseAST == SyntaxKind::SetAccessor)
            && (memberParentKind == SyntaxKind::ObjectLiteralExpression
                // (a generator's `next`, whose object the wrapper was given: no parent links there. Registered without its
                // captures, the wrapper's result had no field for them, and nothing gave their box back under rc)
                || (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::GeneratorNext) == InternalFlags::GeneratorNext);
        // ...and an arrow or a function expression met where an expression is only evaluated for its type (a
        // parameter's default value, `bar(f = () => this)`): what it captures there is not what it captures where it
        // is generated
        // (and one in such an arrow, met while it is discovered: `f = () => () => this`)
        auto isEvaluatedExpression = genContext.evaluatingParameterDefault && genContext.funcOp
            && (genContext.funcOp == tempFuncOp || genContext.dummyRun)
            && (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression);
        auto isModuleDiscoveryExpression = (genContext.dummyRun && !genContext.funcOp
            && (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression
                || isNestedInModuleBlock
                || isObjectLiteralMember))
            // (and a function in one of those: `each(a, x => each(b, y => use(x, y, i)))` in a block of the module's code, #2746)
            || (genContext.inModuleDiscoveryExpression
                && (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                    || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression
                    || functionLikeDeclarationBaseAST == SyntaxKind::FunctionDeclaration
                    || isObjectLiteralMember))
            || isEvaluatedExpression;
        // (it is made where it is generated, as one of the block itself is: its entry of this pass has no captures)
        if (genContext.inModuleDiscoveryExpression && functionLikeDeclarationBaseAST == SyntaxKind::FunctionDeclaration)
        {
            functionLikeDeclarationBaseAST->internalFlags |= InternalFlags::InModuleBlock;
        }

        if (!funcProto->getIsGeneric() && !isModuleDiscoveryExpression)
        {
            auto funcTypeIt = getFunctionTypeMap().find(fullName);
            if (funcTypeIt != getFunctionTypeMap().end())
            {
                getFunctionTypeMap().erase(funcTypeIt);
            }

            getFunctionTypeMap().insert({fullName, funcType});

            LLVM_DEBUG(llvm::dbgs() << "\n!! register func name: " << fullName << ", type: " << funcType << "\n";);
        }

        return std::make_tuple(funcOp, funcProto, mlir::success(), funcProto->getIsGeneric());
    }

    bool MLIRGenImpl::discoveryTeachesNothing(FunctionLikeDeclarationBase functionLikeDeclarationBaseAST,
                                              const FunctionPrototypeDOM::TypePtr &funcProto, const GenContext &genContext)
    {
        // With no declared return type a body with no `return <value>` is void (cheap dry runs phase 2 A): a getter is
        // left out (it returns). One with no body is void too: the methods of a class a cached module declares
        // (mlirGenIncludeDeclarations) are printed so when they return nothing, and their dry runs were most of an
        // edit's (phase 2 B)
        auto declared = !!functionLikeDeclarationBaseAST->type;
        if ((!declared && functionLikeDeclarationBaseAST == SyntaxKind::GetAccessor)
            || funcProto->getIsGeneric() || genContext.evaluatingParameterDefault
            || genContext.forceDiscover || !genContext.typeParamsWithArgs.empty())
        {
            return false;
        }

        // a generator or an async function: its body becomes another function's (next(), the async body)
        auto flags = functionLikeDeclarationBaseAST->internalFlags;
        if (functionLikeDeclarationBaseAST->asteriskToken || hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword)
            || (flags & InternalFlags::GeneratorWrapper) == InternalFlags::GeneratorWrapper
            || (flags & InternalFlags::GeneratorNext) == InternalFlags::GeneratorNext
            || (flags & InternalFlags::VarsInObjectContext) == InternalFlags::VarsInObjectContext
            // in a block of the module's code: it reads the block's locals (isNestedInModuleBlock)
            || (flags & InternalFlags::InModuleBlock) == InternalFlags::InModuleBlock)
        {
            return false;
        }

        // in a function, or a member of a class declared in one: it may read that function's locals (the test
        // GenericClassInfo::declaredInFunction is made with)
        if ((genContext.funcOp && genContext.funcOp != genContext.rootStatementsFuncOp) || !lexicalFuncOps.empty())
        {
            return false;
        }

        SyntaxKind kind = functionLikeDeclarationBaseAST;
        switch (kind)
        {
        case SyntaxKind::FunctionDeclaration:
            if (genContext.thisType)
            {
                return false;
            }

            break;
        case SyntaxKind::MethodDeclaration:
        case SyntaxKind::Constructor:
        case SyntaxKind::GetAccessor:
        case SyntaxKind::SetAccessor:
            // a class's member (a @value class's too): an object literal's reads the literal's context
            if (!genContext.thisType || !isa<mlir_ts::ClassType, mlir_ts::ValueType>(genContext.thisType))
            {
                return false;
            }

            break;
        default:
            // an arrow or a function expression captures what it reads
            return false;
        }

        // What the dry run meets in the body is discovered there first, and what is found depends on that: a function,
        // a class or an object literal's method in it (its type is taken in the outer function's context: an arrow's
        // `s32` result widened, a method's declared `void` kept as no result), and `arguments` (what the function is
        // given is counted). A body with any of them keeps its dry run.
        // (found once per declaration: each pass asks again)
        // With no declared type, a `return <value>` is what the dry run would learn the type from: such a body keeps it
        // too. (Its own nested functions' returns are not its own, but a body with one keeps its dry run anyway.)
        auto &cached = holdsNestedCache[static_cast<const void *>(functionLikeDeclarationBaseAST.operator->())];
        if (cached.first)
        {
            return !cached.second;
        }

        auto nested = false;
        VisitorAST visitor([&](Node node) {
            SyntaxKind nodeKind = node;
            switch (nodeKind)
            {
            case SyntaxKind::ReturnStatement:
                if (!declared && node.as<ReturnStatement>()->expression)
                {
                    nested = true;
                }
                break;
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::Constructor:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::ClassExpression:
                nested = true;
                break;
            case SyntaxKind::Identifier:
                if (MLIRHelper::getName(node.as<Identifier>()) == "arguments")
                {
                    nested = true;
                }
                break;
            default:
                break;
            }
        });
        visitor.visit(functionLikeDeclarationBaseAST);
        cached = {functionLikeDeclarationBaseAST, nested};
        return !nested;
    }

    // An arrow's dry run, its return type declared, is for what it captures: the locals of the functions around it that
    // it reads (resolveIdentifierAsVariable, outerVariables), golden_line's mesh builders' `(a, b): number[] => [b0 + ux
    // * a, ...]` (cheap dry runs phase 3). Those are found here from its names instead: each one it reads, not its own
    // (a parameter, a local, a binding, a catch variable), that the symbol table has as a variable, as the dry run finds
    // them, the first read's location with it. Not an arrow holding what a dry run resolves otherwise or that brings
    // more: a function, a class or an object literal's method in it (discovered with it, captures of its own), `this`,
    // `super`, `arguments`, `new.target`, `typeof x` in a type (evaluated), JSX, `await`, `yield`, a local type. Nor one
    // in a generic's instance, an object literal's context, a parameter's default, or the code of a module's block.
    // TSLANG_CHECK_DRY_RUN_SKIP=1 has the dry run too, and errors if it finds other names or other first reads.
    bool MLIRGenImpl::scanArrowCaptures(FunctionLikeDeclarationBase functionLikeDeclarationBaseAST,
                                        const FunctionPrototypeDOM::TypePtr &funcProto, const GenContext &genContext,
                                        llvm::StringMap<VariableDeclarationDOM::TypePtr> &outerVariables,
                                        llvm::StringMap<mlir::LocationAttr> &outerVariableUses)
    {
        if (functionLikeDeclarationBaseAST != SyntaxKind::ArrowFunction || !functionLikeDeclarationBaseAST->type
            || funcProto->getIsGeneric() || genContext.evaluatingParameterDefault || genContext.forceDiscover
            || genContext.discoverParamsOnly || !genContext.typeParamsWithArgs.empty() || !genContext.funcOp
            || genContext.funcOp == genContext.rootStatementsFuncOp || !lexicalFuncOps.empty()
            || (genContext.thisType && isa<mlir_ts::ObjectType>(genContext.thisType))
            || hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword))
        {
            return false;
        }

        auto flags = functionLikeDeclarationBaseAST->internalFlags;
        if ((flags & InternalFlags::GeneratorWrapper) == InternalFlags::GeneratorWrapper
            || (flags & InternalFlags::GeneratorNext) == InternalFlags::GeneratorNext
            || (flags & InternalFlags::VarsInObjectContext) == InternalFlags::VarsInObjectContext
            || (flags & InternalFlags::InModuleBlock) == InternalFlags::InModuleBlock)
        {
            return false;
        }

        auto refused = false;
        llvm::StringSet<> own;
        SmallVector<Node, 16> reads;

        ts::FuncT<> walk;
        ts::ArrayFuncT<> walkArray;
        std::function<void(Node)> declare;

        // a name a declaration makes (a binding pattern's: each element's, its defaults and computed keys read)
        declare = [&](Node name) {
            if (!name)
            {
                return;
            }

            if (name == SyntaxKind::Identifier)
            {
                own.insert(MLIRHelper::getName(name.as<Identifier>()));
                return;
            }

            auto element = [&](Node node) {
                if (node != SyntaxKind::BindingElement)
                {
                    return;
                }

                auto bindingElement = node.as<BindingElement>();
                if (bindingElement->propertyName && bindingElement->propertyName == SyntaxKind::ComputedPropertyName)
                {
                    walk(bindingElement->propertyName);
                }

                declare(bindingElement->name);
                walk(bindingElement->initializer);
            };

            if (name == SyntaxKind::ObjectBindingPattern)
            {
                for (auto bindingElement : name.as<ObjectBindingPattern>()->elements)
                {
                    element(bindingElement);
                }

                return;
            }

            if (name == SyntaxKind::ArrayBindingPattern)
            {
                for (auto arrayElement : name.as<ArrayBindingPattern>()->elements)
                {
                    element(arrayElement);
                }

                return;
            }

            refused = true;
        };

        walk = [&](Node node) -> Node {
            if (refused || !node)
            {
                return undefined;
            }

            auto kind = (SyntaxKind)node;
            if (kind >= SyntaxKind::FirstTypeNode && kind <= SyntaxKind::LastTypeNode)
            {
                // a type: not read, unless it asks a value's type
                ts::VisitorAST typeQueries([&](Node child) { refused = refused || child == SyntaxKind::TypeQuery; });
                typeQueries.visit(node);
                refused = refused || kind == SyntaxKind::TypeQuery;
                return undefined;
            }

            switch (kind)
            {
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::Constructor:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::ClassExpression:
            case SyntaxKind::InterfaceDeclaration:
            case SyntaxKind::TypeAliasDeclaration:
            case SyntaxKind::EnumDeclaration:
            case SyntaxKind::ModuleDeclaration:
            case SyntaxKind::ThisKeyword:
            case SyntaxKind::SuperKeyword:
            case SyntaxKind::MetaProperty:
            case SyntaxKind::AwaitExpression:
            case SyntaxKind::YieldExpression:
            case SyntaxKind::JsxElement:
            case SyntaxKind::JsxSelfClosingElement:
            case SyntaxKind::JsxFragment:
            case SyntaxKind::ImportKeyword:
            case SyntaxKind::Decorator:
                refused = true;
                return undefined;
            case SyntaxKind::Identifier:
                if (MLIRHelper::getName(node.as<Identifier>()) == "arguments")
                {
                    refused = true;
                    return undefined;
                }

                reads.push_back(node);
                return undefined;
            case SyntaxKind::PropertyAccessExpression:
                // `a.b`: a read of `a` only
                walk(node.as<PropertyAccessExpression>()->expression);
                return undefined;
            case SyntaxKind::PropertyAssignment: {
                auto propertyAssignment = node.as<PropertyAssignment>();
                if (propertyAssignment->name == SyntaxKind::ComputedPropertyName)
                {
                    walk(propertyAssignment->name);
                }

                walk(propertyAssignment->initializer);
                return undefined;
            }
            case SyntaxKind::ShorthandPropertyAssignment: {
                auto shorthand = node.as<ShorthandPropertyAssignment>();
                walk(shorthand->name);
                walk(shorthand->objectAssignmentInitializer);
                return undefined;
            }
            case SyntaxKind::Parameter: {
                auto parameter = node.as<ParameterDeclaration>();
                declare(parameter->name);
                walk(parameter->initializer);
                return undefined;
            }
            case SyntaxKind::VariableDeclaration: {
                auto variableDeclaration = node.as<VariableDeclaration>();
                declare(variableDeclaration->name);
                walk(variableDeclaration->initializer);
                return undefined;
            }
            case SyntaxKind::LabeledStatement:
                walk(node.as<LabeledStatement>()->statement);
                return undefined;
            case SyntaxKind::BreakStatement:
            case SyntaxKind::ContinueStatement:
                return undefined;
            default:
                ts::forEachChild(node, walk, walkArray);
                return undefined;
            }
        };

        walkArray = [&](NodeArray<Node> array) -> Node {
            for (auto child : array)
            {
                walk(child);
            }

            return undefined;
        };

        // its parameters and body, not the arrow itself (which the walk refuses as a function); a parameter's name
        // read anywhere in it is its own
        auto arrowFunction = functionLikeDeclarationBaseAST.as<ArrowFunction>();
        for (auto parameter : arrowFunction->parameters)
        {
            walk(parameter);
        }

        llvm::StringSet<> parameters;
        std::swap(parameters, own);
        walk(arrowFunction->body);
        if (refused)
        {
            return false;
        }

        for (auto read : reads)
        {
            auto name = MLIRHelper::getName(read.as<Identifier>());
            auto value = symbolTable.lookup(name);
            if (!value.first || !value.second)
            {
                // a local function: the arrow captures what that one does, `function t() { return q; } const e = (): number => t();`
                if (!own.contains(name) && !parameters.contains(name) && localFunctionNames.contains(name))
                {
                    return false;
                }

                continue;
            }

            // a parameter is its own wherever it is read
            if (parameters.contains(name))
            {
                continue;
            }

            // a local of its own that is also one around it: which one a read before the declaration meets is the
            // dry run's to say
            if (own.contains(name) || isa<mlir_ts::RefType>(value.second->getType()))
            {
                return false;
            }

            auto valueRegion = value.first.getParentRegion();
            if (!valueRegion || !valueRegion->getParentOp() || value.second->getIgnoreCapturing()
                || isGenericFunctionReference(value.first))
            {
                continue;
            }

            outerVariables.insert({value.second->getName(), value.second});
            outerVariableUses.insert({value.second->getName(), mlir::LocationAttr(loc(read))});
        }

        return true;
    }

    // (see GenContext::inModuleDiscoveryExpression)
    static bool isInModuleDiscoveryExpression(FunctionLikeDeclarationBase functionAST, const GenContext &genContext)
    {
        return genContext.inModuleDiscoveryExpression
            || (genContext.dummyRun && !genContext.funcOp
                && (functionAST == SyntaxKind::ArrowFunction || functionAST == SyntaxKind::FunctionExpression
                    || (functionAST->parent && functionAST->parent == SyntaxKind::ObjectLiteralExpression)
                    || (functionAST->internalFlags & InternalFlags::InModuleBlock) == InternalFlags::InModuleBlock));
    }

    mlir::LogicalResult MLIRGenImpl::discoverFunctionReturnTypeAndCapturedVars(
        FunctionLikeDeclarationBase functionLikeDeclarationBaseAST, StringRef name, SmallVector<mlir::Type> &argTypes,
        const FunctionPrototypeDOM::TypePtr &funcProto, const GenContext &genContext)
    {
        if (funcProto->getDiscovered())
        {
            return mlir::failure();
        }

        // an arrow given to a generic is discovered for what its call infers from it, and again when it is made: of the same
        // parameters it is the same (FoundArrow, #2943)
        auto *arrowsOfThisCall = functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction && !genContext.discoverParamsOnly
                && functionLikeDeclarationBaseAST->typeParameters.size() == 0 && !functionLikeDeclarationBaseAST->type
            ? arrowsOfCall : nullptr;
        SmallVector<mlir::Type> givenArgTypes(argTypes);
        if (arrowsOfThisCall)
        {
            for (auto &found : *arrowsOfThisCall)
            {
                if (found.arrow == functionLikeDeclarationBaseAST.operator->() && found.name == name && found.argTypes == givenArgTypes
                    && found.thisType == genContext.thisType)
                {
                    funcProto->setDiscovered(true);
                    if (found.returnType)
                    {
                        funcProto->setReturnType(found.returnType);
                    }

                    if (!found.outerVariables.empty())
                    {
                        if (!isa_and_nonnull<mlir_ts::ObjectType>(genContext.thisType))
                        {
                            MLIRCodeLogic mcl(builder, compileOptions);
                            argTypes.insert(argTypes.begin(), mcl.CaptureType(found.outerVariables));
                        }

                        getCaptureVarsMap().insert_or_assign(name, found.outerVariables);
                        getCaptureUsesMap().insert_or_assign(name, found.outerVariableUses);
                        funcProto->setHasCapturedVars(true);
                    }

                    return mlir::success();
                }
            }
        }

        stats.returnTypeDryRuns++;
        StatsModeScope dryRunTime(stats, 1);
        // TSLANG_MLIRGEN_STATS=2: each dry run by name
        static const bool namesDryRuns = [] {
            auto asked = std::getenv("TSLANG_MLIRGEN_STATS");
            return asked && *asked == '2';
        }();
        if (namesDryRuns)
        {
            llvm::errs() << "mlirgen-stats: dry run " << name << "\n";
        }

        LLVM_DEBUG(llvm::dbgs() << "\n\tdiscovering 'return type' & 'captured variables' for : " << name << "\n";);

        mlir::OpBuilder::InsertionGuard guard(builder);

        auto partialDeclFuncType = getFunctionType(argTypes, {}, false);
        auto dummyFuncOp = mlir_ts::FuncOp::create(loc(functionLikeDeclarationBaseAST), name, partialDeclFuncType);

        {
            // simulate scope
            SymbolTableScopeT varScope(symbolTable);

            llvm::ScopedHashTableScope<StringRef, VariableDeclarationDOM::TypePtr> 
                fullNameGlobalsMapScope(fullNameGlobalsMap);

            // owned here; GenContext borrows pointers to them (see GenContext::clean)
            SmallVector<mlir::Block *> cleanUpsList;
            SmallVector<mlir::Operation *> cleanUpOpsList;
            PassResult passResultData;
            passResultData.iteratorResult =
                (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::GeneratorNext) == InternalFlags::GeneratorNext;
            int discoverState = 1;

            GenContext genContextWithPassResult{};
            genContextWithPassResult.funcOp = dummyFuncOp;
            // (a local of the module's code is one a callback given to a generic captures, as it is where the callback is
            // generated: `{ let s = 5; each(few, x => { print(s + x); }); }`, #2711)
            genContextWithPassResult.rootStatementsFuncOp = genContext.rootStatementsFuncOp;
            if (functionLikeDeclarationBaseAST->type && !functionLikeDeclarationBaseAST->asteriskToken)
            {
                genContextWithPassResult.dryRunReturnType = functionLikeDeclarationBaseAST->type;
                genContextWithPassResult.dryRunReturnTypeOf = dummyFuncOp.getOperation();
            }
            // `const p: (a: number) => { r: (b: number) => number } = a => ({ r: b => a + b })`: the literal is made by the type
            // `p` says it returns. Found without it, its functions were methods reading what they captured of the literal, and
            // where it was made, closures (#2949)
            else if (!functionLikeDeclarationBaseAST->type && !functionLikeDeclarationBaseAST->asteriskToken
                     && (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                         || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression))
            {
                auto given = genContext.receiverFuncType ? mth.stripOptionalType(genContext.receiverFuncType) : mlir::Type();
                auto givenResult = given && mth.isAnyFunctionType(given) ? mth.getReturnTypeFromFuncRef(given) : mlir::Type();
                if (givenResult && !mth.isNoneType(givenResult) && !isa<mlir_ts::VoidType>(givenResult) && !mth.isGenericType(givenResult)
                    && !holdsCapturesOfLiteral(givenResult))
                {
                    genContextWithPassResult.dryRunReceiverResult = givenResult;
                    genContextWithPassResult.dryRunReturnTypeOf = dummyFuncOp.getOperation();
                }
            }

            genContextWithPassResult.thisType = genContext.thisType;
            genContextWithPassResult.thisClassType = genContext.thisClassType;
            genContextWithPassResult.staticThis = genContext.staticThis;
            genContextWithPassResult.immediatelyCalledIn =
                functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction ? genContext.immediatelyCalledIn : std::string();
            genContextWithPassResult.allowPartialResolve = true;
            genContextWithPassResult.dummyRun = true;
            genContextWithPassResult.cleanUps = &cleanUpsList;
            genContextWithPassResult.cleanUpOps = &cleanUpOpsList;
            genContextWithPassResult.passResult = &passResultData;
            genContextWithPassResult.state = &discoverState;
            genContextWithPassResult.allocateVarsInContextThis =
                (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::VarsInObjectContext) ==
                InternalFlags::VarsInObjectContext;
            genContextWithPassResult.discoverParamsOnly = genContext.discoverParamsOnly;
            genContextWithPassResult.inModuleDiscoveryExpression = isInModuleDiscoveryExpression(functionLikeDeclarationBaseAST, genContext);
            // a closure in a closure of a parameter's default value evaluated for its type (`f = () => () => this`):
            // what it captures there is not what it captures where it is made either (isEvaluatedExpression)
            genContextWithPassResult.evaluatingParameterDefault = genContext.evaluatingParameterDefault;
            genContextWithPassResult.typeAliasMap = genContext.typeAliasMap;
            genContextWithPassResult.typeParamsWithArgs = genContext.typeParamsWithArgs;
            genContextWithPassResult.postponedMessages = genContext.postponedMessages;
            // a constructor of a class declared in a function: its field initializers
            // (generateConstructorStatements) are discovered with its body, so what they read of the
            // function is found as the body's reads are. This pass drains its copy; the real one
            // still has them. (A class at the top level has nothing of a function to read.)
            if (genContext.funcOp)
            {
                genContextWithPassResult.generatedStatements = genContext.generatedStatements;
            }

            registerNamespace(funcProto->getNameWithoutNamespace(), true);

            if (succeeded(mlirGenFunctionBody(functionLikeDeclarationBaseAST, name, dummyFuncOp, funcProto,
                                              genContextWithPassResult)))
            {
                exitNamespace();

                auto &passResult = genContextWithPassResult.passResult;

                // Root cause of the chained-sibling-method-return-gap's third layer (see
                // that memory): discovery always runs even when the function/method
                // already has an EXPLICIT return-type annotation - "// seems we need to
                // discover it all the time due to captured vars" above - so
                // functionReturnTypeShouldBeProvided/functionReturnType still get set from
                // trying to INFER a type from the body's return expression(s), even though
                // that inferred value will never be used when an explicit one already
                // exists. If a sibling method's prototype isn't registered yet (e.g.
                // `return this.scale(f) + e;` inside an object literal, discovered as a
                // side effect of discovering an unrelated OUTER function), the call can't
                // produce a value during this dummy run, so functionReturnType comes back
                // "none" - previously treated as "discovery failed to converge" even
                // though the explicit annotation makes that inferred value moot.
                auto hasExplicitReturnType = !!functionLikeDeclarationBaseAST->type;

                if (passResult->functionReturnTypeShouldBeProvided
                    && mth.isNoneType(passResult->functionReturnType)
                    && !hasExplicitReturnType)
                {
                    // has return value but type is not provided yet
                    genContextWithPassResult.clean();

                    // if THIS discovery is itself nested inside an outer speculative
                    // discovery/dummy run (e.g. an object literal's method being
                    // return-type-discovered as a side effect of discovering the
                    // enclosing function - see the allowPartialResolve tolerance in
                    // mlirGenPropertyAccessExpressionBaseLogic), a sibling member's
                    // prototype may not be registered yet, so a return expression that
                    // depends on it can legitimately come back as "unknown" here. Don't
                    // hard-fail the whole discovery over that - the outer caller (and
                    // the real, non-dummy compile pass) will resolve it once every
                    // sibling's prototype is registered.
                    if (genContext.dummyRun || genContext.allowPartialResolve)
                    {
                        return mlir::failure();
                    }

                    emitError(loc(functionLikeDeclarationBaseAST)) << TSLANG_CODE(20518) << "'return' is not found in function or return type can't be resolved";
                    return mlir::failure();
                }

                // a return whose value could not be made yet (`return utilValidate()` of a function declared after this
                // one, or of this one itself) beside one that could: the type of that one alone is the type for now,
                // but the function is discovered again when it is made - the union `utilValidate` returns was cast to
                // the type of `{ valid: true }` alone ("failed statement")
                funcProto->setDiscovered(true);
                // (and one declared in a function, its type declared: what it calls there may be a function declared after
                // it that captures - `function primary(): number { return expr(); }` before `function expr()` reading a local
                // of theirs - whose captures it has to capture too. Discovered once, it captured nothing: "'ts.Capture' op
                // using value defined outside the region", #2049)
                auto nestedInFunction = genContext.funcOp && genContext.funcOp != genContext.rootStatementsFuncOp;
                // (nor when the call is not in a `return`: `let v = term();`, #2104)
                if ((passResult->hasUnresolvedReturn && (!hasExplicitReturnType || nestedInFunction))
                    || (passResult->hasUnresolvedCall && nestedInFunction))
                {
                    if (!functionsWithUnresolvedReturn.insert(name).second)
                    {
                        // (found again, still to be found once more: a call of it reads what it is now)
                        functionsWithUnresolvedReturnRediscovered.insert(name);
                    }
                }
                else if (functionsWithUnresolvedReturn.erase(name))
                {
                    functionsWithUnresolvedReturnRediscovered.insert(name);
                }
                auto discoveredType = passResult->functionReturnType;
                // `let g = () => 1` a function giving a number is put into: this one gives a number too (makeNumbers, #2946)
                if (functionsGivingNumbers.contains(functionLikeDeclarationBaseAST.operator->())
                    && discoveredType && !hasExplicitReturnType)
                {
                    auto given = mth.stripLiteralType(discoveredType);
                    if (isa<mlir::IndexType>(given) || (isa<mlir::IntegerType>(given) && given.getIntOrFloatBitWidth() > 1))
                    {
                        discoveredType = getNumberType();
                    }
                }

                // `let g = () => () => 1; g = () => () => k`: what a function value gives may be a closure another time (#2945)
                if (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression)
                {
                    if (auto funcType = dyn_cast_or_null<mlir_ts::FunctionType>(discoveredType); funcType && !funcType.isCVarArg()
                        && mth.isObjectFieldFunctionWithoutThis(funcType) && !mth.isGenericType(funcType) && inferredPlacesHoldClosures())
                    {
                        discoveredType = mlir_ts::HybridFunctionType::get(builder.getContext(), funcType);
                    }
                }

                // a callback's (`xs.map(s => s[0])`) is a string, the type of what is made of its results. A declared function's
                // stays a character: the default library's `dataAt(s, i) { return s[i]; }` is read as its code, and a variable,
                // a field or an array given it holds a string all the same (#1547)
                if (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression)
                {
                    discoveredType = mth.characterAsString(discoveredType);
                }
                if (namesDryRuns)
                {
                    llvm::errs() << "mlirgen-stats: dry run " << name << " found "
                                 << (discoveredType ? to_print(discoveredType) : std::string("nothing"))
                                 << (passResult->hasUnresolvedReturn ? " unresolved" : "")
                                 << (passResult->hasBareReturn ? " bare-return" : "")
                                 << (bodyFallsOffEnd(functionLikeDeclarationBaseAST->body, coveredSwitches, neverCalls) ? " falls-off" : "") << "\n";                }

                // a bare `return;` beside value returns, or an end of the body that is reachable: T | undefined
                if ((passResult->hasBareReturn || bodyFallsOffEnd(functionLikeDeclarationBaseAST->body, coveredSwitches, neverCalls))
                    && !hasExplicitReturnType && discoveredType && !mth.isNoneType(discoveredType)
                    && !isa<mlir_ts::VoidType>(discoveredType))
                {
                    discoveredType = getUnionType(loc(functionLikeDeclarationBaseAST), discoveredType, getUndefinedType());
                }
                // a "none" discoveredType means inference didn't converge (see above) -
                // never let that silently overwrite an already-known (explicit or
                // previously-cached) return type.
                if (discoveredType && !mth.isNoneType(discoveredType) && discoveredType != funcProto->getReturnType())
                {
                    // TODO: do we need to convert it here? maybe send it as const object?

                    funcProto->setReturnType(mth.convertConstArrayTypeToArrayType(discoveredType));
                    LLVM_DEBUG(llvm::dbgs()
                                   << "\n!! ret type: " << funcProto->getReturnType() << ", name: " << name << "\n";);
                }

                // a member of a class declared in a function, reading that function's locals: nothing passes
                // them to it - a call through the object, or `new`, has no captures to give - so it is an
                // error, not a call with an argument missing (docs/classes-as-values-design.md §3)
                auto kind = (SyntaxKind)functionLikeDeclarationBaseAST;
                if (passResult->outerVariables.size() > 0 && genContext.thisType &&
                    isa<mlir_ts::ClassType>(genContext.thisType) &&
                    (kind == SyntaxKind::MethodDeclaration || kind == SyntaxKind::Constructor ||
                     kind == SyntaxKind::GetAccessor || kind == SyntaxKind::SetAccessor))
                {
                    auto classInfo = getClassInfoByFullName(mlir::cast<mlir_ts::ClassType>(genContext.thisType).getName().getValue());
                    // (what the instance holds is read from it, #2364)
                    auto *held = capturesOfClassMember(functionLikeDeclarationBaseAST, genContext);
                    std::string captured;
                    for (auto &outerVariable : passResult->outerVariables)
                    {
                        if (!held || !held->contains(outerVariable.getKey()))
                        {
                            captured = outerVariable.getKey().str();
                            break;
                        }
                    }

                    if (!captured.empty())
                    {
                        std::string className = classInfo ? classInfo->name.str() : to_print(genContext.thisType);
                        // (an instance of a generic class: `Counter<!ts.string>`)
                        className = className.substr(0, className.find('<'));
                        emitError(loc(functionLikeDeclarationBaseAST)) << TSLANG_CODE(20519)
                            << "a member of class '" << className.c_str() << "' reads '" << captured.c_str()
                            << "', a local of the function the class is declared in: only the instance members of a class that is "
                               "not generic can, and only a local declared before the class";
                        return mlir::failure();
                    }

                    passResult->outerVariables.clear();
                    passResult->outerVariableUses.clear();
                }

                // if we have captured parameters, add first param to send lambda's type(class)
                if (passResult->outerVariables.size() > 0)
                {
                    MLIRCodeLogic mcl(builder, compileOptions);
                    auto isObjectType =
                        genContext.thisType != nullptr && isa<mlir_ts::ObjectType>(genContext.thisType);
                    if (!isObjectType)
                    {
                        argTypes.insert(argTypes.begin(), mcl.CaptureType(passResult->outerVariables));
                    }

                    // (a function discovered again finds more: what a function declared after it captures, #2049)
                    getCaptureVarsMap().insert_or_assign(name, passResult->outerVariables);
                    getCaptureUsesMap().insert_or_assign(name, passResult->outerVariableUses);
                    funcProto->setHasCapturedVars(true);

                    LLVM_DEBUG(llvm::dbgs() << "\n!! has captured vars, name: " << name << "\n";);

                    LLVM_DEBUG(for (auto& var : passResult->outerVariables)
                    {
                        llvm::dbgs() << "\n!! ...captured var - name: " << var.second->getName() << ", type: " << var.second->getType() << "\n";
                    });
                }

                if (passResult->extraFieldsInThisContext.size() > 0)
                {
                    getLocalVarsInThisContextMap().insert({name, passResult->extraFieldsInThisContext});

                    funcProto->setHasExtraFields(true);
                }

                // An instance of a generic that calls itself (`fib(n - 1)` in `fib<si32>`) is not made yet when its body
                // calls it: that call reads `undefined`, and `s32 | undefined` was found. A dry run around this one had
                // the instance discovered again when made for real, with the type found here to call; with that dry
                // run skipped (cheap dry runs) this one is the only one. So it is run again, calling itself with the
                // type found, until that stays the same (a few times at most).
                auto foundType = funcProto->getReturnType();
                auto rerun = passResult->hasUnresolvedReturn && !hasExplicitReturnType && foundType
                    && !genContext.typeParamsWithArgs.empty()
                    && passResult->outerVariables.empty() && passResult->extraFieldsInThisContext.empty()
                    && !getFunctionTypeMap().count(name) && unresolvedReruns < 3;

                if (arrowsOfThisCall && !rerun && !passResult->hasUnresolvedReturn && !passResult->hasUnresolvedCall
                    && passResult->extraFieldsInThisContext.empty())
                {
                    arrowsOfThisCall->push_back({functionLikeDeclarationBaseAST.operator->(), name.str(), givenArgTypes, genContext.thisType,
                                                 foundType, passResult->outerVariables, passResult->outerVariableUses});
                }

                genContextWithPassResult.clean();

                LLVM_DEBUG(llvm::dbgs() << "\n\tSUCCESS - discovering 'return type' & 'captured variables' for : " << name << "\n";);

                if (rerun)
                {
                    unresolvedReruns++;
                    auto provisional = getFunctionType(argTypes, foundType, funcProto->isMultiArgs());
                    getFunctionTypeMap()[name] = provisional;
                    auto done = llvm::make_scope_exit([&]() {
                        unresolvedReruns--;
                        getFunctionTypeMap().erase(name);
                    });
                    funcProto->setDiscovered(false);
                    if (mlir::failed(discoverFunctionReturnTypeAndCapturedVars(functionLikeDeclarationBaseAST, name, argTypes,
                                                                               funcProto, genContext)))
                    {
                        // the type of the run that succeeded stands
                        funcProto->setDiscovered(true);
                        funcProto->setReturnType(foundType);
                    }
                }

                return mlir::success();
            }
            else
            {
                exitNamespace();

                genContextWithPassResult.clean();

                LLVM_DEBUG(llvm::dbgs() << "\n\tFAILED - discovering 'return type' & 'captured variables' for : " << name << "\n";);

                return mlir::failure();
            }
        }
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(FunctionDeclaration functionDeclarationAST, const GenContext &genContext)
    {
        // Outside an ambient context (`declare`, a .d.ts) a function without a body is an overload
        // signature, and the implementation that follows it is the function. Registering the
        // signature too made the implementation take its parameter list.
        auto isAmbient = (functionDeclarationAST->flags & NodeFlags::Ambient) == NodeFlags::Ambient
            || hasModifier(functionDeclarationAST, SyntaxKind::DeclareKeyword);
        if (!functionDeclarationAST->body && !isAmbient)
        {
            return mlir::success();
        }

        // A declared function binds one external symbol, and that has one signature: a second
        // declaration of it with another was "redefinition of symbol" from the verifier. The same
        // declaration again - one C function in two .d.ts files - is left to the first.
        if (!functionDeclarationAST->body)
        {
            auto [fullName, name] = getNameOfFunction(functionDeclarationAST, genContext);
            auto declared = declaredFunctions.find(fullName);
            if (declared == declaredFunctions.end() || declared->second.second != theModule.getOperation())
            {
                declaredFunctions[fullName] = {functionDeclarationAST, theModule.getOperation()};
                if (fullName == name)
                {
                    rootDeclaredFunctions.insert(fullName);
                }
            }
            else if (declared->second.first != functionDeclarationAST)
            {
                if (print(declared->second.first) == print(functionDeclarationAST))
                {
                    return mlir::success();
                }

                emitError(loc(functionDeclarationAST)) << TSLANG_CODE(20520)
                    << "'" << name << "' is declared again with another signature: a declared function is one external "
                    << "symbol, so it can't have overloads. Declare it once, with optional or union parameters, or "
                    << "give each signature a name of its own and bind them with @linkname";
                return mlir::failure();
            }
        }

        auto funcGenContext = GenContext(genContext);
        funcGenContext.clearScopeVars();
        // declaring function which is nested and object should not have this context (unless it is part of object declaration)
        if (!functionDeclarationAST->parent && funcGenContext.thisType != nullptr)
        {
            funcGenContext.thisType = nullptr;
        }

        mlir::OpBuilder::InsertionGuard guard(builder);
        settleCapturesOfBlockFunctions(functionDeclarationAST, funcGenContext);
        auto res = mlirGenFunctionLikeDeclaration(functionDeclarationAST, funcGenContext);
        return std::get<0>(res);
    }

    // Functions of one block that call each other in a circle (a parser's `expr`, `term`, `factor`, `expr` again): each
    // captures what the ones it calls capture, and the first is discovered when the others are not known. Before the
    // first of them is generated they are all discovered again, until none captures more than it did (#2104).
    void MLIRGenImpl::settleCapturesOfBlockFunctions(FunctionDeclaration functionDeclarationAST, const GenContext &genContext)
    {
        if (settlingCaptures || !statementsOfBlock || genContext.dummyRun || !functionDeclarationAST->body)
        {
            return;
        }

        // (in a block of the module's code none is known before it is generated, InModuleBlock: `{ let i = 1; function g() {
        // return h(); } function h() { return i; } g(); }` called an `h` that captures nothing, #2687)
        auto inModuleBlock = (functionDeclarationAST->internalFlags & InternalFlags::InModuleBlock) == InternalFlags::InModuleBlock;
        if (inModuleBlock ? llvm::none_of(*statementsOfBlock, [&](Statement statement) {
                return statement == SyntaxKind::FunctionDeclaration && !statement->processed
                       && Node(statement) != Node(functionDeclarationAST) && statement.as<FunctionDeclaration>()->name
                       && closureNames(functionDeclarationAST, MLIRHelper::getName(statement.as<FunctionDeclaration>()->name));
            })
                          : !genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp
                                || !functionsWithUnresolvedReturn.contains(std::get<0>(getNameOfFunction(functionDeclarationAST, genContext))))
        {
            return;
        }

        SmallVector<std::pair<FunctionDeclaration, std::string>> functions;
        for (auto statement : *statementsOfBlock)
        {
            if (statement != SyntaxKind::FunctionDeclaration)
            {
                continue;
            }

            auto function = statement.as<FunctionDeclaration>();
            auto fullName = std::get<0>(getNameOfFunction(function, genContext));
            if (function->body && !function->asteriskToken
                && (inModuleBlock ? !function->processed
                                  : !hasModifier(function, SyntaxKind::AsyncKeyword) && functionsWithUnresolvedReturn.contains(fullName)))
            {
                functions.push_back({function, fullName});
            }
        }

        if (functions.size() < 2)
        {
            return;
        }

        MLIRValueGuard<bool> settlingGuard(settlingCaptures);
        settlingCaptures = true;
        // (one of the module's code is found by its type once it is discovered, and was not again)
        GenContext settlingContext(genContext);
        settlingContext.forceDiscover = genContext.forceDiscover || inModuleBlock;
        auto captured = [&]() {
            size_t count = 0;
            for (auto &[function, fullName] : functions)
            {
                if (auto found = getCaptureVarsMap().find(fullName); found != getCaptureVarsMap().end())
                {
                    count += found->getValue().size();
                }
            }

            return count;
        };

        // (each round takes what a function captures one call further)
        for (size_t round = 0; round <= functions.size(); round++)
        {
            auto before = captured();
            for (auto &[function, fullName] : functions)
            {
                auto [funcOp, funcProto, result, isGeneric] = mlirGenFunctionPrototype(function, settlingContext);
                if (mlir::succeeded(result) && funcOp && !isGeneric)
                {
                    // (entered without its captures by the pass over the module's declarations, which an entry does not replace)
                    if (inModuleBlock)
                    {
                        getFunctionMap().erase(funcProto->getNameWithoutNamespace());
                    }

                    registerFunctionOp(funcProto, funcOp);
                }
            }

            if (round > 0 && captured() == before)
            {
                break;
            }
        }
    }

    // return(value: T) and throw(e) of a generator typed Generator<T, ...>, as JavaScript's: a generator paused at a
    // yield resumes there - through next() - finishing (`return`, so its finally blocks run) or throwing e (which
    // its own try/catch may catch, and then it goes on to its next yield); one not started yet, or finished, does
    // not run: return(value) gives `{ value, done: true }`, throw(e) throws e. Either finishes the generator
    // (step -1), unless its body caught the throw. GENERATOR_MODE_NAME tells the yield how to resume
    // (mlirGenGeneratorResumeChecks). A finally block that yields on the way out pauses the generator again:
    // return() gives what it yields, and the value is the generator's result when the finally is done.
    void MLIRGenImpl::addGeneratorResumeMethods(NodeFactory &nf, FunctionLikeDeclarationBase functionLikeDeclarationBaseAST,
                                                TypeNode yieldType, NodeArray<ObjectLiteralElementLike> &generatorObjectProperties,
                                                bool optionalReturnValue)
    {
        // the yields of the body - not of a function inside it - resume checking the mode
        // (a yield* hands it on to the yields its loop makes, mlirGenYieldStar)
        FilterVisitorSkipFuncsAST<YieldExpression> yieldsVisitor(SyntaxKind::YieldExpression, [&](auto yieldExpression) {
            yieldExpression->internalFlags |= InternalFlags::GeneratorResumable;
        });

        if (functionLikeDeclarationBaseAST->body)
        {
            yieldsVisitor.visit(functionLikeDeclarationBaseAST->body);
        }

        auto thisProp = [&](const char *name) {
            return nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), nf.createIdentifier(stows(std::string(name))));
        };
        auto number = [&](const char *value) { return nf.createNumericLiteral(stows(std::string(value)), TokenFlags::None); };
        auto assign = [&](Expression target, Expression value) {
            return nf.createExpressionStatement(
                nf.createBinaryExpression(target, nf.createToken(SyntaxKind::EqualsToken), value));
        };
        auto finished = [&]() {
            return assign(thisProp(GENERATOR_STEP),
                          nf.createPrefixUnaryExpression(SyntaxKind::MinusToken, number("1")));
        };
        auto paused = [&]() {
            return nf.createBinaryExpression(thisProp(GENERATOR_STEP), nf.createToken(SyntaxKind::GreaterThanToken),
                                             number("0"));
        };
        auto resultType = [&]() {
            NodeArray<TypeElement> members;
            members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("value")), undefined, yieldType));
            members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("done")), undefined,
                                                         nf.createToken(SyntaxKind::BooleanKeyword).as<TypeNode>()));
            return nf.createTypeLiteralNode(members);
        };
        auto anyType = [&]() { return nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(); };
        auto callNext = [&]() {
            return nf.createCallExpression(thisProp(ITERATOR_NEXT), undefined, NodeArray<Expression>());
        };

        // the mode, and what throw() was given
        generatorObjectProperties.push_back(
            nf.createPropertyAssignment(nf.createIdentifier(S(GENERATOR_MODE_NAME)), number("0")));
        // (a number in it, not `<any>undefined`: under -mm=own an object literal's field of `<any>undefined` or
        // `<any>null` was released twice - its box stored into the object and given back at the end as well, a
        // double free wasm's heap caught; TSLANG 153)
        generatorObjectProperties.push_back(nf.createPropertyAssignment(
            nf.createIdentifier(S(GENERATOR_THROWN_NAME)),
            nf.createTypeAssertion(anyType(), number("0"))));

        auto addMethod = [&](const char *name, NodeArray<ParameterDeclaration> parameters, NodeArray<Statement> statements) {
            auto method = nf.createMethodDeclaration(undefined, undefined, nf.createIdentifier(stows(std::string(name))), undefined,
                                                     undefined, parameters, resultType(),
                                                     nf.createBlock(statements, /*multiLine*/ false));
            method->pos = functionLikeDeclarationBaseAST->pos;
            method->_end = functionLikeDeclarationBaseAST->_end;
            generatorObjectProperties.push_back(method);
        };

        // return(value: T) {
        //     if (this.step > 0) { this.mode = 2; this.thrown = <any>value; return this.next(); }
        //     this.step = -1;
        //     return { value: value, done: true };
        // }
        // Under -mm=own only for a T that owns nothing (a number, a boolean): the result would hold the value the
        // caller lends ("an object literal that holds a value it owns is moved only into a local ..."), as next(v)
        // keeps one; the generator then has no return() (the library declares it optional)
        SyntaxKind yieldKind = yieldType;
        auto ownsNothing = yieldKind == SyntaxKind::NumberKeyword || yieldKind == SyntaxKind::BooleanKeyword
                           || yieldKind == SyntaxKind::BigIntKeyword;
        if (compileOptions.memoryModel != MemoryModelOwn || ownsNothing)
        {
            NodeArray<ParameterDeclaration> parameters;
            auto valueName = nf.createIdentifier(S("value"));
            parameters.push_back(
                optionalReturnValue
                    ? nf.createParameterDeclaration(undefined, undefined, valueName, nf.createToken(SyntaxKind::QuestionToken), yieldType)
                    : nf.createParameterDeclaration(undefined, undefined, valueName, undefined, yieldType));

            NodeArray<Statement> resume;
            resume.push_back(assign(thisProp(GENERATOR_MODE_NAME), number("2")));
            // the value the generator finishes with (the resume point's `return this.thrown`), a yield of a finally
            // on the way out given back as the result
            resume.push_back(assign(thisProp(GENERATOR_THROWN_NAME), nf.createTypeAssertion(anyType(), nf.createIdentifier(S("value")))));
            resume.push_back(nf.createReturnStatement(callNext()));

            NodeArray<ObjectLiteralElementLike> resultProperties;
            resultProperties.push_back(nf.createPropertyAssignment(
                nf.createIdentifier(S("value")),
                optionalReturnValue ? Expression(nf.createTypeAssertion(yieldType, nf.createIdentifier(S("value"))))
                                    : Expression(nf.createIdentifier(S("value")))));
            resultProperties.push_back(nf.createPropertyAssignment(nf.createIdentifier(S("done")), nf.createToken(SyntaxKind::TrueKeyword)));

            NodeArray<Statement> statements;
            statements.push_back(nf.createIfStatement(paused(), nf.createBlock(resume, false), undefined));
            statements.push_back(finished());
            // (its storage is named after its location: the body's span, which no other literal of the generator has - the
            // generator object takes the function's. With none, the name came from an empty span, which a debug
            // compiler stopped on, and two generators at one position would have shared it)
            auto result = nf.createObjectLiteralExpression(resultProperties, false);
            auto spanOf = functionLikeDeclarationBaseAST->body ? static_cast<Node>(functionLikeDeclarationBaseAST->body)
                                                               : static_cast<Node>(functionLikeDeclarationBaseAST);
            result->pos = spanOf->pos;
            result->_end = spanOf->_end;
            statements.push_back(nf.createReturnStatement(result));
            addMethod("return", parameters, statements);
        }

        // throw(e: any) {
        //     if (this.step > 0) {
        //         this.mode = 1; this.thrown = e;
        //         try { return this.next(); } catch (x) { this.step = -1; throw x; }
        //     }
        //     this.step = -1;
        //     throw e;
        // }
        {
            NodeArray<ParameterDeclaration> parameters;
            parameters.push_back(
                nf.createParameterDeclaration(undefined, undefined, nf.createIdentifier(S("e")), undefined, anyType()));

            NodeArray<Statement> tryStatements;
            tryStatements.push_back(nf.createReturnStatement(callNext()));

            NodeArray<Statement> catchStatements;
            catchStatements.push_back(finished());
            catchStatements.push_back(nf.createThrowStatement(nf.createIdentifier(S("x"))));
            auto catchClause = nf.createCatchClause(
                nf.createVariableDeclaration(nf.createIdentifier(S("x")), undefined, undefined, undefined),
                nf.createBlock(catchStatements, false));

            NodeArray<Statement> resume;
            resume.push_back(assign(thisProp(GENERATOR_MODE_NAME), number("1")));
            resume.push_back(assign(thisProp(GENERATOR_THROWN_NAME), nf.createIdentifier(S("e"))));
            resume.push_back(nf.createTryStatement(nf.createBlock(tryStatements, false), catchClause, undefined));

            NodeArray<Statement> statements;
            statements.push_back(nf.createIfStatement(paused(), nf.createBlock(resume, false), undefined));
            statements.push_back(finished());
            statements.push_back(nf.createThrowStatement(nf.createIdentifier(S("e"))));
            addMethod("throw", parameters, statements);
        }
    }

    // -mm=own: `__close() { if (this.step > 0) { this.mode = 3; this.next(); } this.step = -1; }`, what a for...of left early
    // calls: the generator finishes at its yield, its finally blocks run. It takes no value, so a generator of strings or
    // objects, or with no type written, has it, whose return(value) would have to keep what it is lent (#2106)
    void MLIRGenImpl::addGeneratorCloseMethod(NodeFactory &nf, FunctionLikeDeclarationBase functionLikeDeclarationBaseAST,
                                              NodeArray<ObjectLiteralElementLike> &generatorObjectProperties)
    {
        auto needsResume = false;
        FilterVisitorSkipFuncsAST<TryStatement> tryVisitor(SyntaxKind::TryStatement, [&](auto) { needsResume = true; });
        tryVisitor.visit(functionLikeDeclarationBaseAST->body);
        FilterVisitorSkipFuncsAST<ForOfStatement> loopVisitor(SyntaxKind::ForOfStatement, [&](auto forOfStatement) {
            FilterVisitorSkipFuncsAST<YieldExpression> yieldInLoop(SyntaxKind::YieldExpression, [&](auto) { needsResume = true; });
            yieldInLoop.visit(forOfStatement->statement);
        });
        loopVisitor.visit(functionLikeDeclarationBaseAST->body);
        // (a yield* of a name or a call is resumed at its yield, one of anything else is not: mlirGenYieldStar)
        auto resumable = true;
        FilterVisitorSkipFuncsAST<YieldExpression> yieldsVisitor(SyntaxKind::YieldExpression, [&](auto yieldExpression) {
            if (yieldExpression->asteriskToken)
            {
                Expression delegate = yieldExpression->expression;
                while (delegate == SyntaxKind::ParenthesizedExpression)
                {
                    delegate = delegate.as<ParenthesizedExpression>()->expression;
                }

                needsResume = true;
                resumable &= delegate == SyntaxKind::Identifier || delegate == SyntaxKind::CallExpression;
            }
        });
        yieldsVisitor.visit(functionLikeDeclarationBaseAST->body);
        if (!needsResume || !resumable)
        {
            return;
        }

        auto thisProp = [&](const char *name) {
            return nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), nf.createIdentifier(stows(std::string(name))));
        };
        auto number = [&](const char *value) { return nf.createNumericLiteral(stows(std::string(value)), TokenFlags::None); };
        auto assign = [&](Expression target, Expression value) {
            return nf.createExpressionStatement(nf.createBinaryExpression(target, nf.createToken(SyntaxKind::EqualsToken), value));
        };

        auto hasMode = llvm::any_of(generatorObjectProperties, [&](auto property) {
            return property == SyntaxKind::PropertyAssignment
                   && MLIRHelper::getName(Node(property).as<PropertyAssignment>()->name) == GENERATOR_MODE_NAME;
        });
        if (!hasMode)
        {
            FilterVisitorSkipFuncsAST<YieldExpression> marks(SyntaxKind::YieldExpression, [&](auto yieldExpression) {
                yieldExpression->internalFlags |= InternalFlags::GeneratorResumable;
            });
            marks.visit(functionLikeDeclarationBaseAST->body);
            generatorObjectProperties.push_back(
                nf.createPropertyAssignment(nf.createIdentifier(S(GENERATOR_MODE_NAME)), number("0")));
        }

        NodeArray<Statement> resume;
        resume.push_back(assign(thisProp(GENERATOR_MODE_NAME), number("3")));
        // (an async generator's next() is awaited, in an async close(), #2671)
        auto isAsync = hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword);
        auto toTheEnd = nf.createCallExpression(thisProp(ITERATOR_NEXT), undefined, NodeArray<Expression>());
        resume.push_back(nf.createExpressionStatement(isAsync ? (Expression)nf.createAwaitExpression(toTheEnd) : (Expression)toTheEnd));

        NodeArray<Statement> statements;
        statements.push_back(nf.createIfStatement(
            nf.createBinaryExpression(thisProp(GENERATOR_STEP), nf.createToken(SyntaxKind::GreaterThanToken), number("0")),
            nf.createBlock(resume, false), undefined));
        statements.push_back(assign(thisProp(GENERATOR_STEP), nf.createPrefixUnaryExpression(SyntaxKind::MinusToken, number("1"))));
        NodeArray<ModifierLike> modifiers;
        if (isAsync)
        {
            modifiers.push_back(nf.createToken(SyntaxKind::AsyncKeyword));
        }

        auto method = nf.createMethodDeclaration(modifiers, undefined, nf.createIdentifier(S(GENERATOR_CLOSE_NAME)), undefined,
                                                 undefined, NodeArray<ParameterDeclaration>(),
                                                 nf.createToken(SyntaxKind::VoidKeyword).as<TypeNode>(),
                                                 nf.createBlock(statements, /*multiLine*/ false));
        method->pos = functionLikeDeclarationBaseAST->pos;
        method->_end = functionLikeDeclarationBaseAST->_end;
        generatorObjectProperties.push_back(method);
    }

    // return(value) and throw(e) of a generator with no type written and nothing to run on the way out (no try, no yield*)
    void MLIRGenImpl::addGeneratorFinishMethods(NodeFactory &nf, FunctionLikeDeclarationBase functionLikeDeclarationBaseAST,
                                                NodeArray<ObjectLiteralElementLike> &generatorObjectProperties)
    {
        auto anyType = [&]() { return nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(); };
        auto finished = [&]() {
            return nf.createExpressionStatement(nf.createBinaryExpression(
                nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), nf.createIdentifier(S(GENERATOR_STEP))),
                nf.createToken(SyntaxKind::EqualsToken),
                nf.createPrefixUnaryExpression(SyntaxKind::MinusToken, nf.createNumericLiteral(S("1"), TokenFlags::None))));
        };
        auto resultType = [&]() {
            NodeArray<TypeElement> members;
            members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("value")), undefined, anyType()));
            members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("done")), undefined,
                                                         nf.createToken(SyntaxKind::BooleanKeyword).as<TypeNode>()));
            return nf.createTypeLiteralNode(members);
        };
        auto addMethod = [&](const char *name, const char *parameterName, NodeArray<Statement> statements) {
            NodeArray<ParameterDeclaration> parameters;
            parameters.push_back(nf.createParameterDeclaration(undefined, undefined, nf.createIdentifier(stows(std::string(parameterName))),
                                                               undefined, anyType()));
            auto method = nf.createMethodDeclaration(undefined, undefined, nf.createIdentifier(stows(std::string(name))), undefined,
                                                     undefined, parameters, resultType(), nf.createBlock(statements, false));
            method->pos = functionLikeDeclarationBaseAST->pos;
            method->_end = functionLikeDeclarationBaseAST->_end;
            generatorObjectProperties.push_back(method);
        };

        {
            NodeArray<ObjectLiteralElementLike> resultProperties;
            resultProperties.push_back(nf.createPropertyAssignment(nf.createIdentifier(S("value")), nf.createIdentifier(S("value"))));
            resultProperties.push_back(nf.createPropertyAssignment(nf.createIdentifier(S("done")), nf.createToken(SyntaxKind::TrueKeyword)));
            // (its storage is named after its location: the body's span, which no other literal of the generator has)
            auto result = nf.createObjectLiteralExpression(resultProperties, false);
            Node spanOf = functionLikeDeclarationBaseAST->body;
            result->pos = spanOf->pos;
            result->_end = spanOf->_end;

            NodeArray<Statement> statements;
            statements.push_back(finished());
            statements.push_back(nf.createReturnStatement(result));
            addMethod("return", "value", statements);
        }

        {
            NodeArray<Statement> statements;
            statements.push_back(finished());
            statements.push_back(nf.createThrowStatement(nf.createIdentifier(S("e"))));
            addMethod("throw", "e", statements);
        }
    }

    // Where a yield of a generator typed Generator<...> resumes (GeneratorResumable): throw() asked it to throw
    // there, return() to finish there (addGeneratorResumeMethods).
    //     if (this.mode == 1) { this.mode = 0; throw this.thrown; }
    //     if (this.mode == 2) { this.mode = 0; return; }
    mlir::LogicalResult MLIRGenImpl::mlirGenGeneratorResumeChecks(mlir::Location location, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto thisProp = [&](const char *name) {
            return nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), nf.createIdentifier(stows(std::string(name))));
        };
        auto modeIs = [&](const char *value) {
            return nf.createBinaryExpression(thisProp(GENERATOR_MODE_NAME), nf.createToken(SyntaxKind::EqualsEqualsToken),
                                             nf.createNumericLiteral(stows(std::string(value)), TokenFlags::None));
        };
        auto resetMode = [&]() {
            return nf.createExpressionStatement(nf.createBinaryExpression(
                thisProp(GENERATOR_MODE_NAME), nf.createToken(SyntaxKind::EqualsToken),
                nf.createNumericLiteral(S("0"), TokenFlags::None)));
        };

        // -mm=own: the delegate of a yield* is exchanged into a local of next() for a call on it and back, as for its
        // next() (mlirGenYieldStar): `{ let .yq: G | undefined = undefined; [.yq, .yd] = [.yd, .yq];
        // try { <calls on .yq!> } finally { [.yq, .yd] = [.yd, .yq]; } }`
        auto ownDelegate = genContext.yieldStarDelegate && compileOptions.memoryModel == MemoryModelOwn
                           && genContext.typeAliasMap.count(".YS_G");
        auto delegateLocal = [&]() { return nf.createIdentifier(stows(".yq" + std::string(genContext.yieldStarDelegate))); };
        auto withDelegateLocal = [&](NodeArray<Statement> callStatements) {
            auto delegateIdent = nf.createIdentifier(stows(std::string(genContext.yieldStarDelegate)));
            auto localIdent = delegateLocal();
            auto exchange = [&]() {
                NodeArray<Expression> targets;
                targets.push_back(localIdent);
                targets.push_back(delegateIdent);
                NodeArray<Expression> values;
                values.push_back(delegateIdent);
                values.push_back(localIdent);
                return nf.createExpressionStatement(nf.createBinaryExpression(
                           nf.createArrayLiteralExpression(targets, false), nf.createToken(SyntaxKind::EqualsToken),
                           nf.createArrayLiteralExpression(values, false))).as<Statement>();
            };

            NodeArray<TypeNode> members;
            members.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".YS_G")).as<Node>()).as<TypeNode>());
            members.push_back(nf.createToken(SyntaxKind::UndefinedKeyword).as<TypeNode>());
            auto localDeclaration = nf.createVariableDeclaration(localIdent, undefined, nf.createUnionTypeNode(members).as<TypeNode>(),
                                                                 nf.createIdentifier(S(UNDEFINED_NAME)));
            localDeclaration->internalFlags |= InternalFlags::StackLocal;
            NodeArray<VariableDeclaration> localDeclarations;
            localDeclarations.push_back(localDeclaration);

            NodeArray<Statement> backStatements;
            backStatements.push_back(exchange());

            NodeArray<Statement> delegateStatements;
            delegateStatements.push_back(
                nf.createVariableStatement(undefined, nf.createVariableDeclarationList(localDeclarations, NodeFlags::Let)));
            delegateStatements.push_back(exchange());
            delegateStatements.push_back(nf.createTryStatement(nf.createBlock(callStatements, false), undefined,
                                                               nf.createBlock(backStatements, false)));
            return nf.createBlock(delegateStatements, false).as<Statement>();
        };

        // -mm=own: what was thrown, exchanged out of the generator's field into a local first: given from the field,
        // the delegate's throw() - which keeps what it is given - was taken for a call that may overwrite the field it
        // borrows (`let .yt: any = <any>0; [.yt, this.thrown] = [this.thrown, .yt];`)
        auto thrownLocal = [&]() { return nf.createIdentifier(stows(".yt" + std::string(genContext.yieldStarDelegate))); };
        auto exchangeThrown = [&](NodeArray<Statement> &statements) {
            NodeArray<VariableDeclaration> thrownDeclarations;
            auto thrownDeclaration = nf.createVariableDeclaration(
                thrownLocal(), undefined, nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(),
                nf.createTypeAssertion(nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(),
                                       nf.createNumericLiteral(S("0"), TokenFlags::None)));
            thrownDeclaration->internalFlags |= InternalFlags::StackLocal;
            thrownDeclarations.push_back(thrownDeclaration);
            NodeArray<Expression> thrownTargets;
            thrownTargets.push_back(thrownLocal());
            thrownTargets.push_back(thisProp(GENERATOR_THROWN_NAME));
            NodeArray<Expression> thrownValues;
            thrownValues.push_back(thisProp(GENERATOR_THROWN_NAME));
            thrownValues.push_back(thrownLocal());
            statements.push_back(
                nf.createVariableStatement(undefined, nf.createVariableDeclarationList(thrownDeclarations, NodeFlags::Let)));
            statements.push_back(nf.createExpressionStatement(nf.createBinaryExpression(
                nf.createArrayLiteralExpression(thrownTargets, false), nf.createToken(SyntaxKind::EqualsToken),
                nf.createArrayLiteralExpression(thrownValues, false))));
        };

        NodeArray<Statement> throwStatements;
        throwStatements.push_back(resetMode());
        if (genContext.yieldStarDelegate && genContext.yieldStarResult && genContext.yieldStarSkipNext && ownDelegate)
        {
            // -mm=own, the same in the local the delegate is exchanged into (TSLANG 184):
            //   { ...exchange...; try { if (.yq!.throw) { .yc = .yq!.throw!(this.thrown); .ys = true; } } finally { ... } }
            //   if (!.ys) throw this.thrown;
            auto delegateThrow = [&]() {
                return nf.createPropertyAccessExpression(nf.createNonNullExpression(delegateLocal()), nf.createIdentifier(S("throw")));
            };
            auto skipIdent = [&]() { return nf.createIdentifier(stows(std::string(genContext.yieldStarSkipNext))); };
            NodeArray<Expression> arguments;
            arguments.push_back(thrownLocal());
            NodeArray<Statement> handStatements;
            exchangeThrown(handStatements);
            // (`!` read out unchecked - the `if` checked it: a call of the optional method otherwise gives the call's
            // result or a default, "a value is merged from several branches" for elements that own memory)
            auto checkedThrow = nf.createNonNullExpression(delegateThrow());
            checkedThrow->internalFlags |= InternalFlags::CalleeNonNull;
            handStatements.push_back(nf.createExpressionStatement(nf.createBinaryExpression(
                nf.createIdentifier(stows(std::string(genContext.yieldStarResult))), nf.createToken(SyntaxKind::EqualsToken),
                nf.createCallExpression(checkedThrow, undefined, arguments))));
            handStatements.push_back(nf.createExpressionStatement(
                nf.createBinaryExpression(skipIdent(), nf.createToken(SyntaxKind::EqualsToken), nf.createToken(SyntaxKind::TrueKeyword))));
            NodeArray<Statement> callStatements;
            callStatements.push_back(nf.createIfStatement(delegateThrow(), nf.createBlock(handStatements, false), undefined));
            throwStatements.push_back(withDelegateLocal(callStatements));
            throwStatements.push_back(nf.createIfStatement(
                nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::ExclamationToken), skipIdent()),
                nf.createThrowStatement(thisProp(GENERATOR_THROWN_NAME)), undefined));
        }
        else if (genContext.yieldStarDelegate && genContext.yieldStarResult && genContext.yieldStarSkipNext)
        {
            // at the yield of a yield* whose delegate has throw(): handed to it, its result the loop's next step
            // (mlirGenYieldStar) - `if (.yd.throw) { .yc = .yd.throw!(this.thrown); .ys = true; } else throw this.thrown;`
            auto delegateThrow = [&]() {
                return nf.createPropertyAccessExpression(nf.createIdentifier(stows(std::string(genContext.yieldStarDelegate))),
                                                         nf.createIdentifier(S("throw")));
            };
            // (-mm=own - a delegate a parameter names, `yield* it`, TSLANG 186 - with what was thrown in a local, as above)
            auto own = compileOptions.memoryModel == MemoryModelOwn;
            NodeArray<Expression> arguments;
            arguments.push_back(own ? Expression(thrownLocal()) : Expression(thisProp(GENERATOR_THROWN_NAME)));
            NodeArray<Statement> handStatements;
            if (own)
            {
                exchangeThrown(handStatements);
            }

            // (read out unchecked, as above: tested by the `if` around it)
            auto checkedThrow = nf.createNonNullExpression(delegateThrow());
            checkedThrow->internalFlags |= InternalFlags::CalleeNonNull;
            handStatements.push_back(nf.createExpressionStatement(nf.createBinaryExpression(
                nf.createIdentifier(stows(std::string(genContext.yieldStarResult))), nf.createToken(SyntaxKind::EqualsToken),
                nf.createCallExpression(checkedThrow, undefined, arguments))));
            handStatements.push_back(nf.createExpressionStatement(nf.createBinaryExpression(
                nf.createIdentifier(stows(std::string(genContext.yieldStarSkipNext))), nf.createToken(SyntaxKind::EqualsToken),
                nf.createToken(SyntaxKind::TrueKeyword))));
            throwStatements.push_back(nf.createIfStatement(delegateThrow(), nf.createBlock(handStatements, false),
                                                           nf.createThrowStatement(thisProp(GENERATOR_THROWN_NAME))));
        }
        else
        {
            throwStatements.push_back(nf.createThrowStatement(thisProp(GENERATOR_THROWN_NAME)));
        }

        // with the value return() was given (kept in `.thrown`)
        // (not where the type of next() is being found: an `any`, it made every value of a generator with no type written an
        // `any`, #2356)
        auto finish = nf.createReturnStatement(genContext.passResult
            ? nf.createIdentifier(S(UNDEFINED_NAME)).as<Expression>() : thisProp(GENERATOR_THROWN_NAME).as<Expression>());
        finish->internalFlags |= InternalFlags::GeneratorReturn;
        NodeArray<Statement> returnStatements;
        returnStatements.push_back(resetMode());
        // at the yield of a yield*: the delegate's return() first, with the same value (mlirGenYieldStar)
        // (a delegate held for its throw() only has no return() to call, TSLANG 186)
        if (ownDelegate && genContext.yieldStarHasReturn)
        {
            // -mm=own: in the local the delegate is exchanged into, `.yq!.return?.(this.thrown)`
            NodeArray<Expression> arguments;
            arguments.push_back(thisProp(GENERATOR_THROWN_NAME));
            NodeArray<Statement> callStatements;
            callStatements.push_back(nf.createExpressionStatement(nf.createCallChain(
                nf.createPropertyAccessExpression(nf.createNonNullExpression(delegateLocal()), nf.createIdentifier(S("return"))),
                nf.createToken(SyntaxKind::QuestionDotToken), undefined, arguments)));
            returnStatements.push_back(withDelegateLocal(callStatements));
        }
        else if (genContext.yieldStarDelegate && genContext.yieldStarHasReturn)
        {
            NodeArray<Expression> arguments;
            arguments.push_back(thisProp(GENERATOR_THROWN_NAME));
            // `.yd.return?.(this.thrown)`
            auto delegateReturn = nf.createCallChain(
                nf.createPropertyAccessExpression(nf.createIdentifier(stows(std::string(genContext.yieldStarDelegate))),
                                                  nf.createIdentifier(S("return"))),
                nf.createToken(SyntaxKind::QuestionDotToken), undefined, arguments);
            returnStatements.push_back(nf.createExpressionStatement(delegateReturn));
        }

        returnStatements.push_back(finish);

        // __close() (-mm=own): nothing is given back; the delegate of a yield* is closed first
        NodeArray<Statement> closeStatements;
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            closeStatements.push_back(resetMode());
            if (genContext.yieldStarDelegate)
            {
                auto delegateType = ownDelegate ? genContext.typeAliasMap.lookup(".YS_G")
                                                : evaluate(nf.createIdentifier(stows(std::string(genContext.yieldStarDelegate))), genContext);
                auto delegateInterface = dyn_cast_or_null<mlir_ts::InterfaceType>(delegateType);
                auto delegateInfo = delegateInterface ? getInterfaceInfoByFullName(delegateInterface.getName().getValue()) : InterfaceInfo::TypePtr();
                if (delegateInfo && delegateInfo->findField(builder.getStringAttr(GENERATOR_CLOSE_NAME)))
                {
                    auto delegate = ownDelegate ? Expression(nf.createNonNullExpression(delegateLocal()))
                                                : Expression(nf.createIdentifier(stows(std::string(genContext.yieldStarDelegate))));
                    auto call = nf.createExpressionStatement(nf.createCallChain(
                        nf.createPropertyAccessExpression(delegate, nf.createIdentifier(S(GENERATOR_CLOSE_NAME))),
                        nf.createToken(SyntaxKind::QuestionDotToken), undefined, NodeArray<Expression>()));
                    if (ownDelegate)
                    {
                        NodeArray<Statement> callStatements;
                        callStatements.push_back(call);
                        closeStatements.push_back(withDelegateLocal(callStatements));
                    }
                    else
                    {
                        closeStatements.push_back(call);
                    }
                }
            }

            auto finishClosed = nf.createReturnStatement(nf.createIdentifier(S(UNDEFINED_NAME)));
            finishClosed->internalFlags |= InternalFlags::GeneratorReturn;
            closeStatements.push_back(finishClosed);
        }

        // (one with __close() only has nothing return() or throw() was given)
        auto closesOnly = compileOptions.memoryModel == MemoryModelOwn
                          && !evaluateProperty(nf.createToken(SyntaxKind::ThisKeyword), GENERATOR_THROWN_NAME, genContext);
        LocationHelper lh(builder.getContext());
        auto [pos, _end] = lh.getSpan(location);
        for (auto [mode, statements] :
             {std::make_pair("1", throwStatements), std::make_pair("2", returnStatements), std::make_pair("3", closeStatements)})
        {
            if (statements.empty() || (closesOnly && StringRef(mode) != "3"))
            {
                continue;
            }

            auto ifStatement = nf.createIfStatement(modeIs(mode), nf.createBlock(statements, false), undefined);
            ifStatement->pos = pos;
            ifStatement->_end = _end;
            if (mlir::failed(mlirGen(ifStatement, genContext)))
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    FunctionLikeDeclarationBase MLIRGenImpl::buildGeneratorWrapperDeclaration(
        FunctionLikeDeclarationBase functionLikeDeclarationBaseAST, mlir::Location location, const GenContext *genContext)
    {
        auto fixThisReference = functionLikeDeclarationBaseAST == SyntaxKind::MethodDeclaration;
        auto thisIsParameter = false;
        if (functionLikeDeclarationBaseAST->parameters.size() > 0)
        {
            auto nameNode = functionLikeDeclarationBaseAST->parameters.front()->name;
            if (nameNode == SyntaxKind::Identifier)
            {
                auto ident = nameNode.as<Identifier>();
                if (ident->escapedText == S(THIS_NAME))
                {
                    fixThisReference = true;
                    thisIsParameter = true;
                }
            }
        }
        
        NodeFactory nf(NodeFactoryFlags::None);

        auto stepIdent = nf.createIdentifier(S(GENERATOR_STEP));

        // create return object
        NodeArray<ObjectLiteralElementLike> generatorObjectProperties;

        // add step field
        auto stepProp = nf.createPropertyAssignment(stepIdent, nf.createNumericLiteral(S("0"), TokenFlags::None));
        generatorObjectProperties.push_back(stepProp);

        // create body of next method
        NodeArray<Statement> nextStatements;

        // add main switcher
        auto stepAccess = nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), stepIdent);

        // a finished generator - `return` sets step to -1 - gives {value: undefined, done: true} from then on
        auto finishedCheck = nf.createIfStatement(
            nf.createBinaryExpression(stepAccess, nf.createToken(SyntaxKind::LessThanToken), nf.createNumericLiteral(S("0"), TokenFlags::None)),
            nf.createReturnStatement(getYieldReturnObject(nf, location, nf.createIdentifier(S(UNDEFINED_NAME)), true)),
            undefined);
        nextStatements.push_back(finishedCheck);

        // call stateswitch
        auto callStat = nf.createExpressionStatement(
            nf.createCallExpression(nf.createIdentifier(S(GENERATOR_SWITCHSTATE)), undefined, {stepAccess}));

        nextStatements.push_back(callStat);

        // the statements of next() that use the generator object's own `this`, not the body's
        auto ownStatementsCount = nextStatements.size();

        // Generator<T, TReturn> with a TReturn of its own (not T, void, undefined or any): a returned value has no
        // place in next()'s `{ value: T }` (see nextResultType below)
        auto returnTypeOfItsOwn = false;
        if (auto declaredType = functionLikeDeclarationBaseAST->type; declaredType && declaredType == SyntaxKind::TypeReference)
        {
            auto typeReference = declaredType.as<TypeReferenceNode>();
            if (typeReference->typeName == SyntaxKind::Identifier &&
                MLIRHelper::getName(typeReference->typeName.as<Identifier>()) == "Generator" &&
                typeReference->typeArguments.size() >= 2)
            {
                auto yieldType = typeReference->typeArguments[0];
                auto returnType = typeReference->typeArguments[1];
                SyntaxKind returnKind = returnType;
                returnTypeOfItsOwn = returnKind != SyntaxKind::VoidKeyword && returnKind != SyntaxKind::UndefinedKeyword &&
                                     returnKind != SyntaxKind::AnyKeyword && print(returnType) != print(yieldType);
            }
        }

        // a yield in a catch clause (YieldInCatch) or a finally block (YieldInFinally) can't be resumed: said at the
        // yield
        FilterVisitorSkipFuncsAST<TryStatement> trysVisitor(SyntaxKind::TryStatement, [&](auto tryStatement) {
            if (tryStatement->catchClause && tryStatement->catchClause->block)
            {
                FilterVisitorSkipFuncsAST<YieldExpression> yieldsInCatch(SyntaxKind::YieldExpression, [&](auto yieldExpression) {
                    yieldExpression->internalFlags |= InternalFlags::YieldInCatch;
                });
                yieldsInCatch.visit(tryStatement->catchClause->block);
            }

            if (tryStatement->finallyBlock)
            {
                FilterVisitorSkipFuncsAST<YieldExpression> yieldsInFinally(SyntaxKind::YieldExpression, [&](auto yieldExpression) {
                    yieldExpression->internalFlags |= InternalFlags::YieldInFinally;
                    tryStatement->internalFlags |= InternalFlags::YieldInFinally;
                });
                yieldsInFinally.visit(tryStatement->finallyBlock);
            }
        });

        if (functionLikeDeclarationBaseAST->body)
        {
            trysVisitor.visit(functionLikeDeclarationBaseAST->body);
        }

        auto returnsOther = false;
        // a `return` of the body finishes the generator; one of a nested function is that function's own
        FilterVisitorSkipFuncsAST<ReturnStatement> returnsVisitor(SyntaxKind::ReturnStatement, [&](auto returnStatement) {
            returnStatement->internalFlags |= InternalFlags::GeneratorReturn;
            if (returnTypeOfItsOwn && returnStatement->expression)
            {
                returnsOther = true;
                returnStatement->internalFlags |= InternalFlags::GeneratorReturnOfOtherType;
            }
        });

        if (functionLikeDeclarationBaseAST->body)
        {
            returnsVisitor.visit(functionLikeDeclarationBaseAST->body);
        }

        // (what a loop, a spread or a `yield*` statement drops: an error where next() of it is called, which could read it)
        if (returnsOther && genContext)
        {
            if (auto generatorType = dyn_cast_or_null<mlir_ts::InterfaceType>(getType(functionLikeDeclarationBaseAST->type, *genContext)))
            {
                auto name = generatorType.getName().getValue();
                generatorsReturningOther.insert(name);
                if (auto call = nextCallsOfGenerators.find(name); call != nextCallsOfGenerators.end())
                {
                    emitReturnedOfOtherType(call->second);
                }
            }
        }

        // add function body to statements to first step
        if (functionLikeDeclarationBaseAST->body == SyntaxKind::Block)
        {
            // process every statement
            auto block = functionLikeDeclarationBaseAST->body.as<ts::Block>();
            for (auto statement : block->statements)
            {
                nextStatements.push_back(statement);
            }
        }
        else if (functionLikeDeclarationBaseAST->body)
        {
            nextStatements.push_back(functionLikeDeclarationBaseAST->body);
        }

        // add next statements
        // add default return with empty
        nextStatements.push_back(
            nf.createReturnStatement(getYieldReturnObject(nf, location, nf.createIdentifier(S(UNDEFINED_NAME)), true)));

        // create next body
        auto nextBody = nf.createBlock(nextStatements, /*multiLine*/ false);

        // `function* g(): Generator<number>` (Iterator<T>, Iterable<T>, IterableIterator<T>): next() returns
        // `{ value: T; done: boolean }`, so what is yielded is given T as its type (`yield 1` a number, not the
        // s32 the literal is), as TypeScript types it; without it the yields' own type was the element's, and
        // `yield 1` could not be a Generator<number> ("can't assign '() => {value:s32, ...}'")
        TypeNode nextResultType = undefined;
        NodeArray<ParameterDeclaration> nextParameters;
        // (a yield is TNext's default where next() is given none, unless TNext says it may be undefined, #2752)
        auto sentName = [&](TypeNode sentType) {
            auto isUndefined = [](TypeNode type) { return type == SyntaxKind::UndefinedKeyword; };
            auto holdsUndefined = isUndefined(sentType)
                || (sentType == SyntaxKind::UnionType && llvm::any_of(sentType.as<UnionTypeNode>()->types, isUndefined));
            return holdsUndefined ? nf.createIdentifier(S(GENERATOR_SENT_OR_UNDEFINED_NAME)) : nf.createIdentifier(S(GENERATOR_SENT_NAME));
        };
        // what the yields whose value is used are given to, `const r: boolean = yield x` a boolean, else an `any`: none where none is used
        auto sentToYields = [&]() -> TypeNode {
            auto yields = 0;
            auto unused = 0;
            SmallVector<TypeNode> givenTo;
            // (a yield* too, not under -mm=own: what next() is given is handed on to its delegate, #1953)
            FilterVisitorSkipFuncsAST<YieldExpression> yieldsVisitor(SyntaxKind::YieldExpression, [&](auto yieldExpression) {
                yields += yieldExpression->asteriskToken && compileOptions.memoryModel == MemoryModelOwn ? 0 : 1;
            });
            yieldsVisitor.visit(functionLikeDeclarationBaseAST->body);
            auto isYield = [](Node node) {
                return node == SyntaxKind::YieldExpression && !node.as<YieldExpression>()->asteriskToken;
            };
            FilterVisitorSkipFuncsAST<ExpressionStatement> statementsVisitor(SyntaxKind::ExpressionStatement, [&](auto statement) {
                unused += isYield(statement->expression) ? 1 : 0;
            });
            statementsVisitor.visit(functionLikeDeclarationBaseAST->body);
            FilterVisitorSkipFuncsAST<VariableDeclaration> variablesVisitor(SyntaxKind::VariableDeclaration, [&](auto variable) {
                if (variable->type && variable->initializer && isYield(variable->initializer))
                {
                    givenTo.push_back(variable->type);
                }
            });
            variablesVisitor.visit(functionLikeDeclarationBaseAST->body);
            if (yields <= unused)
            {
                return undefined;
            }

            return givenTo.size() == 1 && yields - unused == 1 ? givenTo.front() : nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>();
        };
        // Generator<T, ...>: return(value: T) and throw(e) besides next() (generatorResumeMethods)
        TypeNode resumableYieldType = undefined;
        auto optionalReturnValue = false;
        if (auto declaredType = functionLikeDeclarationBaseAST->type;
            declaredType && declaredType == SyntaxKind::TypeReference && !hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword))
        {
            auto typeReference = declaredType.as<TypeReferenceNode>();
            if (typeReference->typeName == SyntaxKind::Identifier && typeReference->typeArguments.size() >= 1)
            {
                auto typeName = MLIRHelper::getName(typeReference->typeName.as<Identifier>());
                if (typeName == "Generator" || typeName == "Iterator" || typeName == "Iterable" ||
                    typeName == "IterableIterator")
                {
                    NodeArray<TypeElement> members;
                    members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("value")), undefined,
                                                                 typeReference->typeArguments.front()));
                    members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("done")), undefined,
                                                                 nf.createToken(SyntaxKind::BooleanKeyword).as<TypeNode>()));
                    nextResultType = nf.createTypeLiteralNode(members);

                    // (an Iterator, an Iterable too: a for...of left early calls its return(), of an optional value, #2106)
                    if (typeName == "Generator" || compileOptions.memoryModel != MemoryModelOwn)
                    {
                        resumableYieldType = typeReference->typeArguments.front();
                        optionalReturnValue = typeName != "Generator";
                    }

                    // Generator<T, TReturn, TNext>: next(value?: TNext), the value what the resumed `yield` is
                    if (typeName == "Generator" && typeReference->typeArguments.size() >= 3)
                    {
                        // (`Generator<K, number, void>`: next() is given nothing, #3007)
                        auto sentType = typeReference->typeArguments[2] == SyntaxKind::VoidKeyword
                            ? nf.createToken(SyntaxKind::UndefinedKeyword).as<TypeNode>() : TypeNode(typeReference->typeArguments[2]);
                        nextParameters.push_back(nf.createParameterDeclaration(
                            undefined, undefined, sentName(sentType), nf.createToken(SyntaxKind::QuestionToken), sentType));
                    }
                    // ...and of a `Generator<T>` whose yields' values are used: TNext is the library's default, an `any` (#3100)
                    else if (typeName == "Generator" && genContext && functionLikeDeclarationBaseAST->body && sentToYields())
                    {
                        auto generatorType = dyn_cast_or_null<mlir_ts::InterfaceType>(getType(declaredType, *genContext));
                        if (generatorType && isa_and_nonnull<mlir_ts::AnyType>(sentToIterator(generatorType)))
                        {
                            auto sentType = nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>();
                            nextParameters.push_back(nf.createParameterDeclaration(undefined, undefined, sentName(sentType),
                                                                                   nf.createToken(SyntaxKind::QuestionToken), sentType));
                        }
                    }
                }
                // a program's own iterator interface (`interface It<T> { next(): { value: T; done: boolean } }`,
                // `function* g(): It<number>`): next() returns what the interface's next() does, so `yield 1` is a
                // number there too (TSLANG 178; it was "can't assign '() => {value:s32, ...}'")
                else if (genContext)
                {
                    auto declared = getType(declaredType, *genContext);
                    if (auto interfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(declared))
                    {
                        auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                        if (interfaceInfo && interfaceInfo->findMethod(ITERATOR_NEXT))
                        {
                            Node nextName = nf.createStringLiteral(S(ITERATOR_NEXT));
                            auto nextType = nf.createIndexedAccessTypeNode(declaredType, nf.createLiteralTypeNode(nextName));
                            NodeArray<TypeNode> returnTypeArguments;
                            returnTypeArguments.push_back(nextType);
                            nextResultType =
                                nf.createTypeReferenceNode(nf.createIdentifier(S("ReturnType")), returnTypeArguments);
                        }
                    }
                }
            }
        }
        // ...and an async one (`async function* g(): AsyncGenerator<number> { yield 1; }`): next()'s
        // result typed by T, as above (TSLANG 166; it was "can't assign '() => {value:s32, ...}'")
        else if (auto declaredType = functionLikeDeclarationBaseAST->type;
                 declaredType && declaredType == SyntaxKind::TypeReference && hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword))
        {
            auto typeReference = declaredType.as<TypeReferenceNode>();
            if (typeReference->typeName == SyntaxKind::Identifier && typeReference->typeArguments.size() >= 1)
            {
                auto typeName = MLIRHelper::getName(typeReference->typeName.as<Identifier>());
                if (typeName == "AsyncGenerator" || typeName == "AsyncIterator" || typeName == "AsyncIterable" ||
                    typeName == "AsyncIterableIterator")
                {
                    // (a `for await` left early calls its return(), #2671; under -mm=own its close())
                    if (compileOptions.memoryModel != MemoryModelOwn)
                    {
                        resumableYieldType = typeReference->typeArguments.front();
                        optionalReturnValue = true;
                    }

                    NodeArray<TypeElement> members;
                    members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("value")), undefined,
                                                                 typeReference->typeArguments.front()));
                    members.push_back(nf.createPropertySignature(undefined, nf.createIdentifier(S("done")), undefined,
                                                                 nf.createToken(SyntaxKind::BooleanKeyword).as<TypeNode>()));
                    nextResultType = nf.createTypeLiteralNode(members);
                }
            }
        }

        // with no type written, next() takes what its yields are given to: `const r: boolean = yield x` a boolean, as
        // TypeScript types it, `const r = yield x` an any. A generator that uses the value of none takes nothing (#1757)
        else if (!functionLikeDeclarationBaseAST->type && functionLikeDeclarationBaseAST->body
                 && !hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword))
        {
            if (auto sentType = sentToYields())
            {
                nextParameters.push_back(nf.createParameterDeclaration(undefined, undefined, sentName(sentType),
                                                                       nf.createToken(SyntaxKind::QuestionToken), sentType));
            }
        }

        // create method next in object
        auto nextMethodDecl =
            nf.createMethodDeclaration(undefined, undefined, nf.createIdentifier(S(ITERATOR_NEXT)), undefined,
                                       undefined, nextParameters, nextResultType, nextBody);
        nextMethodDecl->internalFlags |= InternalFlags::VarsInObjectContext | InternalFlags::GeneratorNext;

        // copy location info, to fix issue with names of anonymous functions
        nextMethodDecl->pos = functionLikeDeclarationBaseAST->pos;
        nextMethodDecl->_end = functionLikeDeclarationBaseAST->_end;

        if (fixThisReference)
        {
            // an arrow's `this` is the method's too (lexical), not next()'s generator state (#1365)
            FilterVisitorSkipOwnThisAST<Node> visitor(SyntaxKind::ThisKeyword, [&](auto thisNode) {
                thisNode->internalFlags |= InternalFlags::ThisArgAlias;
            });

            for (auto it = begin(nextStatements) + ownStatementsCount; it != end(nextStatements); ++it)
            {
                visitor.visit(*it);
            }
        }

        generatorObjectProperties.push_back(nextMethodDecl);

        // -mm=own: return(value: T) keeps its value for the yield it resumes at, in an `any` - which a T that owns
        // memory and is not text (an object, an array) can't be read back out of as its owner ("a value that
        // borrows the result of '___unbox<...>' cannot be stored, returned or captured": no Generator<P> of objects
        // compiled). Such a generator has no return() and throw(): the interface's are optional, and it is given
        // up by being released.
        if (resumableYieldType && genContext && compileOptions.memoryModel == MemoryModelOwn)
        {
            auto yieldType = getType(resumableYieldType, *genContext);
            auto isText = [&](mlir::Type type) {
                return isa<mlir_ts::StringType>(mth.stripLiteralType(type));
            };
            auto unionType = yieldType ? dyn_cast<mlir_ts::UnionType>(yieldType) : mlir_ts::UnionType();
            auto ownsOnlyText = yieldType && (isText(yieldType) || (unionType && llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                                                  return isText(member) || !mth.ownsHeapMemory(location, member);
                                              })));
            if (yieldType && !mth.isGenericType(yieldType) && mth.ownsHeapMemory(location, yieldType) && !ownsOnlyText)
            {
                resumableYieldType = undefined;
            }
        }

        if (resumableYieldType)
        {
            addGeneratorResumeMethods(nf, functionLikeDeclarationBaseAST, resumableYieldType, generatorObjectProperties, optionalReturnValue);
        }
        // a generator with no type written has return() and throw() too, as JavaScript's (#1874: "Can't resolve property
        // 'return'"): with no try statement and no yield* in its body there is nothing to run on the way out, so either
        // finishes it where it is - `{ this.step = -1; return { value: value, done: true }; }`, `{ this.step = -1; throw e; }`.
        // (Not resumed through next(), which has no type written to be called by before its body is made.) The value is
        // an `any`: the yields' type is not known before then either. (Not under -mm=own: the result would hold the value the
        // caller lends, "a value that borrows 'value' cannot be stored, returned or captured")
        else if (!functionLikeDeclarationBaseAST->type && functionLikeDeclarationBaseAST->body
                 && compileOptions.memoryModel != MemoryModelOwn)
        {
            auto needsResume = false;
            FilterVisitorSkipFuncsAST<TryStatement> tryVisitor(SyntaxKind::TryStatement, [&](auto) { needsResume = true; });
            tryVisitor.visit(functionLikeDeclarationBaseAST->body);
            FilterVisitorSkipFuncsAST<YieldExpression> yieldStarVisitor(SyntaxKind::YieldExpression, [&](auto yieldExpression) {
                needsResume |= !!yieldExpression->asteriskToken;
            });
            yieldStarVisitor.visit(functionLikeDeclarationBaseAST->body);
            // a loop left at a yield in it closes what it iterates, another generator with a `finally` (#2106)
            FilterVisitorSkipFuncsAST<ForOfStatement> loopVisitor(SyntaxKind::ForOfStatement, [&](auto forOfStatement) {
                FilterVisitorSkipFuncsAST<YieldExpression> yieldInLoop(SyntaxKind::YieldExpression, [&](auto) { needsResume = true; });
                yieldInLoop.visit(forOfStatement->statement);
            });
            loopVisitor.visit(functionLikeDeclarationBaseAST->body);
            if (!needsResume)
            {
                addGeneratorFinishMethods(nf, functionLikeDeclarationBaseAST, generatorObjectProperties);
            }
            else
            {
                // a try statement or a yield* has something to run on the way out - a finally, the inner generator's
                // return() - so return() and throw() resume it at its yield, as a typed generator's do, with the value
                // an `any` (#1874, and a for...of left early calls return(), #1875)
                addGeneratorResumeMethods(nf, functionLikeDeclarationBaseAST, nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(),
                                          generatorObjectProperties);
            }
        }

        if (compileOptions.memoryModel == MemoryModelOwn && functionLikeDeclarationBaseAST->body)
        {
            addGeneratorCloseMethod(nf, functionLikeDeclarationBaseAST, generatorObjectProperties);
        }

        auto generatorObject = nf.createObjectLiteralExpression(generatorObjectProperties, false);
        // the generator object has mutable identity (`step` advanced by next());
        // it must be a reference type so aliases (params, closures, const bindings)
        // share state -- box it on the GC heap instead of the default value tuple
        generatorObject->internalFlags |= InternalFlags::BoxAsObject;

        // copy location info, to fix issue with names of anonymous functions
        generatorObject->pos = functionLikeDeclarationBaseAST->pos;
        generatorObject->_end = functionLikeDeclarationBaseAST->_end;

        // generator body
        NodeArray<Statement> generatorStatements;

        // TODO: this is hack, adding this as thisArg alias
        if (fixThisReference)
        {
            // TODO: this is temp hack, add this alias as thisArg, 
            NodeArray<VariableDeclaration> _thisArgDeclarations;
            auto _thisArg = nf.createIdentifier(S(THIS_ALIAS));
            auto _thisArgDeclaration = nf.createVariableDeclaration(_thisArg, undefined, undefined, nf.createToken(SyntaxKind::ThisKeyword));
            // a `this` parameter (`function* keys<T>(this: T[])`): the alias is the parameter's own
            // storage, so the generator captures the parameter, as it does any other - under
            // -mm=own its state borrows it (spec 19) rather than owning a copy of it
            if (thisIsParameter)
            {
                _thisArgDeclaration->internalFlags |= InternalFlags::ForceConstRef;
            }

            _thisArgDeclarations.push_back(_thisArgDeclaration);
            auto _thisArgList = nf.createVariableDeclarationList(_thisArgDeclarations, NodeFlags::Const);

            generatorStatements.push_back(nf.createVariableStatement(undefined, _thisArgList));
        }

        // step 1, add return object
        auto retStat = nf.createReturnStatement(generatorObject);
        generatorStatements.push_back(retStat);

        auto body = nf.createBlock(generatorStatements, /*multiLine*/ false);

        if (functionLikeDeclarationBaseAST == SyntaxKind::MethodDeclaration)
        {
            auto methodOp = nf.createMethodDeclaration(
                functionLikeDeclarationBaseAST->modifiers, undefined,
                functionLikeDeclarationBaseAST->name, undefined, functionLikeDeclarationBaseAST->typeParameters,
                functionLikeDeclarationBaseAST->parameters, functionLikeDeclarationBaseAST->type, body);

            // copy location info, to fix issue with names of anonymous functions
            methodOp->pos = functionLikeDeclarationBaseAST->pos;
            methodOp->_end = functionLikeDeclarationBaseAST->_end;

            // to ensure correct full name
            methodOp->parent = functionLikeDeclarationBaseAST->parent;

            // what the class gave the method (mlirGenClassMethodMember): exported, imported, public.
            // The wrapper is the method's function; without them a public generator method of an
            // exported class was private, and an importer calling it by name found no symbol.
            methodOp->internalFlags |= functionLikeDeclarationBaseAST->internalFlags &
                                       (InternalFlags::DllExport | InternalFlags::DllImport | InternalFlags::IsPublic);
            methodOp->internalFlags |= InternalFlags::GeneratorWrapper
                | (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::InModuleBlock);

            LLVM_DEBUG(printDebug(methodOp););

            return methodOp;
        }
        else
        {
            auto funcOp = nf.createFunctionDeclaration(
                functionLikeDeclarationBaseAST->modifiers, undefined,
                functionLikeDeclarationBaseAST->name, functionLikeDeclarationBaseAST->typeParameters,
                functionLikeDeclarationBaseAST->parameters, functionLikeDeclarationBaseAST->type, body);

            // copy location info, to fix issue with names of anonymous functions
            funcOp->pos = functionLikeDeclarationBaseAST->pos;
            funcOp->_end = functionLikeDeclarationBaseAST->_end;
            // (declared in a block of the module's code, it reads the block's variables, #2746)
            funcOp->internalFlags |= InternalFlags::GeneratorWrapper
                | (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::InModuleBlock);

            LLVM_DEBUG(printDebug(funcOp););

            return funcOp;
        }
    }

    std::tuple<mlir::LogicalResult, mlir_ts::FuncOp, std::string, bool> MLIRGenImpl::mlirGenFunctionGenerator(
        FunctionLikeDeclarationBase functionLikeDeclarationBaseAST, const GenContext &genContext)
    {
        auto location = loc(functionLikeDeclarationBaseAST);
        if (mlir::failed(checkKnownFieldsOfReturns(functionLikeDeclarationBaseAST, genContext)))
        {
            return {mlir::failure(), mlir_ts::FuncOp(), "", false};
        }

        // `new Seq(function* () { yield 1; })` of a parameter `() => Iterable<T>`: what it gives is said there, as for one
        // that says it itself (#3013)
        // (a literal's member is made once, and converted)
        auto givenInfo = InterfaceInfo::TypePtr();
        Node holder = functionLikeDeclarationBaseAST->parent;
        auto isMember = holder && (holder == SyntaxKind::PropertyAssignment || holder == SyntaxKind::ObjectLiteralExpression);
        for (auto given : {genContext.receiverFuncType, genContext.receiverType})
        {
            given = given ? mth.stripOptionalType(given) : given;
            auto givenResult = !givenInfo && !isMember && !functionLikeDeclarationBaseAST->type && given && mth.isAnyFunctionType(given)
                ? mth.getReturnTypeFromFuncRef(given) : mlir::Type();
            auto givenInterface = givenResult ? dyn_cast<mlir_ts::InterfaceType>(mth.stripOptionalType(givenResult)) : mlir_ts::InterfaceType();
            if (givenInterface && !mth.isGenericType(givenInterface))
            {
                givenInfo = getInterfaceInfoByFullName(givenInterface.getName().getValue());
            }
        }

        auto originName = givenInfo && givenInfo->originInterfaceType ? givenInfo->originInterfaceType.getName().getValue() : StringRef();
        if (llvm::is_contained({"Generator", "Iterator", "Iterable", "IterableIterator"}, originName) && !givenInfo->typeArgs.empty()
            && llvm::none_of(givenInfo->typeArgs, [&](mlir::Type typeArg) { return !typeArg || mth.isGenericType(typeArg); }))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            GenContext typedGenContext(genContext);
            NodeArray<TypeNode> typeArguments;
            for (auto [index, typeArg] : llvm::enumerate(givenInfo->typeArgs))
            {
                auto alias = ".GENERATOR_ARG" + std::to_string(index);
                typedGenContext.typeAliasMap.insert_or_assign(alias, typeArg);
                typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
            }

            // (not kept in the tree: a generic function's body is generated for other types too. Its names are from its
            // place, which is another than the one it was made for without a type, where a type parameter is inferred from it)
            functionLikeDeclarationBaseAST->pos = functionLikeDeclarationBaseAST->pos + 1;
            functionLikeDeclarationBaseAST->type = nf.createTypeReferenceNode(nf.createIdentifier(stows(originName.str())), typeArguments);
            auto restoreType = llvm::make_scope_exit([&] {
                functionLikeDeclarationBaseAST->type = undefined;
                functionLikeDeclarationBaseAST->pos = functionLikeDeclarationBaseAST->pos - 1;
            });
            auto typedDecl = buildGeneratorWrapperDeclaration(functionLikeDeclarationBaseAST, loc(functionLikeDeclarationBaseAST), &typedGenContext);
            return mlirGenFunctionLikeDeclaration(typedDecl, typedGenContext);
        }

        auto wrapperDecl = buildGeneratorWrapperDeclaration(functionLikeDeclarationBaseAST, location, &genContext);
        return mlirGenFunctionLikeDeclaration(wrapperDecl, genContext);
    }

    bool MLIRGenImpl::registerFunctionOp(FunctionPrototypeDOM::TypePtr funcProto, mlir_ts::FuncOp funcOp)
    {
        auto name = funcProto->getNameWithoutNamespace();
        if (!getFunctionMap().count(name))
        {
            getFunctionMap().insert({name, makeFunctionEntry(funcOp)});

            LLVM_DEBUG(llvm::dbgs() << "\n!! reg. func: " << name << " type:" << funcOp.getFunctionType() << " function name: " << funcProto->getName()
                                    << " num inputs:" << mlir::cast<mlir_ts::FunctionType>(funcOp.getFunctionType()).getNumInputs()
                                    << "\n";);

            return true;
        }

        // discovered again with another return type (a return value that could not be made the first time:
        // functionsWithUnresolvedReturn): a call of it reads the type it has now
        if (functionsWithUnresolvedReturnRediscovered.erase(funcProto->getName())
            // (or one known by its declared type before its body was discovered, mlirGenFunctionPrototype)
            || preRegisteredFunctions.erase(name))
        {
            getFunctionMap()[name] = makeFunctionEntry(funcOp);
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! re-reg. func: " << name << " type:" << funcOp.getFunctionType() << " function name: " << funcProto->getName()
                                << " num inputs:" << mlir::cast<mlir_ts::FunctionType>(funcOp.getFunctionType()).getNumInputs()
                                << "\n";);

        return false;
    }

    std::tuple<mlir::LogicalResult, mlir_ts::FuncOp, std::string, bool> MLIRGenImpl::mlirGenFunctionLikeDeclaration(
        FunctionLikeDeclarationBase functionLikeDeclarationBaseAST, const GenContext &genContext)
    {
        auto funcDeclGenContext = GenContext(genContext);

        auto instantiateSpecializedFunction = funcDeclGenContext.instantiateSpecializedFunction;
                
        // `xs.sort(by<Item, "n">("n"))` of `by = <T, K extends keyof T>(k: K) => (a: T, b: T) => ...`: what is asked for is
        // what the call returns, not the function called - it was made one that returns sort's number (#2206)
        if (instantiateSpecializedFunction && functionLikeDeclarationBaseAST->typeParameters.size() > 0
            && llvm::all_of(functionLikeDeclarationBaseAST->parameters, [](auto parameter) { return (bool)parameter->type || (bool)parameter->initializer; }))
        {
            funcDeclGenContext.clearReceiverTypes();
        }

        // A field of an object literal holds one function, not a generic one: `{ f: (a) => 0 }` and `{ f(a) {} }`
        // take an untyped parameter as `any`, as a global variable's function does. Made generic, they crashed
        // in getNameOfFunction or failed with "can't find type by name: TGenParam_a".
        auto parentKind = (SyntaxKind)functionLikeDeclarationBaseAST->parent;
        auto isObjectLiteralMember = parentKind == SyntaxKind::PropertyAssignment
            || parentKind == SyntaxKind::ObjectLiteralExpression;
        // ...nor is a constructor, which can't have type parameters: `constructor(public x, y)` takes `any`s
        // (made generic, its class failed with "can't find type by name: TGenParam_x")
        auto isConstructor = functionLikeDeclarationBaseAST == SyntaxKind::Constructor;
        // ...and its type parameters (`{ test: <T>(value: T): T => value }`, `{ m<T>(x: T) {} }`) are `any` - the
        // field holds one function ("can't find type by name: T")
        auto objectMemberTypeParamsAny = isObjectLiteralMember && !instantiateSpecializedFunction
            && bindTypeParamsToAny(functionLikeDeclarationBaseAST, funcDeclGenContext);

        auto isGenericFunction =
            (functionLikeDeclarationBaseAST->typeParameters.size() > 0 && !objectMemberTypeParamsAny)
            || !genContext.isGlobalVarReceiver && !isObjectLiteralMember && !isConstructor
                && isGenericParameters(functionLikeDeclarationBaseAST, genContext);
        if (isGenericFunction && !instantiateSpecializedFunction)
        {
            auto [result, name] = registerGenericFunctionLike(functionLikeDeclarationBaseAST, false, funcDeclGenContext);
            return {result, mlir_ts::FuncOp(), name, false};
        }

        // check if it is generator
        if (functionLikeDeclarationBaseAST->asteriskToken)
        {
            // this is generator, let's generate other function out of it
            return mlirGenFunctionGenerator(functionLikeDeclarationBaseAST, funcDeclGenContext);
        }

        // we need to clear instantiateSpecializedFunction otherwise nested generics will be 
        // instantiated as well by mistake
        funcDeclGenContext.instantiateSpecializedFunction = false;

        // do not process generic functions more then 1 time
        auto checkIfCreated = isGenericFunction && instantiateSpecializedFunction;
        if (checkIfCreated)
        {
            auto [fullFunctionName, functionName] = getNameOfFunction(functionLikeDeclarationBaseAST, funcDeclGenContext);

            auto funcEntry = lookupFunctionMap(functionName);
            if (funcEntry && lookupModuleSymbol(functionName)
                || lookupModuleSymbol(fullFunctionName))
            {
                // resolve a live op from the module instead of returning a cached handle;
                // the registered symbol is usually the full name
                auto funcOp = lookupModuleSymbol<mlir_ts::FuncOp>(functionName);
                if (!funcOp)
                {
                    funcOp = lookupModuleSymbol<mlir_ts::FuncOp>(fullFunctionName);
                }

                return {mlir::success(), funcOp, functionName, false};
            }
        }

        // go to root
        mlir::OpBuilder::InsertPoint savePoint;
        if (isGenericFunction)
        {
            savePoint = builder.saveInsertionPoint();
            builder.setInsertionPointToStart(theModule.getBody());
        }

        auto location = loc(functionLikeDeclarationBaseAST);

        auto [funcOp, funcProto, result, isGeneric] =
            mlirGenFunctionPrototype(functionLikeDeclarationBaseAST, funcDeclGenContext);
        if (mlir::failed(result))
        {
            // in case of ArrowFunction without params and receiver is generic function as well
            return {result, funcOp, "", false};
        }

        if (mlir::succeeded(result) && isGeneric)
        {
            auto [result, name] = registerGenericFunctionLike(functionLikeDeclarationBaseAST, true, funcDeclGenContext);
            return {result, funcOp, name, isGeneric};
        }

        // check decorator for class
        auto dynamicImport = false;
        StringRef dllFuncName = funcProto->getName();
        std::string dllLibraryName;
        iterateDecorators(functionLikeDeclarationBaseAST, genContext, [&](StringRef name, SmallVector<StringRef> args) {
            if (name == DLL_IMPORT && args.size() > 0)
            {
                dynamicImport = true;
                dllLibraryName = args.front().str();
            }

            if (name == DLL_NAME && args.size() > 0)
            {
                dllFuncName = args.front();
            }
        });

        if (dynamicImport)
        {
            // TODO: we do not need to register funcOp as we need to reference global variables
            auto result = mlirGenFunctionLikeDeclarationDynamicImport(
                location, funcOp, funcProto->getNameWithoutNamespace(), funcOp.getFunctionType(),
                dllFuncName, funcDeclGenContext, false, dllLibraryName);
            return {result, funcOp, funcProto->getName().str(), false};
        }

        auto funcGenContext = GenContext(funcDeclGenContext);
        funcGenContext.clearScopeVars();
        funcGenContext.funcOp = funcOp;
        int funcState = 1;
        funcGenContext.state = &funcState;
        funcGenContext.inModuleDiscoveryExpression = isInModuleDiscoveryExpression(functionLikeDeclarationBaseAST, genContext);
        // if funcGenContext.passResult is null and allocateVarsInContextThis is true, this type should contain fully
        // defined object with local variables as fields
        funcGenContext.allocateVarsInContextThis =
            (functionLikeDeclarationBaseAST->internalFlags & InternalFlags::VarsInObjectContext) ==
            InternalFlags::VarsInObjectContext;

        auto it = getCaptureVarsMap().find(funcProto->getName());
        if (it != getCaptureVarsMap().end())
        {
            funcGenContext.capturedVars = &it->getValue();

            LLVM_DEBUG(llvm::dbgs() << "\n!! func has captured vars: " << funcProto->getName() << "\n";);
        }
        else if (auto *held = capturesOfClassMember(functionLikeDeclarationBaseAST, genContext))
        {
            funcGenContext.capturedVars = held;
            funcGenContext.capturesInClass = true;
        }
        else
        {
            assert(funcGenContext.capturedVars == nullptr);
        }

        // A function of a block of the module's code was entered by the pass over the module's declarations,
        // without the captures found here (isModuleDiscoveryExpression): its entry is this one. Called with the
        // old one's type, `foo()` had no captures to pass and crashed.
        // (one in a function expression of the block is met by that one's dry run first, #2746)
        if ((functionLikeDeclarationBaseAST->internalFlags & InternalFlags::InModuleBlock) == InternalFlags::InModuleBlock
            && (!genContext.dummyRun || (genContext.funcOp && !genContext.inModuleDiscoveryExpression)))
        {
            getFunctionMap().erase(funcProto->getNameWithoutNamespace());
        }

        // register function to be able to call it if used in recursive call
        // (not an arrow or a function expression of a parameter's default value evaluated for its type: what it
        // captures there is not what it captures where it is made, and the type it had there was taken as the one
        // it has - `m(f = () => () => this)` returned the inner closure as a plain function, "losing this reference")
        auto evaluatedDefault = genContext.evaluatingParameterDefault
            && (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression);
        if (!evaluatedDefault)
        {
            // (entered by the pass over the module's declarations, which knows none of the block's variables: found again)
            if (genContext.dummyRun && isInModuleDiscoveryExpression(functionLikeDeclarationBaseAST, genContext))
            {
                functionsOfModuleDiscovery.insert(funcProto->getName());
            }
            else
            {
                functionsOfModuleDiscovery.erase(funcProto->getName());
            }

            registerFunctionOp(funcProto, funcOp);
        }

        // generate body
        auto resultFromBody = mlir::failure();
        {
            MLIRNamespaceGuard nsGuard(currentNamespace);
            // a class's static constructor runs its static fields' initializers, whose types were found outside it: what
            // they make is named as it was then (`static B = class { m() {} }` made a second class, `.f_C.static_constructor`'s,
            // and the field's type named the first, whose methods were never made, #1923)
            if (!funcProto->getNameWithoutNamespace().ends_with(STATIC_CONSTRUCTOR_NAME))
            {
                registerNamespace(funcProto->getNameWithoutNamespace(), true);
            }

            SymbolTableScopeT varScope(symbolTable);
            // The module's discovery pass needs only the prototype of a function a dry run can teach nothing
            // (discoveryTeachesNothing): its body is generated by the real pass (cheap dry runs 1a-ii)
            if (funcGenContext.moduleDiscovery
                && discoveryTeachesNothing(functionLikeDeclarationBaseAST, funcProto, funcDeclGenContext))
            {
                resultFromBody = mlir::success();
            }
            // ...and an arrow in one the pass over the module's code met: its type is not kept (isModuleDiscoveryExpression), so
            // it has just been found by a dry run of this body, in this same pass. Made once more here, what is in it was made
            // twice at each level, `run(() => { run(() => { ... }) })` 2^n times (#2943). So is one given to a generic in a dry run
            else if ((genContext.inModuleDiscoveryExpression
                      || (arrowsOfCall && functionLikeDeclarationBaseAST->typeParameters.size() == 0 && genContext.funcOp))
                     && genContext.dummyRun && genContext.allowPartialResolve
                     && (functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction
                         || functionLikeDeclarationBaseAST == SyntaxKind::FunctionExpression)
                     && funcProto->getDiscovered() && !functionsWithUnresolvedReturn.contains(funcProto->getName())
                     && !hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::AsyncKeyword))
            {
                resultFromBody = mlir::success();
            }
            else
            {
                if (funcGenContext.moduleDiscovery)
                {
                    stats.discoveryBodies++;
                }

                resultFromBody = mlirGenFunctionBody(
                    functionLikeDeclarationBaseAST, funcProto->getNameWithoutNamespace(), funcOp, funcProto, funcGenContext);
            }
        }

        if (mlir::failed(resultFromBody))
        {
            return {mlir::failure(), funcOp, "", false};
        }

        // set visibility index
        auto isPublic = 
            getExportModifier(functionLikeDeclarationBaseAST)
            /* we need to forcebly set to Public to prevent SymbolDCEPass to remove unused name */
            || hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::ExportKeyword);

        // force public
        isPublic |= 
            ((functionLikeDeclarationBaseAST->internalFlags & InternalFlags::DllExport) == InternalFlags::DllExport)
            || ((functionLikeDeclarationBaseAST->internalFlags & InternalFlags::IsPublic) == InternalFlags::IsPublic)
            || funcProto->getName() == MAIN_ENTRY_NAME
            // @dllname/@linkname: the function defines a symbol that something else binds by that
            // name - a `declare` in this module, or another object. Private, SymbolDCE may erase it
            // before TypeScriptToLLVMLoweringPass gives it the name (--opt inlines its callers
            // first), and the declaration then binds nothing.
            || funcOp->hasAttr(DLL_NAME);

        // if explicit public/protected - set public visibility
        if (hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::PublicKeyword) 
            || hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::ProtectedKeyword)) 
        {
            isPublic = true;
        }

        // if explicit private - do not set public visibility
        if (hasModifier(functionLikeDeclarationBaseAST, SyntaxKind::PrivateKeyword)) 
        {
            isPublic = false;
        }

        if (isPublic && !funcProto->getNoBody() && !declarationMode)
        {
            funcOp.setPublic();
        }
        else
        {
            funcOp.setPrivate();
        }

        if (!funcDeclGenContext.dummyRun)
        {
            pushFunction(funcOp);
        }

        if (isGenericFunction)
        {
            builder.restoreInsertionPoint(savePoint);
        }
        else
        {
            builder.setInsertionPointAfter(funcOp);
        }

        return {mlir::success(), funcOp, funcProto->getName().str(), false};
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionLikeDeclarationDynamicImport(mlir::Location location, mlir_ts::FuncOp declared,
        StringRef funcName, mlir_ts::FunctionType functionType, StringRef dllFuncName, const GenContext &genContext, bool isFullNamespaceName,
        StringRef libraryName)
    {
        VariableClass functionClass(VariableType::Var);
        functionClass.importedFunction = true;
        registerVariable(location, funcName, isFullNamespaceName, functionClass,
            [&](mlir::Location location, const GenContext &context) -> TypeValueInitType {
                // `@dllimport("name.dll")`: the library is loaded before its function is looked up; nothing else
                // loads it, and a program found only the functions of the libraries loaded already (#2484).
                // "." is a library loaded by its import (mlirGenImportSharedLib)
                if (!libraryName.empty() && libraryName != ".")
                {
                    auto libraryNameValue = V(mlirGenStringValue(location, libraryName.str(), true));
                    builder.create<mlir_ts::LoadLibraryPermanentlyOp>(location, mth.getI32Type(), libraryNameValue, /*native=*/true);
                }

                // add command to load reference fron DLL
                auto fullName = V(mlirGenStringValue(location, dllFuncName.str(), true));
                auto referenceToFuncOpaque = builder.create<mlir_ts::SearchForAddressOfSymbolOp>(location, getOpaqueType(), fullName);
                auto result = cast(location, functionType, referenceToFuncOpaque, genContext);
                auto referenceToFunc = V(result);
                return {referenceToFunc.getType(), referenceToFunc, TypeProvided::No};
            },
            genContext);

        // what the declaration says (`@keeps`, `@borrows`) goes with the global its calls go
        // through, which is all -mm=own sees of the function
        if (declared && !genContext.dummyRun)
        {
            auto globalName = isFullNamespaceName ? funcName.str() : getFullNamespaceName(funcName).str();
            if (auto globalOp = lookupModuleSymbol<mlir_ts::GlobalOp>(globalName))
            {
                for (auto *name : {OWN_DECLARED_KEEPS_ATTR_NAME, OWN_DECLARED_BORROWS_ATTR_NAME, OWN_DECLARED_LENDS_ATTR_NAME,
                                   OWN_DECLARED_RECORD_ATTR_NAME, OWN_DECLARED_RETURNS_THIS_ATTR_NAME, OWN_IMPLIED_LENDS_ATTR_NAME,
                                   OWN_DECLARED_IMMORTALIZES_ATTR_NAME, OWN_DECLARED_PARAM_NAMES_ATTR_NAME})
                {
                    if (auto attr = declared->getAttr(name))
                    {
                        globalOp->setAttr(name, attr);
                    }
                }

                if (declared->hasAttr(STDCALL_ATTR_NAME) && compileOptions.targetInfo.stdcallDecoratesCxxThrow)
                {
                    stdcallDynamicImports[globalName] = dllFuncName.str();
                }
            }
        }

        return mlir::success();
    }    

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionEntry(mlir::Location location, FunctionPrototypeDOM::TypePtr funcProto,
                                             const GenContext &genContext)
    {
        return mlirGenFunctionEntry(location, funcProto->getReturnType(), genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionEntry(mlir::Location location, mlir::Type retType, const GenContext &genContext)
    {
        // a function that returns `never` has no value to return either: it does not come back
        auto hasReturn = retType && !isa<mlir_ts::VoidType, mlir_ts::NeverType>(retType);
        if (hasReturn)
        {
            auto entryOp = builder.create<mlir_ts::EntryOp>(location, mlir_ts::RefType::get(retType));
            auto varDecl = std::make_shared<VariableDeclarationDOM>(RETURN_VARIABLE_NAME, retType, location);
            varDecl->setReadWriteAccess();
            DECLARE(varDecl, entryOp.getReference());
        }
        else
        {
            builder.create<mlir_ts::EntryOp>(location, mlir::Type());
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionExit(mlir::Location location, const GenContext &genContext)
    {
        mlir_ts::FuncOp contextFuncOp = genContext.funcOp;
        auto callableResult = contextFuncOp.getCallableResults();
        auto retType = callableResult.size() > 0 ? callableResult.front() : mlir::Type();
        // a function that returns `never` has no value to return either: it does not come back
        auto hasReturn = retType && !isa<mlir_ts::VoidType, mlir_ts::NeverType>(retType);
        if (hasReturn)
        {
            auto retVarInfo = symbolTable.lookup(RETURN_VARIABLE_NAME);
            if (!retVarInfo.second)
            {
                if (genContext.allowPartialResolve)
                {
                    return mlir::success();
                }

                emitError(location) << TSLANG_CODE(20521) << "can't find return variable";
                return mlir::failure();
            }

            builder.create<mlir_ts::ExitOp>(location, retVarInfo.first);
        }
        else
        {
            builder.create<mlir_ts::ExitOp>(location, mlir::Value());
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionCapturedParam(mlir::Location location, int &firstIndex,
                                                     FunctionPrototypeDOM::TypePtr funcProto,
                                                     mlir::Block::BlockArgListType arguments,
                                                     const GenContext &genContext)
    {
        if (genContext.capturedVars == nullptr)
        {
            return mlir::success();
        }

        auto isObjectType = genContext.thisType != nullptr && isa<mlir_ts::ObjectType>(genContext.thisType);
        if (isObjectType || genContext.capturesInClass)
        {
            return mlir::success();
        }

        auto capturedParam = arguments[firstIndex++];
        auto capturedRefType = capturedParam.getType();

        auto capturedParamVar = std::make_shared<VariableDeclarationDOM>(CAPTURED_NAME, capturedRefType, location);

        DECLARE(capturedParamVar, capturedParam);

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionCapturedParamIfObject(mlir::Location location, int &firstIndex,
                                                             FunctionPrototypeDOM::TypePtr funcProto,
                                                             mlir::Block::BlockArgListType arguments,
                                                             const GenContext &genContext)
    {
        if (genContext.capturedVars == nullptr)
        {
            return mlir::success();
        }

        auto isObjectType = genContext.thisType != nullptr && isa<mlir_ts::ObjectType>(genContext.thisType);
        if (isObjectType || (genContext.capturesInClass && compileOptions.memoryModel != MemoryModelOwn))
        {

            auto thisVal = resolveIdentifier(location, THIS_NAME, genContext);

            LLVM_DEBUG(llvm::dbgs() << "\n!! this value: " << thisVal << "\n";);

            auto capturedNameResult =
                mlirGenPropertyAccessExpression(location, thisVal, MLIRHelper::TupleFieldName(CAPTURED_NAME, builder.getContext()), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(capturedNameResult)

            mlir::Value propValue = V(capturedNameResult);

            LLVM_DEBUG(llvm::dbgs() << "\n!! this->.captured value: " << propValue << "\n";);

            assert(propValue);

            // captured is in this->".captured"
            auto capturedParamVar = std::make_shared<VariableDeclarationDOM>(CAPTURED_NAME, propValue.getType(), location);
            DECLARE(capturedParamVar, propValue);
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionParams(int firstIndex, FunctionPrototypeDOM::TypePtr funcProto,
                                              mlir::Block::BlockArgListType arguments, const GenContext &genContext)
    {
        // the function was made from another signature of the same name (an overload) with fewer
        // parameters than this body has
        if (firstIndex + funcProto->getParams().size() > arguments.size())
        {
            auto &firstExtraParam = funcProto->getParams()[std::max(0, (int)arguments.size() - firstIndex)];
            emitError(firstExtraParam->getLoc()) << TSLANG_CODE(20522) << "function '" << funcProto->getName()
                                           << "' has more parameters than another declaration of the same name";
            return mlir::failure();
        }

        for (auto [paramIndex, param] : enumerate(funcProto->getParams()))
        {
            auto index = firstIndex + (int)paramIndex;
            mlir::Value paramValue;

            // process init expression
            // we need reset scope for location as location of funcProto was created before correct scope
            auto location = locFuseWithScope(stripMetadata(param->getLoc()));

            LLVM_DEBUG(llvm::dbgs() << "Location for Param: " << location << "\n");

            // `this` of a @value class's constructor is the slot `new` made for the value: the
            // variable `this` lives in it, so `this.a = a` writes the value's field and `this.m()` sees
            // the fields stored so far; read whole (`f(this)`, `const c = this`) it is an error
            // (checkValueConstructorThisUses)
            if (param->getName() == THIS_NAME && index == firstIndex)
            {
                auto refType = dyn_cast<mlir_ts::RefType>(param->getType());
                if (refType && getValueClassInfo(refType.getElementType()))
                {
                    auto thisDecl = std::make_shared<VariableDeclarationDOM>(THIS_NAME, refType.getElementType(), location);
                    thisDecl->setReadWriteAccess();
                    DECLARE(thisDecl, arguments[index]);
                    continue;
                }
            }

            // `x: never` holds no value to keep: the name is the argument itself, as a `const`'s is its value
            if (isa<mlir_ts::NeverType>(param->getType()) && !param->hasInitValue() && !param->getIsOptional())
            {
                DECLARE(param, arguments[index]);
                continue;
            }

            // alloc all args
            // process optional parameters
            if (param->hasInitValue())
            {
                auto result = processOptionalParam(location, index, param->getType(), arguments[index], param->getInitValue(), genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                paramValue = V(result);
            }
            else if (param->getIsOptional() && !isa<mlir_ts::OptionalType>(param->getType()))
            {
                auto optType = getOptionalType(param->getType());
                param->setType(optType);
                paramValue = builder.create<mlir_ts::ParamOp>(location, mlir_ts::RefType::get(optType),
                        arguments[index], builder.getBoolAttr(false), builder.getIndexAttr(index + 1));
            }
            else
            {
                paramValue = builder.create<mlir_ts::ParamOp>(location, mlir_ts::RefType::get(param->getType()),
                        arguments[index], builder.getBoolAttr(false), builder.getIndexAttr(index + 1));
            }

            // a method's `this` written as another type (`doSomething(this: Example)`, USER RULING on #1469): the
            // body's `this` is that type - the receiver cast to it when its class converts to it; otherwise no
            // value is read, as no call on an instance is made (checkWrittenThisOfMethodCall)
            if (paramValue && param->getName() == THIS_NAME && index == firstIndex)
            {
                if (auto writtenThisType = std::static_pointer_cast<FunctionParamDOM>(param)->getWrittenThisType())
                {
                    mlir::Value thisValue;
                    if (classConvertsToWrittenThis(param->getType(), writtenThisType))
                    {
                        auto receiver = builder.create<mlir_ts::LoadOp>(location, param->getType(), paramValue);
                        CAST(thisValue, location, writtenThisType, receiver, genContext);
                    }
                    else
                    {
                        thisValue = builder.create<mlir_ts::UndefOp>(location, writtenThisType);
                    }

                    auto thisDecl = std::make_shared<VariableDeclarationDOM>(THIS_NAME, writtenThisType, location);
                    thisDecl->setCaptureByValue();
                    DECLARE(thisDecl, thisValue);
                    continue;
                }
            }

            if (paramValue)
            {
                // redefine variable
                param->setReadWriteAccess();
                // `this` of a @value class's method is the value, which nothing assigns: a closure
                // takes a copy of it, not its cell (so a `ref` named `this` in a capture is the
                // constructor's slot alone). So does `this` of any class's member: the copy is the
                // same object, with no cell for it (own spec 70: a field's closure over `this`
                // borrows the object, which a cell moved into the box could not)
                if (param->getName() == THIS_NAME && index == firstIndex &&
                    (getValueClassInfo(param->getType()) || isa<mlir_ts::ClassType>(param->getType())))
                {
                    param->setCaptureByValue();
                }

                DECLARE(param, paramValue);

                // before the parameters after it, whose default values may read them
                if (genContext.capturesInClass && param->getName() == THIS_NAME && index == firstIndex
                    && (failed(mlirGenFunctionCapturedParamIfObject(location, firstIndex, funcProto, arguments, genContext))
                        || failed(mlirGenFunctionCaptures(location, funcProto, genContext))))
                {
                    return mlir::failure();
                }
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionParams(mlir::Location location, int firstIndex, mlir::Block::BlockArgListType arguments, const GenContext &genContext)
    {
        for (auto index = firstIndex; index < arguments.size(); index++)
        {
            std::string paramName("p");
            paramName += std::to_string(index - firstIndex);
            
            auto paramDecl = std::make_shared<VariableDeclarationDOM>(paramName, arguments[index].getType(), location);
            DECLARE(paramDecl, arguments[index]);
        }

        return mlir::success();
    }

    // Whether an instance of `classType` is what a method's written `this:` names (USER RULING on #1469): the class
    // itself or a base of it, or an interface it or a base implements.
    bool MLIRGenImpl::classConvertsToWrittenThis(mlir::Type classType, mlir::Type writtenThisType)
    {
        auto ownClass = dyn_cast<mlir_ts::ClassType>(classType);
        if (!ownClass)
        {
            return false;
        }

        std::function<bool(InterfaceInfo::TypePtr)> interfaceIs = [&](InterfaceInfo::TypePtr interfaceInfo) {
            if (!interfaceInfo)
            {
                return false;
            }

            if (interfaceInfo->interfaceType == writtenThisType)
            {
                return true;
            }

            return llvm::any_of(interfaceInfo->extends,
                                [&](auto &extended) { return interfaceIs(std::get<1>(extended)); });
        };

        for (auto classInfo = getClassInfoByFullName(ownClass.getName().getValue()); classInfo;
             classInfo = classInfo->baseClasses.empty() ? ClassInfo::TypePtr() : classInfo->baseClasses.front())
        {
            if (classInfo->classType == writtenThisType)
            {
                return true;
            }

            if (llvm::any_of(classInfo->implements, [&](auto &implement) { return interfaceIs(implement.interface); }))
            {
                return true;
            }
        }

        return false;
    }

    // A call on an instance of a method whose written `this:` its class does not convert to (`new Weird().doSomething()`
    // for `doSomething(this: Example)`): refused, as tsc's TS2684 - the body reads `this` as an Example the instance is
    // not (USER RULING on #1469).
    mlir::LogicalResult MLIRGenImpl::checkWrittenThisOfMethodCall(mlir::Location location, StringRef methodFuncName,
                                                                  mlir::Type receiverType)
    {
        auto found = writtenThisOfMethods.find(methodFuncName);
        if (found == writtenThisOfMethods.end() || classConvertsToWrittenThis(receiverType, found->getValue()))
        {
            return mlir::success();
        }

        emitError(location) << TSLANG_CODE(20523) << "The 'this' context of type '" << to_print(receiverType)
                            << "' is not assignable to method's 'this' of type '" << to_print(found->getValue()) << "'";
        return mlir::failure();
    }

    // The names a function body assigns: `x = ...` and every compound assignment, the targets of a destructuring
    // assignment, and the variable of `for (x of ...)` / `for (x in ...)`. Nested functions are walked as well, and
    // a destructuring target counts every name in it: naming one too many costs a retain and a release, missing
    // one leaves a parameter pointing at freed memory. `lengthNames`, when given, collects the names whose
    // `.length` is assigned (`this` for `this.length = n`): resizing a string makes a new one (spec 22.3), so for a
    // string that is an assignment too.
    static void collectAssignedNames(ts::Node body, llvm::StringSet<> &names, llvm::StringSet<> *lengthNames = nullptr)
    {
        auto addTargets = [&](ts::Node target) {
            while (target == SyntaxKind::ParenthesizedExpression)
            {
                target = target.as<ts::ParenthesizedExpression>()->expression;
            }

            if (target == SyntaxKind::Identifier)
            {
                names.insert(MLIRHelper::getName(target.as<ts::Identifier>()));
            }
            else if (target == SyntaxKind::ArrayLiteralExpression || target == SyntaxKind::ObjectLiteralExpression)
            {
                ts::VisitorAST targetNames([&](ts::Node node) {
                    if (node == SyntaxKind::Identifier)
                    {
                        names.insert(MLIRHelper::getName(node.as<ts::Identifier>()));
                    }
                });
                targetNames.visit(target);
            }
        };

        ts::VisitorAST visitor([&](ts::Node node) {
            if (node == SyntaxKind::BinaryExpression)
            {
                auto binaryExpression = node.as<ts::BinaryExpression>();
                if (ts::isAssignmentOperator(binaryExpression->operatorToken))
                {
                    addTargets(binaryExpression->left);

                    auto left = binaryExpression->left;
                    if (lengthNames && left == SyntaxKind::PropertyAccessExpression)
                    {
                        auto propertyAccess = left.as<ts::PropertyAccessExpression>();
                        auto object = propertyAccess->expression;
                        if (propertyAccess->name == SyntaxKind::Identifier &&
                            MLIRHelper::getName(propertyAccess->name.as<ts::Identifier>()) == LENGTH_FIELD_NAME)
                        {
                            if (object == SyntaxKind::Identifier)
                            {
                                lengthNames->insert(MLIRHelper::getName(object.as<ts::Identifier>()));
                            }
                            else if (object == SyntaxKind::ThisKeyword)
                            {
                                lengthNames->insert(THIS_NAME);
                            }
                        }
                    }
                }
            }
            else if (node == SyntaxKind::PrefixUnaryExpression || node == SyntaxKind::PostfixUnaryExpression)
            {
                auto opCode = node == SyntaxKind::PrefixUnaryExpression
                                  ? node.as<ts::PrefixUnaryExpression>()->_operator
                                  : node.as<ts::PostfixUnaryExpression>()->_operator;
                if (opCode == SyntaxKind::PlusPlusToken || opCode == SyntaxKind::MinusMinusToken)
                {
                    if (node == SyntaxKind::PrefixUnaryExpression)
                    {
                        addTargets(node.as<ts::PrefixUnaryExpression>()->operand);
                    }
                    else
                    {
                        addTargets(node.as<ts::PostfixUnaryExpression>()->operand);
                    }
                }
            }
            else if (node == SyntaxKind::ForOfStatement)
            {
                auto initializer = node.as<ts::ForOfStatement>()->initializer;
                if (initializer != SyntaxKind::VariableDeclarationList)
                {
                    addTargets(initializer);
                }
            }
            else if (node == SyntaxKind::ForInStatement)
            {
                auto initializer = node.as<ts::ForInStatement>()->initializer;
                if (initializer != SyntaxKind::VariableDeclarationList)
                {
                    addTargets(initializer);
                }
            }
        });
        visitor.visit(body);
    }

    // collectAssignedNames once per body: each pass, and each of a generic's instances, asks again (cheap dry runs 1b)
    void MLIRGenImpl::assignedNamesOf(Node body, llvm::StringSet<> &names, llvm::StringSet<> *lengthNames)
    {
        if (!body)
        {
            return;
        }

        auto &cached = assignedNamesCache[static_cast<const void *>(body.operator->())];
        if (!cached.second)
        {
            cached.first = body;
            cached.second = std::make_shared<AssignedNames>();
            collectAssignedNames(body, cached.second->names, &cached.second->lengthNames);
        }

        for (auto &name : cached.second->names)
        {
            names.insert(name.getKey());
        }

        if (lengthNames)
        {
            for (auto &name : cached.second->lengthNames)
            {
                lengthNames->insert(name.getKey());
            }
        }
    }

    // Every name a function nested in this body mentions: what a closure there may capture. A name too many only
    // keeps a parameter as it was.
    static void collectNestedFunctionNames(ts::Node body, llvm::StringSet<> &names)
    {
        ts::VisitorAST visitor([&](ts::Node node) {
            if (node == SyntaxKind::ArrowFunction || node == SyntaxKind::FunctionExpression ||
                node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::MethodDeclaration ||
                node == SyntaxKind::GetAccessor || node == SyntaxKind::SetAccessor || node == SyntaxKind::Constructor)
            {
                ts::VisitorAST nested([&](ts::Node inner) {
                    if (inner == SyntaxKind::Identifier)
                    {
                        names.insert(MLIRHelper::getName(inner.as<ts::Identifier>()));
                    }
                });
                nested.visit(node);
            }
        });
        visitor.visit(body);
    }

    // -mm=rc: a parameter is borrowed - the caller owns its value (takeOwnershipOfLocal), so its slot neither
    // retains nor releases. One the body assigns holds values the frame made, though: `x = new B(1)` stored the
    // instance with no reference of its own, the block it was made in released it, and `x` pointed at freed
    // memory - in a loop, the condition read it on the next iteration (#512). A parameter the body assigns is
    // copied into a local of the same name, which owns what it holds as any local does: a reference taken on the
    // caller's value here, handed over by each assignment, given back at the function's exit.
    //
    // -mm=own: a string parameter the body assigns - `s = s + t`, or `this.length = n`, which resizes into a new
    // string - starts a local of its own the same way, which own makes from a copy of the caller's string (spec
    // 22.3) and which then owns each string assigned to it. Left as the parameter's slot, what was assigned to it
    // had no owner: it leaked, and `return s` gave back a copy of it - read up to its first NUL, so the default
    // library's `"".clone().resize(n)` returned a string of one byte that its caller wrote n into.
    //
    // -mm=own: a Shared<T> parameter the body assigns is copied too. Own steps aside for Shared handles - their
    // counts are rc's - so it accepts the assignment, and the slot held a handle that only borrowed the new
    // value: assigned in a loop, the handle was released at the end of the loop body and a later `p.value` read
    // freed memory.
    //
    // -mm=own: any other parameter the body assigns - an object, an array - starts a local as well. The local
    // owns what it holds, so the caller's value has to become its own: the function keeps the parameter, as one
    // that stores it in a field does, and its callers give the argument up (the ownership passes' kept
    // parameters; '@keeps' says it for a function another module may call). A caller that reads the argument
    // after the call is told it was moved. A parameter left without a local own still refuses to assign
    // (OwnershipInferencePass): one with a binding pattern, and one a nested function mentions - a closure's
    // cell borrows the caller's value, and the error for that names the capture. A collector needs none of this.
    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionOwnAssignedParams(mlir::Location location,
                                                                      FunctionLikeDeclarationBase functionLikeDeclarationBaseAST,
                                                                      FunctionPrototypeDOM::TypePtr funcProto,
                                                                      const GenContext &genContext)
    {
        auto own = compileOptions.memoryModel == MemoryModelOwn;
        if (!compileOptions.isRefCounted() && !own)
        {
            return mlir::success();
        }

        llvm::StringSet<> assignedNames;
        llvm::StringSet<> lengthNames;
        llvm::StringSet<> nestedNames;
        auto scanned = false;
        for (const auto &param : funcProto->getParams())
        {
            if (param->getBindingPattern() || !mth.ownsHeapMemory(location, param->getType()))
            {
                continue;
            }

            if (!scanned)
            {
                assignedNamesOf(functionLikeDeclarationBaseAST->body, assignedNames, own ? &lengthNames : nullptr);
                if (own)
                {
                    collectNestedFunctionNames(functionLikeDeclarationBaseAST->body, nestedNames);
                }

                scanned = true;
            }

            // own: a string or a Shared<T> handle is a copy whoever captures it; any other parameter a closure may
            // capture stays the caller's
            if (own && !mlir::isa<mlir_ts::StringType, mlir_ts::SharedType>(param->getType()) &&
                nestedNames.contains(param->getName()))
            {
                continue;
            }

            // `p.length = n` makes a new value only of a string: an array is resized where it is
            if (!assignedNames.contains(param->getName()) &&
                !(lengthNames.contains(param->getName()) && mlir::isa<mlir_ts::StringType>(param->getType())))
            {
                continue;
            }

            auto paramValue = resolveIdentifier(location, param->getName(), genContext);
            if (!paramValue)
            {
                return mlir::failure();
            }

            auto paramType = param->getType();
            if (!registerVariable(
                    location, param->getName(), false, VariableType::Let,
                    [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                        return {paramType, paramValue, TypeProvided::Yes};
                    },
                    genContext))
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionParamsBindings(int firstIndex, FunctionPrototypeDOM::TypePtr funcProto,
                                                      mlir::Block::BlockArgListType arguments,
                                                      const GenContext &genContext)
    {
        for (const auto &param : funcProto->getParams())
        {
            if (auto bindingPattern = param->getBindingPattern())
            {
                auto location = loc(bindingPattern);
                auto val = resolveIdentifier(location, param->getName(), genContext);
                assert(val);
                auto initFunc = [&](mlir::Location, const GenContext &) { return std::make_tuple(val.getType(), val, TypeProvided::No); };

                GenContext bindingGenContext(genContext);
                bindingGenContext.bindingParamPatterns = true;
                // -mm=rc: a name a destructured parameter binds owns what it reads, as a local does: it borrowed the
                // argument's element or field, which the callee may give a new value (`([o]: N[]) => { arr[0] =
                // mk(i); o.x }`, `arr` the array given) - the store freed the block `o` read. Listed with the
                // parameters' storage when the prologue is done (mlirGenFunctionBody), given back at exit.
                SmallVector<mlir::Value> bindingOwned;
                if (compileOptions.memoryModel == MemoryModelRC && !bindingGenContext.ownedVars)
                {
                    bindingGenContext.ownedVars = &bindingOwned;
                }
                if (bindingPattern == SyntaxKind::ArrayBindingPattern)
                {
                    auto arrayBindingPattern = bindingPattern.as<ArrayBindingPattern>();
                    if (mlir::failed(processDeclarationArrayBindingPattern(location, arrayBindingPattern, VariableType::Let,
                                                               initFunc, bindingGenContext)))
                    {
                        return mlir::failure();
                    }
                }
                else if (bindingPattern == SyntaxKind::ObjectBindingPattern)
                {
                    auto objectBindingPattern = bindingPattern.as<ObjectBindingPattern>();
                    if (mlir::failed(processDeclarationObjectBindingPattern(location, objectBindingPattern, VariableType::Let,
                                                                initFunc, bindingGenContext)))
                    {
                        return mlir::failure();
                    }
                }
            }
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionCaptures(mlir::Location location, FunctionPrototypeDOM::TypePtr funcProto, const GenContext &genContext)
    {
        if (genContext.capturedVars == nullptr)
        {
            return mlir::success();
        }

        auto capturedVars = *genContext.capturedVars;

        NodeFactory nf(NodeFactoryFlags::None);

        // create variables
        for (auto &capturedVar : capturedVars)
        {
            auto varItem = capturedVar.getValue();
            auto variableInfo = varItem;
            auto name = variableInfo->getName();
            // (a class's under -mm=own: a field of the instance each)
            if (genContext.capturesInClass && compileOptions.memoryModel == MemoryModelOwn)
            {
                auto field = mlirGen(nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword),
                                                                       nf.createIdentifier(stows(ownCaptureField(name))))
                                         .as<Expression>(),
                                     genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(field)
                auto heldParam = std::make_shared<VariableDeclarationDOM>(name, variableInfo->getType(), variableInfo->getLoc());
                DECLARE(heldParam, V(field));
                continue;
            }

            // (a generator's variable captured by reference is named `<variable>.gen` in the box:
            // MLIRCodeLogic::CaptureTypeStorage)
            auto borrowsGeneratorField = variableInfo->getGeneratorField() && variableInfo->getCaptureByReference();

            // load this.<var name>
            auto _captured = nf.createIdentifier(stows(CAPTURED_NAME));
            auto _name = nf.createIdentifier(
                stows(borrowsGeneratorField ? std::string(name) + GENERATOR_FIELD_CAPTURE_SUFFIX : std::string(name)));
            auto _captured_name = nf.createPropertyAccessExpression(_captured, _name);
            auto result = mlirGen(_captured_name, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto capturedVarValue = V(result);

            auto capturedParam =
                std::make_shared<VariableDeclarationDOM>(name, variableInfo->getType(), variableInfo->getLoc());
            capturedParam->rejectedPromise = variableInfo->rejectedPromise;
            capturedParam->holdsTypeOf = variableInfo->holdsTypeOf;
            capturedParam->integerPlaces = variableInfo->integerPlaces;
            // a generator's variable in a box: what was captured is the box, and a closure in this one takes it too
            if (variableInfo->getBoxType())
            {
                capturedParam->setBoxType(variableInfo->getBoxType());
                capturedParam->setReadWriteAccess();
                capturedParam->setCaptureByValue();
            }
            else if (isa<mlir_ts::RefType>(capturedVarValue.getType()))
            {
                capturedParam->setReadWriteAccess();
                // a closure made in this one borrows the generator's field too
                capturedParam->setGeneratorField(borrowsGeneratorField);
            }

            LLVM_DEBUG(dbgs() << "\n!! captured '\".captured\"->" << name << "' [ " << capturedVarValue
                              << " ] captured type: " << capturedVarValue.getType() << "\n";);

            DECLARE(capturedParam, capturedVarValue);
        }

        return mlir::success();
    }

    // `function f(a: number): number { if (a > 0) return 1; }`: falling off the end returns undefined, which the type
    // written for the function does not hold (TS2366). What the return slot happened to hold was returned (#2700)
    mlir::LogicalResult MLIRGenImpl::checkReturnsAtEnd(FunctionLikeDeclarationBase functionAST, mlir::Type returnType,
                                                       const GenContext &genContext)
    {
        auto location = loc(functionAST);
        if (genContext.dummyRun || genContext.allowPartialResolve || !compileOptions.strictNullChecks || !functionAST->type
            || functionAST->asteriskToken || hasModifier(functionAST, SyntaxKind::AsyncKeyword)
            || (functionAST->internalFlags & InternalFlags::GeneratorNext) == InternalFlags::GeneratorNext
            || isInHelperSource(location, genContext) || isGeneratingDefaultLib())
        {
            return mlir::success();
        }

        // `asserts v is T`: it returns nothing
        if (functionAST->type == SyntaxKind::TypePredicate && functionAST->type.as<TypePredicateNode>()->assertsModifier)
        {
            return mlir::success();
        }

        std::function<bool(mlir::Type)> holdsUndefined = [&](mlir::Type type) {
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                return llvm::any_of(unionType.getTypes(), holdsUndefined);
            }

            return isa<mlir_ts::OptionalType, mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::UndefinedType, mlir_ts::VoidType,
                       mlir_ts::NeverType>(type) || mth.isNoneType(type);
        };
        if (holdsUndefined(returnType) || !bodyFallsOffEnd(functionAST->body, coveredSwitches, neverCalls))
        {
            return mlir::success();
        }

        emitError(loc(functionAST->type)) << TSLANG_CODE(20900) << "the function can end without a 'return', which gives undefined, and its type '"
            << to_print(returnType) << "' does not include undefined: add a 'return' or a 'throw' at its end, or '| undefined' to the type";
        return mlir::failure();
    }

    void MLIRGenImpl::addMentionsOf(Node root, const std::string &name, SelfMentions &mentions)
    {
        auto isName = [&](Node node) {
            return node && node == SyntaxKind::Identifier && MLIRHelper::getName(node.as<Identifier>()) == name;
        };

        auto depth = 0;
        auto loops = 0;
        ts::FuncT<> visit;
        ts::ArrayFuncT<> visitArray;
        visitArray = [&](NodeArray<Node> array) -> Node {
            for (auto node : array)
            {
                visit(node);
            }

            return undefined;
        };
        visit = [&](Node node) -> Node {
            if (!node)
            {
                return undefined;
            }

            auto isFunction = false;
            auto isLoop = false;
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Identifier:
                if (isName(node))
                {
                    (depth > 0 ? mentions.inner : mentions.value) = true;
                    mentions.values++;
                    mentions.repeated |= depth > 0 || loops > 0;
                }

                return undefined;
            case SyntaxKind::TypeQuery:
            case SyntaxKind::TypeReference:
                return undefined;
            case SyntaxKind::CallExpression:
            {
                auto call = node.as<CallExpression>();
                if (isName(call->expression))
                {
                    (depth > 0 ? mentions.inner : mentions.called) = true;
                    for (auto argument : call->arguments)
                    {
                        visit(argument);
                    }

                    return undefined;
                }

                break;
            }
            case SyntaxKind::PropertyAccessExpression:
                mentions.other |= isName(node.as<PropertyAccessExpression>()->expression);
                visit(node.as<PropertyAccessExpression>()->expression);
                return undefined;
            case SyntaxKind::ElementAccessExpression:
                mentions.other |= isName(node.as<ElementAccessExpression>()->expression);
                break;
            case SyntaxKind::NewExpression:
                mentions.other |= isName(node.as<NewExpression>()->expression);
                break;
            case SyntaxKind::PropertyAssignment:
                if (node.as<PropertyAssignment>()->name == SyntaxKind::ComputedPropertyName)
                {
                    visit(node.as<PropertyAssignment>()->name);
                }

                visit(node.as<PropertyAssignment>()->initializer);
                return undefined;
            case SyntaxKind::BinaryExpression:
                // (`0 + 1 + ... + 999` is as deep on its left as it is long)
                while (node == SyntaxKind::BinaryExpression)
                {
                    auto binary = node.as<BinaryExpression>();
                    mentions.other |= isName(binary->left) && binary->operatorToken == SyntaxKind::EqualsToken;
                    visit(binary->right);
                    node = binary->left;
                }

                visit(node);
                return undefined;
            case SyntaxKind::Parameter:
                mentions.other |= isName(node.as<ParameterDeclaration>()->name);
                break;
            case SyntaxKind::VariableDeclaration:
                mentions.other |= isName(node.as<VariableDeclaration>()->name);
                break;
            case SyntaxKind::BindingElement:
                mentions.other |= isName(node.as<BindingElement>()->name);
                break;
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::ClassExpression:
                // (a member of a class captures by rules of its own)
                if (closureNames(node, name))
                {
                    mentions.other = true;
                }

                return undefined;
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::FunctionExpression:
                mentions.other |= isName(node.as<FunctionLikeDeclarationBase>()->name);
                isFunction = true;
                break;
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
                isFunction = true;
                break;
            case SyntaxKind::ForStatement:
            case SyntaxKind::ForInStatement:
            case SyntaxKind::ForOfStatement:
            case SyntaxKind::WhileStatement:
            case SyntaxKind::DoStatement:
                isLoop = true;
                break;
            default:
                break;
            }

            depth += isFunction;
            loops += isLoop;
            ts::forEachChild(node, visit, visitArray);
            loops -= isLoop;
            depth -= isFunction;
            return undefined;
        };

        visit(root);
    }

    MLIRGenImpl::SelfMentions MLIRGenImpl::selfMentionsOf(FunctionLikeDeclarationBase function, const std::string &name)
    {
        SelfMentions mentions;
        for (auto parameter : function->parameters)
        {
            mentions.other |= parameter->name != SyntaxKind::Identifier || MLIRHelper::getName(parameter->name.as<Identifier>()) == name;
            // (a default value is made before the body)
            if (parameter->initializer)
            {
                SelfMentions ofDefault;
                addMentionsOf(parameter->initializer, name, ofDefault);
                mentions.other |= ofDefault.any();
            }
        }

        addMentionsOf(function->body, name, mentions);
        return mentions;
    }

    void MLIRGenImpl::functionsReadAsValuesAsConsts(NodeArray<Statement> &statements)
    {
        for (size_t index = 0; index < statements.size(); index++)
        {
            if (statements[index] != SyntaxKind::FunctionDeclaration || statements[index]->modifiers.size() > 0)
            {
                continue;
            }

            auto function = statements[index].as<FunctionDeclaration>();
            if (!function->body || !function->name || function->asteriskToken || function->typeParameters.size() > 0
                || function->internalFlags != InternalFlags::None
                || llvm::any_of(function->parameters, [](auto parameter) {
                       return parameter->name != SyntaxKind::Identifier || MLIRHelper::getName(parameter->name.template as<Identifier>()) == THIS_NAME;
                   }))
            {
                continue;
            }

            // (a function is known before its place, a `const` is not; another function of the block is made before it)
            auto name = MLIRHelper::getName(function->name.as<Identifier>());
            SelfMentions before, after;
            for (size_t other = 0; other < statements.size(); other++)
            {
                if (other != index)
                {
                    addMentionsOf(statements[other], name,
                                  other < index || statements[other] == SyntaxKind::FunctionDeclaration ? before : after);
                }
            }

            auto own = selfMentionsOf(function, name);
            if (before.any() || after.other || own.other || after.values == 0 || !(after.values > 1 || after.repeated || own.values > 0))
            {
                continue;
            }

            NodeFactory nf(NodeFactoryFlags::None);
            auto expression = nf.createFunctionExpression(undefined, undefined, function->name.as<Identifier>(), undefined,
                                                          function->parameters, function->type, function->body.as<ts::Block>());
            expression->pos = function->pos;
            expression->_end = function->_end;
            auto declaration = nf.createVariableDeclaration(function->name.as<Identifier>(), undefined, undefined, expression);
            declaration->pos = function->pos;
            declaration->_end = function->_end;
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(declaration);
            auto statement = nf.createVariableStatement(undefined, nf.createVariableDeclarationList(declarations, NodeFlags::Const));
            statement->pos = function->pos;
            statement->_end = function->_end;
            statement->parent = function->parent;
            statements[index] = statement;
        }
    }

    // A function's own name in its body is the closure that runs: its captures are the box it was given. It was the
    // variable that holds it, captured - which under rc is a cycle nothing gives back (`const go = n => go(n - 1)`,
    // #2826) - or, of a nested function, a closure made anew, not equal to the one that runs (#2828); a function in the
    // body did not know what the outer one captures (#2829), and one whose type was still to be found was not known at
    // all as a value (`setTimeout(tick, 1)` in `tick`, #2827).
    mlir::LogicalResult MLIRGenImpl::declareSelf(mlir::Location location, FunctionLikeDeclarationBase function,
                                                 mlir_ts::FuncOp funcOp, FunctionPrototypeDOM::TypePtr funcProto,
                                                 const GenContext &genContext)
    {
        SyntaxKind kind = function;
        if (kind != SyntaxKind::FunctionDeclaration && kind != SyntaxKind::FunctionExpression && kind != SyntaxKind::ArrowFunction)
        {
            return mlir::success();
        }

        std::string name;
        mlir::Type type;
        if (auto arrow = selfNamedArrows.find(function.operator->()); arrow != selfNamedArrows.end())
        {
            std::tie(name, type) = arrow->second;
        }
        else
        {
            auto flags = function->internalFlags;
            if (!function->name || function->name != SyntaxKind::Identifier || function->asteriskToken || funcProto->getIsGeneric()
                || function->typeParameters.size() > 0 || !genContext.typeParamsWithArgs.empty()
                || (flags & (InternalFlags::GeneratorWrapper | InternalFlags::GeneratorNext | InternalFlags::VarsInObjectContext))
                       != InternalFlags::None
                || (genContext.thisType && isa<mlir_ts::ObjectType>(genContext.thisType)) || genContext.capturesInClass)
            {
                return mlir::success();
            }

            name = MLIRHelper::getName(function->name.as<Identifier>());
            auto mentions = selfMentionsOf(function, name);
            // (one of the module's own is known by its name, once its type is: only one read as a value whose type is not
            // written is not)
            // (under -mm=own the closure is made anew from what it borrows, as before: one it is given is no second owner of the box)
            if (compileOptions.memoryModel == MemoryModelOwn && !mentions.inner && !genContext.dummyRun)
            {
                return mlir::success();
            }

            auto nested = !lexicalFuncOps.empty() || kind == SyntaxKind::FunctionExpression
                || (currentNamespace->parentNamespace && currentNamespace->parentNamespace->isFunctionNamespace);
            // (one that only calls itself calls it with the box it was given, not with a new one for each call; what it captures
            // is found without this)
            auto callsWithItsBox = mentions.called && !mentions.value && !mentions.inner && nested && !genContext.dummyRun
                && genContext.capturedVars && compileOptions.memoryModel != MemoryModelOwn;
            if (mentions.other
                || !(mentions.value && (nested || !function->type)) && !(mentions.inner && nested) && !callsWithItsBox)
            {
                return mlir::success();
            }
        }

        auto captured = genContext.capturedVars ? symbolTable.lookup(CAPTURED_NAME).first : mlir::Value();
        auto isProvisional = false;
        if (!type)
        {
            auto result = funcProto->getReturnType();
            if (!result || mth.isNoneType(result))
            {
                // nothing returned: void; else what the discovery finds with `any` here, and then again with that
                auto returnsValue = function->body != SyntaxKind::Block;
                FilterVisitorSkipFuncsAST<ReturnStatement> returns(SyntaxKind::ReturnStatement, [&](auto returnStatement) {
                    returnsValue |= !!returnStatement->expression;
                });
                returns.visit(function->body);
                isProvisional = returnsValue && genContext.dummyRun;
                result = isProvisional ? mlir::Type(getAnyType()) : mlir::Type(getVoidType());
            }

            SmallVector<mlir::Type> inputs(funcOp.getFunctionType().getInputs());
            if (captured)
            {
                inputs.erase(inputs.begin());
            }

            type = mlir_ts::HybridFunctionType::get(builder.getContext(), inputs, {result}, funcProto->isMultiArgs());
        }

        mlir::Value self;
        if (genContext.dummyRun)
        {
            self = builder.create<mlir_ts::UndefOp>(location, type);
        }
        else
        {
            auto funcType = funcOp.getFunctionType();
            mlir::Value value = builder.create<mlir_ts::SymbolRefOp>(
                location, funcType, mlir::FlatSymbolRefAttr::get(builder.getContext(), funcOp.getName()));
            if (captured)
            {
                value = builder.create<mlir_ts::CreateBoundFunctionOp>(location, getBoundFunctionType(funcType), captured, value);
            }

            CAST(self, location, type, value, genContext);
        }

        auto selfVariable = std::make_shared<VariableDeclarationDOM>(StringRef(name).copy(stringAllocator), type, location);
        selfVariable->setProvisionalSelf(isProvisional);
        DECLARE(selfVariable, self);
        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionBody(FunctionLikeDeclarationBase functionLikeDeclarationBaseAST,
                                            StringRef name, mlir_ts::FuncOp funcOp, FunctionPrototypeDOM::TypePtr funcProto,
                                            const GenContext &genContext)
    {
        // (the arrows in this body are of its own calls)
        MLIRValueGuard<SmallVector<FoundArrow> *> arrowsGuard(arrowsOfCall);
        arrowsOfCall = nullptr;

        llvm::SaveAndRestore<bool> notLiteralElements(castsLiteralElements, false);
        LLVM_DEBUG(llvm::dbgs() << "\n!! >>>> FUNCTION: '" << funcProto->getName() << "' ~~~ " << (genContext.dummyRun ? "dummy run" : "") <<  (genContext.allowPartialResolve ? " allowed partial resolve" : "") << "\n";);

        if (!functionLikeDeclarationBaseAST->body || declarationMode && !genContext.dummyRun)
        {
            // it is just declaration
            funcProto->setNoBody(true);
            return mlir::success();
        }

        SymbolTableScopeT varScope(symbolTable);
        BoundRefCacheScopeT boundRefCacheScope(boundRefMaterializedCache);
        // the body runs when it is called: a place narrowed around it may hold another value by then, and what the body
        // calls is no call of the code around it (codeRunCount)
        MLIRValueGuard<size_t> codeRunGuard(codeRunCount, codeRunCount + 1);
        MLIRValueGuard<bool> calledNeverGuard(calledNever, false);

        // the labels around a function are not the body's to jump to
        auto outerLabels = std::move(activeLabels);
        activeLabels.clear();
        auto outerLoopLabelAliases = std::move(loopLabelAliases);
        loopLabelAliases.clear();
        auto restoreLabels = llvm::make_scope_exit([&]() {
            activeLabels = std::move(outerLabels);
            loopLabelAliases = std::move(outerLoopLabelAliases);
        });

        // the names this body assigns, anywhere in it (closureWidenedNarrowing)
        closureAssignedNamesStack.push_back(std::make_shared<llvm::StringSet<>>());
        assignedNamesStack.push_back(assignedNamesIn(functionLikeDeclarationBaseAST->body, *closureAssignedNamesStack.back()));
        auto popAssignedNames = llvm::make_scope_exit([&]() {
            assignedNamesStack.pop_back();
            closureAssignedNamesStack.pop_back();
            // (the values narrowed in bodies no longer being made: their ops may be gone, their addresses reused)
            if (assignedNamesStack.empty())
            {
                narrowedOrigins.clear();
            }
        });

        // nor are the locals of the function a generic is instantiated from this body's: it starts a new
        // lexical root, and a function generated within it joins it (isolateGeneratedBodies)
        auto outerLexicalFuncOps = lexicalFuncOps;
        auto outerIsolateGeneratedBodies = isolateGeneratedBodies;
        if (isolateGeneratedBodies)
        {
            lexicalFuncOps.clear();
            lexicalFuncOps.push_back(funcOp);
            isolateGeneratedBodies = false;
        }
        else if (!lexicalFuncOps.empty())
        {
            lexicalFuncOps.push_back(funcOp);
        }
        auto restoreLexicalRoot = llvm::make_scope_exit([&]() {
            lexicalFuncOps = std::move(outerLexicalFuncOps);
            isolateGeneratedBodies = outerIsolateGeneratedBodies;
        });

        // nor is a @value type a body needs one the field being typed around it waits for (an
        // initializer's return type inferred from this body)
        auto outerValueLayoutFrames = std::move(valueLayoutFrames);
        valueLayoutFrames.clear();
        auto restoreValueLayoutFrames = llvm::make_scope_exit([&]() { valueLayoutFrames = std::move(outerValueLayoutFrames); });

        // nor are the objects an optional chain around it read (mlirGenOptionalChain) this body's: made
        // again inside the chain - a recursive function's result inferred - the chain's nodes are made
        // anew
        auto outerOptionalChainObjects = std::move(optionalChainObjects);
        optionalChainObjects.clear();
        auto outerOptionalChainPresent = std::move(optionalChainPresent);
        optionalChainPresent.clear();
        auto restoreOptionalChainObjects = llvm::make_scope_exit([&]() {
            optionalChainObjects = std::move(outerOptionalChainObjects);
            optionalChainPresent = std::move(outerOptionalChainPresent);
        });

        auto location = loc(functionLikeDeclarationBaseAST);

        // Debug Info
        DITableScopeT debugFuncScope(debugScope);
        if (compileOptions.generateDebugInfo)
        {
            MLIRDebugInfoHelper mdi(builder, debugScope);
            auto locWithDI = 
                mdi.getSubprogram(
                    location, 
                    name,
                    funcOp.getName(), 
                    functionLikeDeclarationBaseAST->body 
                        ? loc(functionLikeDeclarationBaseAST->body) 
                        : location);

            LLVM_DEBUG(llvm::dbgs() << "Location of func: " << locWithDI << "\n");

            funcOp->setLoc(locWithDI);
        }

        // new location withing FunctionScope
        location = loc(functionLikeDeclarationBaseAST->body);

        // its body is a function of its own to a debugger, wherever it is written (a callback in a call)
        if (functionLikeDeclarationBaseAST->body == SyntaxKind::Block)
        {
            recordDebugStatement(functionLikeDeclarationBaseAST->body, /*barrier=*/true);
        }

        GenContext funcGenContext(genContext);
        funcGenContext.funcOp = funcOp;
        // its parameters, for `arguments` (mlirGenArguments)
        funcGenContext.bodyFuncProto = funcProto;
        funcGenContext.bodyIsArrow = functionLikeDeclarationBaseAST == SyntaxKind::ArrowFunction;
        // only an arrow runs inside the function around it (a method of a class declared there does not)
        if (!funcGenContext.bodyIsArrow)
        {
            funcGenContext.immediatelyCalledIn.clear();
        }
        funcGenContext.discardReturnValue = funcProto->getDiscardsReturnValue();
        // the type the function is given to is its own, not that of a function written in its body (as the discovery
        // pass has it): an arrow returned from an arrow instantiated for `(cb) => (x: Out) => R` took that whole
        // type as its result
        funcGenContext.clearReceiverTypes();
        // ...nor is the name of the variable it is given to a name for them: an arrow in `const sum = (t) => ...` was a `sum`
        // too, which the body's calls of `sum` then called (#1608)
        funcGenContext.receiverName = StringRef();

        auto *blockPtr = funcOp.addEntryBlock();
        auto &entryBlock = *blockPtr;

        builder.setInsertionPointToStart(&entryBlock);

        auto arguments = entryBlock.getArguments();
        auto firstIndex = 0;

        // add exit code
        if (failed(mlirGenFunctionEntry(location, funcProto, funcGenContext)))
        {
            return mlir::failure();
        }

        // register this if lambda function
        if (failed(mlirGenFunctionCapturedParam(location, firstIndex, funcProto, arguments, funcGenContext)))
        {
            return mlir::failure();
        }

        // what a closure captures is named before its parameters are: a parameter's default value reads it
        // (`(b = y) => b`, `(b = super.m()) => b`), and read across the closure's isolated region it was
        // "'ts.Load' op using value defined outside the region". Captures held by an object's `this` are
        // reached through that parameter, and come after it (below).
        auto capturesInThis = funcGenContext.thisType != nullptr && isa<mlir_ts::ObjectType>(funcGenContext.thisType);
        // (a class's member has them of its `this` as soon as that is declared: mlirGenFunctionParams)
        if (!capturesInThis && !funcGenContext.capturesInClass && failed(mlirGenFunctionCaptures(location, funcProto, funcGenContext)))
        {
            return mlir::failure();
        }

        // (Decided before the parameters are made: a closure in a default value (`(a = 5, f = () => a)`) is made
        // there, and took `a` as a cell its function did not expect - a crash, TSLANG 176.)
        //
        // A parameter nothing assigns - not this body, not a closure in it - holds the caller's value
        // for the whole call, so a closure takes a copy of it, as it does of `this` and of a `const`,
        // instead of moving it into a heap cell the frame and the box share: a closure made per call
        // (`reduce((col, light) => ... pos ...)`) cost one cell per parameter on every call.
        // -mm=own keeps a generator's parameters in cells, whose state keeps or borrows them by its
        // own rules (spec 38) - the generator is the wrapper buildGeneratorWrapperDeclaration made,
        // whose body holds the `next` method - and two kinds anywhere: a callback, whose reach own
        // follows through the cell (spec 54), and a Shared<T> handle, whose cell holds a count of its
        // own (spec 23.2)
        auto own = compileOptions.memoryModel == MemoryModelOwn;
        auto generatorWrapper = false;
        if (own && functionLikeDeclarationBaseAST->body)
        {
            ts::VisitorAST nextVisitor([&](ts::Node node) {
                generatorWrapper = generatorWrapper ||
                                   (node->internalFlags & InternalFlags::GeneratorNext) == InternalFlags::GeneratorNext;
            });
            nextVisitor.visit(functionLikeDeclarationBaseAST->body);
        }

        if (functionLikeDeclarationBaseAST->body && !generatorWrapper)
        {
            llvm::StringSet<> assignedNames;
            llvm::StringSet<> lengthNames;
            assignedNamesOf(functionLikeDeclarationBaseAST->body, assignedNames, &lengthNames);
            // ...nor a default value of a parameter
            for (auto parameter : functionLikeDeclarationBaseAST->parameters)
            {
                if (parameter->initializer)
                {
                    assignedNamesOf(parameter->initializer, assignedNames, &lengthNames);
                }
            }
            for (const auto &param : funcProto->getParams())
            {
                auto keptInCell = own && (mth.isAnyFunctionType(param->getType()) ||
                                          MLIRTypeHelper::isSharedHandleType(param->getType()));
                if (!keptInCell && !param->getBindingPattern() && param->getName() != THIS_NAME &&
                    !assignedNames.contains(param->getName()) && !lengthNames.contains(param->getName()))
                {
                    param->setCaptureByValue();
                }
            }
        }

        if (failed(declareSelf(location, functionLikeDeclarationBaseAST, funcOp, funcProto, funcGenContext)))
        {
            return mlir::failure();
        }

        // allocate function parameters as variable
        if (failed(mlirGenFunctionParams(firstIndex, funcProto, arguments, funcGenContext)))
        {
            return mlir::failure();
        }

        if (bodiesCalledByCpp.contains(functionLikeDeclarationBaseAST.operator->()))
        {
            copyTextGivenByCpp(arguments);
        }

        // the names a destructured parameter binds are read by the body only, which a parameters-only discovery
        // skips (below); a generic function's pattern over `TG<TX>` there has no fields to read yet ("Can't resolve
        // property 'f' of type TG<TX>")
        if (!(funcGenContext.allowPartialResolve && funcGenContext.discoverParamsOnly)
            && failed(mlirGenFunctionParamsBindings(firstIndex, funcProto, arguments, funcGenContext)))
        {
            return mlir::failure();
        }

        if (!funcGenContext.capturesInClass && failed(mlirGenFunctionCapturedParamIfObject(location, firstIndex, funcProto, arguments, funcGenContext)))
        {
            return mlir::failure();
        }

        if (capturesInThis && failed(mlirGenFunctionCaptures(location, funcProto, funcGenContext)))
        {
            return mlir::failure();
        }

        // A parameter a closure captures is stored in a cell of its own, like a captured local,
        // and the cell has to go back the same way - so the frame is listed as an owner of every
        // parameter's storage, and scope exit gives back the ones that turned out to be cells.
        //
        // This list belongs to the function rather than to the body block, which is the scope a
        // parameter actually has, and it is wired in only now that the prologue is generated:
        // while it was null the prologue's own declarations - a destructured parameter's
        // bindings - were not owned by anything, and this is not the slice that changes that.
        auto paramCells = std::make_unique<SmallVector<mlir::Value>>();
        for (auto &prologueOp : entryBlock)
        {
            if (isa<mlir_ts::ParamOp, mlir_ts::ParamOptionalOp>(prologueOp))
            {
                paramCells->push_back(prologueOp.getResult(0));
            }
            // ...and the slot owning a parameter's default value (processOptionalParam), or, under own, a default in a
            // destructured parameter (ownPatternDefaultSlot), or, under rc, a name a destructured parameter binds
            // (mlirGenFunctionParamsBindings), given back at exit
            else if (isa<mlir_ts::VariableOp>(prologueOp) &&
                     (prologueOp.hasAttr(DEFAULT_VALUE_SLOT_ATTR_NAME) || prologueOp.hasAttr(PATTERN_DEFAULT_SLOT_ATTR_NAME) ||
                      (compileOptions.memoryModel == MemoryModelRC && prologueOp.hasAttr(OWNED_LOCAL_ATTR_NAME))))
            {
                paramCells->push_back(prologueOp.getResult(0));
            }
        }

        funcGenContext.ownedVars = paramCells.get();

        // A scope exit walking outwards stops here. The chain came in from whatever context this
        // function was generated under - for a nested function, the enclosing function's own
        // blocks - and a `return` releasing those would be releasing another frame's locals from
        // inside this one. It has always been wrong; it only became reachable now that this
        // context has a list of its own, since the walk used to stop at the first context
        // without one.
        funcGenContext.parentBlockContext = nullptr;
        // nor is it the body of an enclosing function's TryOp
        funcGenContext.isUnwindCleanupScope = false;

        // if we need params only we do not need to process body
        auto discoverParamsOnly = funcGenContext.allowPartialResolve && funcGenContext.discoverParamsOnly;
        llvm::StringSet<> functionVars;
        llvm::DenseSet<int> functionTopLevelVars;
        if (!discoverParamsOnly)
        {
            // after the list is wired in: the copy is the function's to give back at exit
            if (failed(mlirGenFunctionOwnAssignedParams(location, functionLikeDeclarationBaseAST, funcProto, funcGenContext)))
            {
                return mlir::failure();
            }

            // a @value class's constructor reads `this` only through its members - in a discovery run
            // too, where a use of `this` whole may fail first with an error of its own (`{ ...this }`)
            if (functionLikeDeclarationBaseAST == SyntaxKind::Constructor
                && !funcProto->getParams().empty() && funcProto->getParams().front()->getName() == THIS_NAME)
            {
                auto thisRefType = dyn_cast<mlir_ts::RefType>(funcProto->getParams().front()->getType());
                if (auto classInfo = thisRefType ? getValueClassInfo(thisRefType.getElementType()) : ClassInfo::TypePtr())
                {
                    auto thisUses = checkValueConstructorThisUses(functionLikeDeclarationBaseAST->body, classInfo->name);

                    // ...and so do its instance fields' initializers, which run in it (in the one made
                    // for them when none is written)
                    if (classInfo->processingDeclaration)
                    {
                        for (auto &member : classInfo->processingDeclaration->members)
                        {
                            if (member == SyntaxKind::PropertyDeclaration && !hasModifier(member, SyntaxKind::StaticKeyword)
                                && member.as<PropertyDeclaration>()->initializer
                                && failed(checkValueConstructorThisUses(member.as<PropertyDeclaration>()->initializer, classInfo->name)))
                            {
                                thisUses = mlir::failure();
                            }
                        }
                    }

                    if (failed(thisUses))
                    {
                        return mlir::failure();
                    }
                }
            }

            // the function's `var`s (MDN `var`): one variable each for the whole function, whichever block declares
            // it, declared before the body; a parameter of the same name is that variable
            for (const auto &param : funcProto->getParams())
            {
                functionVars.insert(param->getName());
            }

            funcGenContext.functionVars = &functionVars;
            funcGenContext.functionBody = functionLikeDeclarationBaseAST->body;
            funcGenContext.functionTopLevelVars = &functionTopLevelVars;
            funcGenContext.functionVarScope = symbolTable.getCurScope();
            funcGenContext.functionVarContext = &funcGenContext;
            funcGenContext.functionVarBlock = &entryBlock;
            funcGenContext.functionVarAnchor = entryBlock.empty() ? nullptr : &entryBlock.back();
            if (failed(declareFunctionVars(functionLikeDeclarationBaseAST->body, funcGenContext)))
            {
                return mlir::failure();
            }

            markNewTargets(functionLikeDeclarationBaseAST);
            if (failed(checkKnownFieldsOfReturns(functionLikeDeclarationBaseAST, funcGenContext)))
            {
                return mlir::failure();
            }

            // we need it to skip lexical block
            functionLikeDeclarationBaseAST->body->parent = functionLikeDeclarationBaseAST->body;
            if (failed(mlirGenBody(functionLikeDeclarationBaseAST->body, funcGenContext)))
            {
                return mlir::failure();
            }

            // falling off the end of a function returning T | undefined (inferred so, or declared) returns undefined;
            // the return slot would otherwise be read as it was left
            if (auto returnType = getExplicitReturnTypeOfCurrentFunction(funcGenContext))
            {
                if (failed(checkReturnsAtEnd(functionLikeDeclarationBaseAST, returnType, funcGenContext)))
                {
                    return mlir::failure();
                }

                if ((isa<mlir_ts::OptionalType>(returnType) || isa<mlir_ts::AnyType>(returnType)
                     || isa<mlir_ts::UnknownType>(returnType))
                    && bodyFallsOffEnd(functionLikeDeclarationBaseAST->body, coveredSwitches, neverCalls))
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto undefinedReturn = nf.createReturnStatement(nf.createIdentifier(S(UNDEFINED_NAME)));
                    undefinedReturn->pos = functionLikeDeclarationBaseAST->body->_end - 1;
                    undefinedReturn->_end = functionLikeDeclarationBaseAST->body->_end;
                    if (failed(mlirGen(undefinedReturn, funcGenContext)))
                    {
                        return mlir::failure();
                    }
                }
            }
        }

        // the way out of a function is its closing brace, as a debugger shows it (not its opening
        // one, where `location` is)
        auto exitLocation = location;
        if (compileOptions.generateDebugInfo && functionLikeDeclarationBaseAST->body == SyntaxKind::Block)
        {
            exitLocation = locEnd(functionLikeDeclarationBaseAST->body);
        }

        // Falling off the end of the body reaches here rather than through a `return`, and the
        // body block's own exit stops at itself. A `return` inside walks the whole stack outwards
        // and so has already released these on its own path.
        if (failed(mlirGenReleaseOwned(exitLocation, DisposeDepth::CurrentScope, {}, &funcGenContext)))
        {
            return mlir::failure();
        }

        // add exit code
        if (failed(mlirGenFunctionExit(exitLocation, funcGenContext)))
        {
            return mlir::failure();
        }

        releaseCapturedSlotsAsCells(funcOp);

        if (!funcGenContext.dummyRun && failed(checkValueConstructorClosures(funcOp)))
        {
            return mlir::failure();
        }

        if (funcGenContext.dummyRun && funcGenContext.cleanUps)
        {
            funcGenContext.cleanUps->push_back(blockPtr);
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! >>>> FUNCTION (SUCCESS END): '" << funcProto->getName() << "' ~~~ " << (funcGenContext.dummyRun ? "dummy run" : "") <<  (funcGenContext.allowPartialResolve ? " allowed partial resolve" : "") << "\n";);

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenFunctionBody(mlir::Location location, StringRef funcName, StringRef fullFuncName,
                                            mlir_ts::FunctionType funcType, std::function<mlir::LogicalResult(mlir::Location, const GenContext &)> funcBody,                                            
                                            const GenContext &genContext,
                                            int firstParam, bool isPublic)
    {
        llvm::SaveAndRestore<bool> notLiteralElements(castsLiteralElements, false);
        if (lookupModuleSymbol(fullFuncName))
        {
            return mlir::success();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! >>>> SYNTH. FUNCTION: '" << fullFuncName << "' ~~~ " << (genContext.dummyRun ? "dummy run" : "") <<  (genContext.allowPartialResolve ? " allowed partial resolve" : "") << "\n";);

        SymbolTableScopeT varScope(symbolTable);
        BoundRefCacheScopeT boundRefCacheScope(boundRefMaterializedCache);
        MLIRValueGuard<size_t> codeRunGuard(codeRunCount, codeRunCount + 1);

        SmallVector<mlir::NamedAttribute> attrs;
        processFunctionAttributes(attrs, genContext);

        auto funcOp = mlir_ts::FuncOp::create(location, fullFuncName, funcType, attrs);

        // Debug Info
        DITableScopeT debugFuncScope(debugScope);
        if (compileOptions.generateDebugInfo)
        {
            MLIRDebugInfoHelper mdi(builder, debugScope);
            auto locWithDI = 
                mdi.getSubprogram(
                    location, 
                    funcName,
                    fullFuncName, 
                    location);
            funcOp->setLoc(locWithDI);

            // new location withing FunctionScope
            location = locFuseWithScope(stripMetadata(location));
        }

        GenContext funcGenContext(genContext);
        funcGenContext.funcOp = funcOp;
        funcGenContext.discardReturnValue = false;
        funcGenContext.immediatelyCalledIn.clear();
        // a synthesized function has no `var`s of its own, and is not the function it may be made in
        funcGenContext.functionVars = nullptr;
        funcGenContext.functionTopLevelVars = nullptr;
        funcGenContext.functionVarContext = nullptr;
        funcGenContext.functionVarScope = nullptr;

        auto *blockPtr = funcOp.addEntryBlock();
        auto &entryBlock = *blockPtr;

        builder.setInsertionPointToStart(&entryBlock);

        auto arguments = entryBlock.getArguments();

        // add exit code
        if (failed(mlirGenFunctionEntry(location, mth.getReturnTypeFromFuncRef(funcType), funcGenContext)))
        {
            return mlir::failure();
        }

        if (failed(mlirGenFunctionParams(location, firstParam, arguments, funcGenContext)))
        {
            return mlir::failure();
        }

        if (failed(funcBody(location, funcGenContext)))
        {
            return mlir::failure();
        }

        // add exit code: a function returning nothing declares no return variable of its own, and one
        // made while another function is being generated (a null interface's method stub for a cast
        // in it) finds that function's instead
        auto retVarInfo = symbolTable.lookup(RETURN_VARIABLE_NAME);
        auto *retVarDef = retVarInfo.first ? retVarInfo.first.getDefiningOp() : nullptr;
        if (retVarDef && funcOp->isProperAncestor(retVarDef))
        {
            builder.create<mlir_ts::ExitOp>(location, retVarInfo.first);
        }
        else
        {
            builder.create<mlir_ts::ExitOp>(location, mlir::Value());
        }

        if (genContext.dummyRun)
        {
            if (genContext.cleanUps)
            {
                genContext.cleanUps->push_back(blockPtr);
            }
        }
        else
        {
            pushFunction(funcOp);
        }

        if (isPublic)
        {
            funcOp.setPublic();
        }
        else
        {
            funcOp.setPrivate();
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! >>>> SYNTH. FUNCTION (SUCCESS END): '" << fullFuncName << "' ~~~ " << (genContext.dummyRun ? "dummy run" : "") <<  (genContext.allowPartialResolve ? " allowed partial resolve" : "") << "\n";);

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenResolveCapturedVars(mlir::Location location,
                                                   llvm::StringMap<ts::VariableDeclarationDOM::TypePtr> captureVars,
                                                   SmallVector<mlir::Value> &capturedValues,
                                                   const GenContext &genContext)
    {
        MLIRCodeLogic mcl(builder, compileOptions);
        for (auto &item : captureVars)
        {
            auto result = mlirGen(location, item.first(), genContext);
            auto varValue = V(result);
            if (!varValue)
            {
                return mlir::failure();
            }

            // a generator's variable in a box: a further owner of the box (#2688)
            if (item.second && item.second->getBoxType())
            {
                auto box = loadVariableBox(location, symbolTable.lookup(item.first()));
                capturedValues.push_back(box);
                mlirGenRetainCaptured(location, mlir::ValueRange{box});
                continue;
            }

            // the variable a narrowed name views, where the closure took the variable itself (closureWidenedNarrowing)
            if (auto origin = narrowedOrigins.find(varValue); origin != narrowedOrigins.end() && item.second
                && item.second->getType() == origin->second.second->getType())
            {
                auto refType = mlir::cast<mlir_ts::RefType>(origin->second.first.getType());
                varValue = builder.create<mlir_ts::LoadOp>(location, refType.getElementType(), origin->second.first);
            }

            // How the box will store this variable decides which reference has to be taken, and
            // it is not the same question as whether a reference to the variable can be had.
            // MLIRCodeLogic::CaptureTypeStorage gives a read-write capture a `ref` field - the
            // address of the variable's cell - and everything else a field of the variable's own
            // type, which CaptureOpLowering fills by dereferencing. A by-value field is released
            // by `releaseCapturedFields` like any other owning field, so the copy needs a
            // reference of its own; retaining the cell instead leaves the value with one owner
            // fewer than the releases that will run for it, which is what freed the source array
            // of a generator out from under the generator (§9.50).
            auto capturedByRef = item.second && item.second->getCaptureByReference();

            // review capturing by ref.  it should match storage type
            auto refValue = mcl.GetReferenceFromValue(location, varValue);

            // A copy is taken through the reference only when that reference is the variable's own
            // storage. A `const` folded into a read (`const v = n.v`, `const v = G`) has none: the
            // reference is where it was read from, and dereferenced now it gave the closure what the
            // place holds by the time the closure is made - `n.v = d` in between, and `v` in the
            // closure was `d`. The value itself is what the const names.
            auto isOwnStorage = refValue && (refValue.getDefiningOp<mlir_ts::VariableOp>() ||
                                             refValue.getDefiningOp<mlir_ts::ParamOp>() ||
                                             refValue.getDefiningOp<mlir_ts::ParamOptionalOp>() ||
                                             isCapturedCellSlot(refValue));
            // Nor is the slot of another variable that the const was read from (`const prev = state; state = next(state);`,
            // both of an outer function or of this one): only a name bound to a slot has one.
            if (isOwnStorage && !capturedByRef)
            {
                auto named = symbolTable.lookup(item.first());
                isOwnStorage = !named.first || isa<mlir_ts::RefType>(named.first.getType()) || named.first.getDefiningOp<mlir_ts::ParamOp>();
            }

            if (refValue && !capturedByRef && !isOwnStorage)
            {
                refValue = mlir::Value();
            }

            if (refValue && !capturedByRef)
            {
                // the box holds a copy, exactly as it does for a value with no reference at all
                capturedValues.push_back(refValue);
                mlirGenRetainCaptured(location, mlir::ValueRange{varValue});
            }
            else if (refValue)
            {
                capturedValues.push_back(refValue);
                // A generator's variable is a field of the generator object, and its address is what the box
                // holds: no cell, nothing to count. The box's routines released it as a cell all the same when
                // the closure went - a count taken off the word in front of the field, and the field freed when
                // that reached nothing (a bad free on wasm32, unnoticed natively). The box borrows the field, and
                // its type says so (MLIRCodeLogic::CaptureTypeStorage, GENERATOR_FIELD_CAPTURE_SUFFIX): a closure's
                // box, an object literal's, a generator's made in the generator. It must not outlive the generator.
                // (A closure inside that closure has the address from the box it was made with, and borrows too.)
                if (item.second && item.second->getGeneratorField())
                {
                }
                // set var as captures
                else if (auto varOp = refValue.getDefiningOp<mlir_ts::VariableOp>())
                {
                    varOp.setCapturedAttr(builder.getBoolAttr(true));
                    // the box about to be built is a further owner of this variable's cell
                    builder.create<mlir_ts::RetainCellOp>(location, refValue);
                }
                else if (auto paramOp = refValue.getDefiningOp<mlir_ts::ParamOp>())
                {
                    paramOp.setCapturedAttr(builder.getBoolAttr(true));
                    builder.create<mlir_ts::RetainCellOp>(location, refValue);
                }
                else if (auto paramOptOp = refValue.getDefiningOp<mlir_ts::ParamOptionalOp>())
                {
                    paramOptOp.setCapturedAttr(builder.getBoolAttr(true));
                    builder.create<mlir_ts::RetainCellOp>(location, refValue);
                }
                else if (MLIRTypeHelper::isValueConstructorThisCapture(builder.getStringAttr(item.first()),
                                                                       refValue.getType()))
                {
                    // `this` of a @value class's constructor, seen in a closure through its box: the
                    // slot `new` made, which this box borrows as the first one does - not a cell
                }
                else if (isCapturedCellSlot(refValue))
                {
                    // A closure inside a closure, capturing the same variable. There is nothing
                    // to mark here - the frame that declared the variable already made its
                    // storage a cell, and this function only knows the cell through its own
                    // capture box - but the box about to be built owns it exactly as that first
                    // box does, and releases it when the bound function goes. Without the
                    // matching retain the inner box gives back a count nobody added.
                    builder.create<mlir_ts::RetainCellOp>(location, refValue);
                }
                else
                {
                    // no retain here: what makes a variable's storage a cell is being marked
                    // captured, and nothing was marked. Retaining a stack slot would write a
                    // count into the frame word in front of it. `this` of a @value class's
                    // constructor lands here by design: its storage is the slot `new` made, which
                    // the box borrows (OwnershipRoutineLogic::releaseCapturedFields skips it).
                    // TODO: review it.
                    // find out if u need to ensure that data is captured and belong to VariableOp or ParamOp with
                    // captured = true
                    LLVM_DEBUG(llvm::dbgs()
                                   << "\n!! var must be captured when loaded from other Op: " << refValue << "\n";);
                    // llvm_unreachable("variable must be captured.");
                }
            }
            else
            {
                // this is not ref, this is const value - the box holds a copy, and a copy of a
                // reference is a further owner of what it points at
                capturedValues.push_back(varValue);
                mlirGenRetainCaptured(location, mlir::ValueRange{varValue});
            }
        }

        return mlir::success();
    }

    // A use of a closure holding the slot of a @value constructor's `this` other than calling it
    // (GetThis/GetMethod) or counting it (Retain/Release); null when there is none. Captured by another
    // closure is such a use: inside that one it is a field of a box, which could be stored or returned
    // from there unseen.
    static mlir::Operation *escapingUseOfValueConstructorClosure(mlir::Value closure)
    {
        for (auto *user : closure.getUsers())
        {
            if (!isa<mlir_ts::GetThisOp, mlir_ts::GetMethodOp, mlir_ts::RetainOp, mlir_ts::ReleaseOp>(user))
            {
                return user;
            }
        }

        return nullptr;
    }

    // A closure that captures `this` of a @value class's constructor holds the address of the slot
    // `new` made, which dies with `new`'s caller (MLIRTypeHelper::isValueConstructorThisCapture). So
    // it may only be called, in the function that made it: the constructor, or a closure inside it
    // that captures `this` itself. Stored, returned, passed on or captured, it could read a dead slot.
    mlir::LogicalResult MLIRGenImpl::checkValueConstructorClosures(mlir_ts::FuncOp funcOp)
    {
        auto result = mlir::success();
        funcOp.walk([&](mlir_ts::CreateBoundFunctionOp boundFuncOp) {
            auto captureOp = boundFuncOp.getThisVal().getDefiningOp<mlir_ts::CaptureOp>();
            auto captureRefType = captureOp ? dyn_cast<mlir_ts::RefType>(captureOp->getResult(0).getType()) : mlir_ts::RefType();
            auto captureTupleType = captureRefType ? dyn_cast<mlir_ts::TupleType>(captureRefType.getElementType()) : mlir_ts::TupleType();
            if (!captureTupleType)
            {
                return;
            }

            for (auto &field : captureTupleType.getFields())
            {
                if (!MLIRTypeHelper::isValueConstructorThisCapture(field.id, field.type))
                {
                    continue;
                }

                if (auto *use = escapingUseOfValueConstructorClosure(boundFuncOp.getResult()))
                {
                    auto valueType = mlir::cast<mlir_ts::RefType>(field.type).getElementType();
                    auto classInfo = getValueClassInfo(valueType);
                    auto className = classInfo ? classInfo->name.str() : to_print(valueType);
                    emitError(use->getLoc()) << TSLANG_CODE(20524) << "a closure that captures 'this' of the @" VALUE_DECORATOR " class '"
                                             << className << "' can only be called inside its constructor";
                    result = mlir::failure();
                }

                return;
            }
        });

        return result;
    }

    // `this` of a @value class's constructor is the slot `new` is filling (mlirGenFunctionParams): the
    // value is made when the constructor returns. Read whole before that - `const self = this`,
    // `f(this)`, `[this]`, `{ v: this }`, `...this`, `return this`, `() => this` - it would be a copy
    // of the fields stored so far, and a later `this.a = 1` would not reach it, where TypeScript's
    // object would have it. So `this` may only be the object of a member access (`this.a`,
    // `this.a = x`, `this.a++`, `this.m()`, `this["a"]`), read as the slot is at that point, in the
    // constructor or in an arrow function inside it, whose `this` is the constructor's. A function,
    // method, accessor or class inside it has a `this` of its own. `root` is the constructor's body, or
    // an instance field's initializer, which runs in the constructor too (mlirGenFunctionBody).
    mlir::LogicalResult MLIRGenImpl::checkValueConstructorThisUses(Node root, StringRef className)
    {
        auto result = mlir::success();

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
                if (isThis(node.as<PropertyAccessExpression>()->expression))
                {
                    return undefined;
                }

                break;
            case SyntaxKind::ElementAccessExpression:
                if (auto elementAccess = node.as<ElementAccessExpression>(); isThis(elementAccess->expression))
                {
                    return visitNode(elementAccess->argumentExpression);
                }

                break;
            case SyntaxKind::ThisKeyword:
                emitError(loc(node)) << TSLANG_CODE(20525) << "'this' of the @" VALUE_DECORATOR " class '" << className
                                     << "' is not a value until its constructor returns; read 'this.f'";
                result = mlir::failure();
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

        visitNode(root);
        return result;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenCreateCapture(mlir::Location location, mlir::Type capturedType,
                                              SmallVector<mlir::Value> capturedValues, const GenContext &genContext)
    {
        LLVM_DEBUG(for (auto &val : capturedValues) llvm::dbgs() << "\n!! captured val: " << val << "\n";);
        LLVM_DEBUG(llvm::dbgs() << "\n!! captured type: " << capturedType << "\n";);

        // add attributes to track which one sent by ref.
        auto captured = builder.create<mlir_ts::CaptureOp>(location, capturedType, capturedValues);
        return V(captured);
    }

    mlir::Value MLIRGenImpl::resolveFunctionWithCapture(mlir::Location location, StringRef name, mlir_ts::FunctionType funcType,
                                           mlir::Value thisValue, bool addGenericAttrFlag,
                                           const GenContext &genContext)
    {
        // (one to be discovered again may capture more than is known of it, and so may the function that calls it, #2104)
        if (genContext.passResult && functionsWithUnresolvedReturn.contains(name)
            && (!genContext.funcOp || mlir_ts::FuncOp(genContext.funcOp).getName() != name))
        {
            genContext.passResult->hasUnresolvedCall = true;
        }

        // check if required capture of vars
        auto captureVars = getCaptureVarsMap().find(name);
        if (captureVars != getCaptureVarsMap().end())
        {
            auto funcSymbolOp = builder.create<mlir_ts::SymbolRefOp>(
                location, funcType, mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
            if (addGenericAttrFlag)
            {
                funcSymbolOp->setAttr(GENERIC_ATTR_NAME, mlir::BoolAttr::get(builder.getContext(), true));
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! func with capture: first type: [ " << funcType.getInput(0)
                                    << " ], \n\tfunc name: " << name << " \n\tfunc type: " << funcType << "\n");

            SmallVector<mlir::Value> capturedValues;
            if (mlir::failed(mlirGenResolveCapturedVars(location, captureVars->getValue(), capturedValues, genContext)))
            {
                return mlir::Value();
            }

            MLIRCodeLogic mcl(builder, compileOptions);

            auto captureType = mcl.CaptureType(captureVars->getValue());
            auto result = mlirGenCreateCapture(location, captureType, capturedValues, genContext);
            auto captured = V(result);
            auto boundFuncVal = builder.create<mlir_ts::CreateBoundFunctionOp>(location, getBoundFunctionType(funcType), captured, funcSymbolOp);

            // The capture box was allocated for this closure and nothing else holds it, so the
            // closure is its owner - which is the one shape of function value that owns its
            // `this`, and the reason for OWNS_CAPTURE_ATTR_NAME. A closure built here and then
            // dropped - `apply(v => v.x + base.x, v)` - is released at the end of the block that
            // made it (§9.30), which is what gives the box back.
            boundFuncVal->setAttr(OWNS_CAPTURE_ATTR_NAME, builder.getUnitAttr());
            if (compileOptions.memoryModel == MemoryModelOwn)
            {
                if (auto captureUses = getCaptureUsesMap().find(name); captureUses != getCaptureUsesMap().end())
                {
                    SmallVector<mlir::NamedAttribute> uses;
                    for (auto &use : captureUses->getValue())
                    {
                        uses.push_back(builder.getNamedAttr(use.getKey(), use.getValue()));
                    }

                    boundFuncVal->setAttr(CAPTURE_USES_ATTR_NAME, builder.getDictionaryAttr(uses));
                }
            }

            builder.create<mlir_ts::RetainOp>(location, boundFuncVal);
            boundFuncVal->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());

            return V(boundFuncVal);
        }

        if (thisValue)
        {
            auto thisFuncSymbolOp = builder.create<mlir_ts::ThisSymbolRefOp>(
                location, getBoundFunctionType(funcType), thisValue, mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
            if (addGenericAttrFlag)
            {
                thisFuncSymbolOp->setAttr(GENERIC_ATTR_NAME, mlir::BoolAttr::get(builder.getContext(), true));
            }

            return V(thisFuncSymbolOp);
        }

        auto funcSymbolOp = builder.create<mlir_ts::SymbolRefOp>(
            location, funcType, mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
        if (addGenericAttrFlag)
        {
            funcSymbolOp->setAttr(GENERIC_ATTR_NAME, mlir::BoolAttr::get(builder.getContext(), true));
        }

        return V(funcSymbolOp);
    }

} // namespace mlirgen
} // namespace typescript
