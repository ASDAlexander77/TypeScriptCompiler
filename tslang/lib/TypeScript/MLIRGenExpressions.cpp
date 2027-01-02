// Expression-level code generation methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "llvm/ADT/ScopeExit.h"
#include "MLIRGenImpl.h"

#include "mlir/Dialect/Async/IR/Async.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "mlir"

namespace typescript
{
namespace mlirgen
{

    ValueOrLogicalResult MLIRGenImpl::mlirGen(Expression expressionAST, const GenContext &genContext)
    {
        // (an argument in an asserted literal, `{ v: f({}) } as T`, is not asserted)
        MLIRValueGuard<bool> literalGuard(literalIsAsserted);
        literalIsAsserted = literalIsAsserted && isLiteralExpression(expressionAST);

        // the object of a `?.` that the optional chain around it has read and tested
        if (!optionalChainObjects.empty())
        {
            if (auto known = optionalChainObjects.find(optionalChainKey(expressionAST)); known != optionalChainObjects.end())
            {
                return known->second;
            }
        }

        if (auto questionDotObject = optionalChainObject(expressionAST))
        {
            return mlirGenOptionalChain(expressionAST, questionDotObject, genContext);
        }

        auto kind = (SyntaxKind)expressionAST;
        if (kind == SyntaxKind::Identifier)
        {
            return mlirGen(expressionAST.as<Identifier>(), genContext);
        }
        else if (kind == SyntaxKind::PropertyAccessExpression)
        {
            return mlirGen(expressionAST.as<PropertyAccessExpression>(), genContext);
        }
        else if (kind == SyntaxKind::CallExpression)
        {
            return mlirGen(expressionAST.as<CallExpression>(), genContext);
        }
        else if (kind == SyntaxKind::NumericLiteral)
        {
            return mlirGen(expressionAST.as<NumericLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::StringLiteral)
        {
            return mlirGen(expressionAST.as<ts::StringLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::NoSubstitutionTemplateLiteral)
        {
            return mlirGen(expressionAST.as<NoSubstitutionTemplateLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::BigIntLiteral)
        {
            return mlirGen(expressionAST.as<BigIntLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::RegularExpressionLiteral)
        {
            return mlirGen(expressionAST.as<RegularExpressionLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::NullKeyword)
        {
            return mlirGen(expressionAST.as<NullLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::TrueKeyword)
        {
            return mlirGen(expressionAST.as<TrueLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::FalseKeyword)
        {
            return mlirGen(expressionAST.as<FalseLiteral>(), genContext);
        }
        else if (kind == SyntaxKind::ArrayLiteralExpression)
        {
            return mlirGen(expressionAST.as<ArrayLiteralExpression>(), genContext);
        }
        else if (kind == SyntaxKind::ObjectLiteralExpression)
        {
            return mlirGen(expressionAST.as<ObjectLiteralExpression>(), genContext);
        }
        else if (kind == SyntaxKind::SpreadElement)
        {
            return mlirGen(expressionAST.as<SpreadElement>(), genContext);
        }
        else if (kind == SyntaxKind::BinaryExpression)
        {
            return mlirGen(expressionAST.as<BinaryExpression>(), genContext);
        }
        else if (kind == SyntaxKind::PrefixUnaryExpression)
        {
            return mlirGen(expressionAST.as<PrefixUnaryExpression>(), genContext);
        }
        else if (kind == SyntaxKind::PostfixUnaryExpression)
        {
            return mlirGen(expressionAST.as<PostfixUnaryExpression>(), genContext);
        }
        else if (kind == SyntaxKind::ParenthesizedExpression)
        {
            return mlirGen(expressionAST.as<ParenthesizedExpression>(), genContext);
        }
        else if (kind == SyntaxKind::TypeOfExpression)
        {
            return mlirGen(expressionAST.as<TypeOfExpression>(), genContext);
        }
        else if (kind == SyntaxKind::ConditionalExpression)
        {
            auto conditional = expressionAST.as<ConditionalExpression>();
            auto result = mlirGen(conditional, genContext);
            if (!result.failed())
            {
                widenWrittenNames(loc(expressionAST), {Node(conditional->whenTrue), Node(conditional->whenFalse)}, genContext);
            }

            return result;
        }
        else if (kind == SyntaxKind::ElementAccessExpression)
        {
            return mlirGen(expressionAST.as<ElementAccessExpression>(), genContext);
        }
        else if (kind == SyntaxKind::FunctionExpression)
        {
            return mlirGen(expressionAST.as<FunctionExpression>(), genContext);
        }
        else if (kind == SyntaxKind::ArrowFunction)
        {
            return mlirGen(expressionAST.as<ArrowFunction>(), genContext);
        }
        else if (kind == SyntaxKind::TypeAssertionExpression)
        {
            return mlirGen(expressionAST.as<TypeAssertion>(), genContext);
        }
        else if (kind == SyntaxKind::AsExpression)
        {
            return mlirGen(expressionAST.as<AsExpression>(), genContext);
        }
        else if (kind == SyntaxKind::SatisfiesExpression)
        {
            // `e satisfies T` is `e`, checked against T and keeping its own type: T is the context only of a
            // function, whose untyped parameters take their types from it ("unsupported expression" before)
            auto satisfiesAST = expressionAST.as<SatisfiesExpression>();
            auto inner = satisfiesAST->expression;
            while (inner == SyntaxKind::ParenthesizedExpression)
            {
                inner = inner.as<ParenthesizedExpression>()->expression;
            }

            GenContext innerGenContext(genContext);
            if (inner == SyntaxKind::ArrowFunction || inner == SyntaxKind::FunctionExpression)
            {
                if (auto satisfiedType = getType(satisfiesAST->type, genContext); satisfiedType && mth.isAnyFunctionType(satisfiedType))
                {
                    innerGenContext.clearReceiverTypes();
                    innerGenContext.receiverType = satisfiedType;
                    innerGenContext.receiverFuncType = satisfiedType;
                }
            }
            else if (yieldsExpression(inner, [](Expression yielded) {
                         return yielded == SyntaxKind::ObjectLiteralExpression || yielded == SyntaxKind::ArrayLiteralExpression; }))
            {
                EXIT_IF_FAILED(checkKnownFields(inner, getType(satisfiesAST->type, genContext), genContext))
            }

            return mlirGen(satisfiesAST->expression, innerGenContext);
        }
        else if (kind == SyntaxKind::TemplateExpression)
        {
            return mlirGen(expressionAST.as<TemplateLiteralLikeNode>(), genContext);
        }
        else if (kind == SyntaxKind::TaggedTemplateExpression)
        {
            return mlirGen(expressionAST.as<TaggedTemplateExpression>(), genContext);
        }
        else if (kind == SyntaxKind::NewExpression)
        {
            return mlirGen(expressionAST.as<NewExpression>(), genContext);
        }
        else if (kind == SyntaxKind::DeleteExpression)
        {
            // its failure was dropped, and with it the error: `delete n` of a local compiled
            EXIT_IF_FAILED(mlirGen(expressionAST.as<DeleteExpression>(), genContext));
            // ...and its value: true, as JavaScript's is for every property it deletes or that is not there; it had none,
            // so `print(delete o.x)` lost the argument and `const r = delete o.x` made no `r` (#2013)
            return V(builder.create<mlir_ts::ConstantOp>(loc(expressionAST), getBooleanType(), builder.getBoolAttr(true)));
        }
        else if (kind == SyntaxKind::ThisKeyword)
        {
            if ((expressionAST->internalFlags & InternalFlags::ThisArgAlias) == InternalFlags::ThisArgAlias)
            {
                return mlirGen(loc(expressionAST), THIS_ALIAS, genContext);
            }

            // (`this: new () => T` of a static method: a parameter of its own, nameClassGivenAsThis)
            return mlirGen(loc(expressionAST), symbolTable.count(CLASS_GIVEN_NAME) ? StringRef(CLASS_GIVEN_NAME) : StringRef(THIS_NAME),
                           genContext);
        }
        else if (kind == SyntaxKind::SuperKeyword)
        {
            return mlirGen(loc(expressionAST), SUPER_NAME, genContext);
        }
        else if (kind == SyntaxKind::VoidExpression)
        {
            return mlirGen(expressionAST.as<VoidExpression>(), genContext);
        }
        else if (kind == SyntaxKind::YieldExpression)
        {
            return mlirGen(expressionAST.as<YieldExpression>(), genContext);
        }
        else if (kind == SyntaxKind::AwaitExpression)
        {
            return mlirGen(expressionAST.as<AwaitExpression>(), genContext);
        }
        else if (kind == SyntaxKind::NonNullExpression)
        {
            return mlirGen(expressionAST.as<NonNullExpression>(), genContext);
        }
        else if (kind == SyntaxKind::ClassExpression)
        {
            return mlirGen(expressionAST.as<ClassExpression>(), genContext);
        }
        else if (kind == SyntaxKind::OmittedExpression)
        {
            return mlirGen(expressionAST.as<OmittedExpression>(), genContext);
        }
        else if (kind == SyntaxKind::ExpressionWithTypeArguments)
        {
            return mlirGen(expressionAST.as<ExpressionWithTypeArguments>(), genContext);
        }
        else if (kind == SyntaxKind::Unknown /*TODO: temp solution to treat null expr as empty expr*/)
        {
            return mlir::success();
        }
        else if (kind == SyntaxKind::JsxElement || kind == SyntaxKind::JsxSelfClosingElement || kind == SyntaxKind::JsxFragment)
        {
            return mlirGenJsx(expressionAST, genContext);
        }
        else if (kind == SyntaxKind::ImportKeyword)
        {
            // the callee of `import("./m")`
            emitError(loc(expressionAST)) << TSLANG_CODE(20457) << "dynamic 'import()' is not supported: use an import declaration";
            return ValueOrLogicalResult(mlir::failure());
        }
        else if (kind == SyntaxKind::MetaProperty)
        {
            // `new.target`: in a constructor the class being made, `this.constructor`; in a function called without
            // `new` - there is no other call of one - undefined (#2217)
            if (auto object = objectOfConstructor(expressionAST, genContext))
            {
                return mlirGenActualClassValue(loc(expressionAST), object, genContext);
            }

            if (isNewTargetOfFunction(expressionAST))
            {
                return V(builder.create<mlir_ts::UndefOp>(loc(expressionAST), getUndefinedType()));
            }

            emitError(loc(expressionAST)) << TSLANG_CODE(20458) << "'new.target' and 'import.meta' are not supported";
            return ValueOrLogicalResult(mlir::failure());
        }
        else if (kind == SyntaxKind::PrivateIdentifier)
        {
            // the left side of `#field in obj`
            emitError(loc(expressionAST)) << TSLANG_CODE(20459) << "'#name in obj' is not supported";
            return ValueOrLogicalResult(mlir::failure());
        }

        // e.g. a constructor parameter property combined with a destructuring pattern
        // (`constructor(public {x, y}: T) {}`) - real TypeScript rejects that combination
        // (TS2369, parameter properties can't use a binding pattern) but this compiler doesn't
        // enforce that check, so the pattern's ObjectBindingPattern/ArrayBindingPattern name node
        // (not an Expression kind at all) ends up passed to this dispatcher. Fail cleanly instead
        // of crashing rather than trying to guess every non-Expression node kind that could land
        // here.
        emitError(loc(expressionAST)) << TSLANG_CODE(20460) << "this kind of expression is not supported here";
        return ValueOrLogicalResult(mlir::failure());
    }

    static bool hasUntypedParameter(Node node);

    // An untyped arrow or function expression given to a union with one function type in it (`Fn | [Fn, string]`) takes its
    // parameters' types from that one, as TypeScript does (#2283)
    void MLIRGenImpl::setFunctionOfUnionReceiver(Node function, GenContext &genContext)
    {
        // a function given to an object type with a call signature and properties, `{ (x: number): string; k?: number }` (#2295)
        if (auto callType = !genContext.receiverFuncType ? callableObjectCallType(genContext.receiverType) : mlir::Type())
        {
            genContext.receiverFuncType = callType;
            genContext.receiverType = callType;
            genContext.receiverName = StringRef();
            genContext.isGlobalVarReceiver = false;
            return;
        }

        if (!hasUntypedParameter(function))
        {
            return;
        }

        if (auto functionType = functionTypeOfUnion(genContext.receiverFuncType ? genContext.receiverFuncType : genContext.receiverType))
        {
            genContext.receiverFuncType = functionType;
            genContext.receiverType = functionType;
            // (the variable is the union, its function another symbol)
            genContext.receiverName = StringRef();
            genContext.isGlobalVarReceiver = false;
        }
    }

    // a field of the type may be made null (or undefined)
    bool MLIRGenImpl::takesEmptyField(mlir::Type fieldType, bool isNull)
    {
        if (!fieldType || mth.isGenericType(fieldType))
        {
            return false;
        }

        if (isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::OptionalType>(fieldType))
        {
            // (a null in a `T | null | undefined`, not in a `T | undefined`)
            auto optionalType = dyn_cast<mlir_ts::OptionalType>(fieldType);
            return !optionalType || !isNull || takesEmptyField(optionalType.getElementType(), true);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(fieldType))
        {
            return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
                return isNull ? isa<mlir_ts::NullType>(member) : isa<mlir_ts::UndefinedType>(member); });
        }

        // (`T | null` is T itself where null is a pointer it holds)
        return isNull && isa<mlir_ts::StringType, mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::ArrayType,
                             mlir_ts::FunctionType, mlir_ts::HybridFunctionType>(fieldType);
    }

    // `(([first, ...rest]) => ...)(xs)`: a function called where it is made that takes an untyped parameter apart has its
    // parameters' types from what it is given, as TypeScript has them. The pattern alone says neither how long `xs` is nor what
    // `rest` holds ("can't resolve type for binding pattern", "invalid cast from s32[] to [any, any]"). Null for another
    mlir::Type MLIRGenImpl::functionTypeOfGivenArguments(Node function, NodeArray<Expression> arguments, const GenContext &genContext)
    {
        auto parameters = function.as<FunctionLikeDeclarationBase>()->parameters;
        auto takesApart = [](ParameterDeclaration parameter) {
            return !parameter->type && !parameter->initializer
                   && (parameter->name == SyntaxKind::ArrayBindingPattern || parameter->name == SyntaxKind::ObjectBindingPattern);
        };
        if (llvm::none_of(parameters, takesApart) || arguments.size() < parameters.size()
            || llvm::any_of(parameters, [](ParameterDeclaration parameter) { return !!parameter->dotDotDotToken; })
            || llvm::any_of(arguments, [](Expression argument) { return argument == SyntaxKind::SpreadElement; }))
        {
            return mlir::Type();
        }

        SmallVector<mlir::Type> types;
        for (auto index = 0u; index < parameters.size(); index++)
        {
            auto type = evaluate(arguments[index], genContext);
            if (!type || mth.isNoneType(type) || mth.isGenericType(type))
            {
                return mlir::Type();
            }

            types.push_back(mth.wideStorageType(mth.stripLiteralType(type)));
        }

        return getFunctionType(types, {}, false);
    }

    // the one function type of a union, null where it has none or several
    mlir::Type MLIRGenImpl::functionTypeOfUnion(mlir::Type type)
    {
        auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(type ? mth.stripOptionalType(type) : type);
        if (!unionType)
        {
            return mlir::Type();
        }

        mlir::Type functionType;
        for (auto member : unionType.getTypes())
        {
            if (!mth.isAnyFunctionType(member))
            {
                continue;
            }

            if (functionType || mth.isGenericType(member))
            {
                return mlir::Type();
            }

            functionType = member;
        }

        return functionType;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(FunctionExpression functionExpressionAST, const GenContext &genContext)
    {
        auto location = loc(functionExpressionAST);
        mlir_ts::FuncOp funcOp;
        std::string funcName;
        bool isGeneric;

        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());

            // provide name for it
            auto funcGenContext = GenContext(genContext);
            funcGenContext.clearScopeVars();
            funcGenContext.thisType = nullptr;
            setFunctionOfUnionReceiver(functionExpressionAST, funcGenContext);

            auto [result, funcOpRet, funcNameRet, isGenericRet] =
                mlirGenFunctionLikeDeclaration(functionExpressionAST, funcGenContext);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            funcOp = funcOpRet;
            funcName = funcNameRet;
            isGeneric = isGenericRet;
        }

        // if funcOp is null, means lambda is generic]
        if (!funcOp)
        {
            // return reference to generic method
            if (existGenericFunctionMap(funcName))
            {
                auto genericFunctionInfo = lookupGenericFunctionMap(funcName);
                auto funcType = genericFunctionInfo->funcType ? genericFunctionInfo->funcType : getFunctionType({}, {}, false);

                // info: it will not take any capture now
                return resolveFunctionWithCapture(location, genericFunctionInfo->name, funcType,
                                                  mlir::Value(), true, genContext);
            }
            else
            {
                emitError(location) << TSLANG_CODE(20461) << "can't find generic function: " << funcName;
                return mlir::failure();
            }
        }

        // a function expression whose untyped parameters take their types from where it goes (a callback) is
        // generic, as an arrow function is: passed as such, it is instantiated for the receiver. Passed as
        // not generic, the call named a function never made ("does not reference a valid function", 2dArrays.ts)
        return resolveFunctionWithCapture(location, funcOp.getName(), funcOp.getFunctionType(), mlir::Value(), isGeneric, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ArrowFunction arrowFunctionAST, const GenContext &genContext)
    {
        auto location = loc(arrowFunctionAST);
        mlir_ts::FuncOp funcOp;
        std::string funcName;
        bool isGeneric;


        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());

            // provide name for it
            auto allowFuncGenContext = GenContext(genContext);
            allowFuncGenContext.clearScopeVars();
            setFunctionOfUnionReceiver(arrowFunctionAST, allowFuncGenContext);
            // if we set it to value we will not capture 'this' references
            // - except where `this` is the class itself (a static method, a static field's initializer): there is
            // no `this` to capture, and the arrow's `this` is the class as the code around it has it ("can't
            // resolve name: this")
            auto staticThis = genContext.staticThis && genContext.thisType && isa<mlir_ts::ClassType>(genContext.thisType);
            allowFuncGenContext.thisType = staticThis ? genContext.thisType : nullptr;
            // called where it is written: it runs inside the function around it (or the one that one runs in)
            allowFuncGenContext.immediatelyCalledIn.clear();
            if (genContext.funcOp && immediatelyCalledArrows.contains(static_cast<const void *>(arrowFunctionAST.operator->())))
            {
                auto outerFuncOp = genContext.funcOp;
                allowFuncGenContext.immediatelyCalledIn =
                    !genContext.immediatelyCalledIn.empty() ? genContext.immediatelyCalledIn : outerFuncOp.getSymName().str();
            }

            auto [result, funcOpRet, funcNameRet, isGenericRet] =
                mlirGenFunctionLikeDeclaration(arrowFunctionAST, allowFuncGenContext);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            funcOp = funcOpRet;
            funcName = funcNameRet;
            isGeneric = isGenericRet;
        }

        // if funcOp is null, means lambda is generic
        if (!funcOp)
        {
            // return reference to generic method
            if (existGenericFunctionMap(funcName))
            {
                auto genericFunctionInfo = lookupGenericFunctionMap(funcName);

                auto funcType = genericFunctionInfo->funcType ? genericFunctionInfo->funcType : getFunctionType({}, {}, false);

                // info: it will not take any capture now
                return resolveFunctionWithCapture(location, genericFunctionInfo->name, funcType,
                                                  mlir::Value(), true, genContext);
            }
            else
            {
                emitError(location) << TSLANG_CODE(20461) << "can't find generic function: " << funcName;
                return mlir::failure();
            }
        }

        assert(funcOp);

        return resolveFunctionWithCapture(location, funcOp.getName(), funcOp.getFunctionType(), mlir::Value(), isGeneric, genContext);
    }

    // What a field of an asserted literal holds that the literal lacks: undefined, 0, false, "", null
    mlir::Value MLIRGenImpl::emptyFieldValue(mlir::Location location, mlir::Type type, const GenContext &genContext)
    {
        if (auto value = elementFillValue(location, type, genContext))
        {
            return value;
        }

        if (isa<mlir_ts::ObjectType, mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ArrayType>(type))
        {
            // (no object: a null, which strict null checks refuse to cast, and -mm=own knows holds nothing)
            return builder.create<mlir_ts::CastOp>(location, type, builder.create<mlir_ts::NullOp>(location, getNullType()));
        }

        return builder.create<mlir_ts::DefaultOp>(location, type);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(TypeAssertion typeAssertionAST, const GenContext &genContext)
    {
        auto location = loc(typeAssertionAST);

        // `<const>["a", n]`: `["a", n] as const`
        if (isConstAssertion(typeAssertionAST))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto asExpression = nf.createAsExpression(typeAssertionAST->expression, typeAssertionAST->type);
            asExpression->pos = typeAssertionAST->pos;
            asExpression->_end = typeAssertionAST->_end;
            asExpression->parent = typeAssertionAST->parent;
            return mlirGen(asExpression.as<AsExpression>(), genContext);
        }

        auto typeInfo = getType(typeAssertionAST->type, genContext);
        if (!typeInfo)
        {
            return mlir::failure();
        }

        GenContext noReceiverGenContext(genContext);
        noReceiverGenContext.clearReceiverTypes();
        noReceiverGenContext.receiverType = typeInfo;

        MLIRValueGuard<bool> literalGuard(literalIsAsserted, isLiteralExpression(typeAssertionAST->expression));
        auto result = mlirGen(typeAssertionAST->expression, noReceiverGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto exprValue = V(result);

        if (auto reinterpreted = reinterpretReference(location, typeInfo, exprValue))
        {
            return reinterpreted;
        }

        // `<string>v` of an object with a `get [Symbol.toStringTag]()` is the tag itself; `String(v)`, `${v}` and `"" + v` are
        // JavaScript's "[object tag]" (castToStringSpecialCases, #2294)
        if (auto classType = dyn_cast<mlir_ts::ClassType>(exprValue.getType());
            classType && isa<mlir_ts::StringType>(typeInfo) && !exprValue.getDefiningOp<mlir_ts::ClassRefOp>()
            && !isInHelperSource(location, genContext))
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (classInfo && classInfo->findMethod("get_" SYMBOL_TO_STRING_TAG) && !classInfo->findMethod(TO_STRING))
            {
                auto tagResult = mlirGenCallThisMethod(location, exprValue, "get_" SYMBOL_TO_STRING_TAG, undefined, undefined, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(tagResult)
                CAST_A(tag, location, typeInfo, V(tagResult), genContext);
                return tag;
            }
        }

        // (asserted: an array of a union may be read as an array of members of it, castArrayElementwise)
        MLIRValueGuard<bool> assertionGuard(castIsAssertion);
        castIsAssertion = isa<mlir_ts::ArrayType>(typeInfo) && holdsListToAssert(exprValue.getType());
        MLIRValueGuard<bool> valueGuard(valueIsAsserted, isa<mlir_ts::UnionType>(typeInfo));
        auto assertedUnion = dyn_cast<mlir_ts::UnionType>(mth.stripOptionalType(exprValue.getType()));
        MLIRValueGuard<bool> memberGuard(memberIsAsserted, assertedUnion && llvm::is_contained(assertedUnion.getTypes(), typeInfo));
        MLIRValueGuard<mlir::Operation *> programGuard(castingForProgramIn);
        if (genContext.funcOp && typeAssertionAST->type == SyntaxKind::TypeReference
            && typeAssertionAST->type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
            && StringRef(MLIRHelper::getName(typeAssertionAST->type.as<TypeReferenceNode>()->typeName.as<Identifier>())).starts_with("TYPE_FIELD_ALIAS"))
        {
            mlir_ts::FuncOp funcOp = genContext.funcOp;
            castingForProgramIn = funcOp.getOperation();
        }

        CAST_A(castedValue, location, typeInfo, exprValue, genContext);
        return castedValue;
    }

    // `<Reference<i32>>ref` asserted on a reference to something else reads its bytes as i32s: meant
    // (hashing a number's bits), so the layout check an implicit conversion gets (cast) is not made
    mlir::Value MLIRGenImpl::reinterpretReference(mlir::Location location, mlir::Type type, mlir::Value value)
    {
        if (isa<mlir_ts::RefType>(type) && isa<mlir_ts::RefType>(value.getType()) && type != value.getType())
        {
            return builder.create<mlir_ts::CastOp>(location, type, value);
        }

        return mlir::Value();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(AsExpression asExpressionAST, const GenContext &genContext)
    {
        // what `filter` with a type predicate gives, each element of it what the predicate says (mlirGenFilterByPredicate)
        if (asExpressionAST->type == SyntaxKind::TypeReference && asExpressionAST->type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
            && MLIRHelper::getName(asExpressionAST->type.as<TypeReferenceNode>()->typeName.as<Identifier>()) == ".FILTER_S")
        {
            auto narrowedType = getType(asExpressionAST->type, genContext);
            auto result = mlirGen(asExpressionAST->expression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto narrowed = narrowedType ? castToNarrowedType(loc(asExpressionAST), V(result), narrowedType, genContext) : mlir::Value();
            return narrowed ? ValueOrLogicalResult(narrowed) : ValueOrLogicalResult(mlir::failure());
        }

        auto location = loc(asExpressionAST);

        // `{ mode: "a", output: x } as const` given to a type (`const c: Candidate = ...`): typed by that type, as
        // TypeScript checks it against it - typed by `const` instead, its `mode` was a string, which no member of
        // `{ mode: "a"; ... } | { mode: "b" }` takes ("can't be stored")
        // (one taken apart where it is written, `const [k, v] = ["k" + n, n] as const`, is a tuple already)
        Node pattern = genContext.destructuringPattern;
        if (isConstAssertion(asExpressionAST)
            && (genContext.receiverType
                || (pattern && stripParentheses(asExpressionAST->expression) == SyntaxKind::ArrayLiteralExpression)))
        {
            return mlirGen(asExpressionAST->expression, genContext);
        }

        auto typeInfo = getType(asExpressionAST->type, genContext);
        if (!typeInfo)
        {
            return mlir::failure();
        }

        GenContext noReceiverGenContext(genContext);
        noReceiverGenContext.clearReceiverTypes();
        noReceiverGenContext.receiverType = typeInfo;

        // `[r.name, r] as const`: a tuple, as TypeScript types it; it was an array of a union (#1633)
        if (isConstAssertion(asExpressionAST) && asExpressionAST->expression == SyntaxKind::ArrayLiteralExpression)
        {
            receiveOwnTuple(asExpressionAST->expression, noReceiverGenContext, true);
            // (a list of literals alone, `["red", "green"] as const`, stays one of constant data, unless a function returns it)
            auto isLiteral = [](Expression element) {
                return element == SyntaxKind::StringLiteral || element == SyntaxKind::NumericLiteral || element == SyntaxKind::TrueKeyword
                    || element == SyntaxKind::FalseKeyword || element == SyntaxKind::NoSubstitutionTemplateLiteral;
            };
            auto elements = asExpressionAST->expression.as<ts::ArrayLiteralExpression>()->elements;
            noReceiverGenContext.arrayLiteralAsTaggedTuple = llvm::any_of(elements, isLiteral)
                && (!llvm::all_of(elements, isLiteral) || returnedTuples.contains(asExpressionAST->expression.operator->()))
                && llvm::none_of(elements, [](auto element) { return element == SyntaxKind::SpreadElement; });
        }

        MLIRValueGuard<bool> literalGuard(literalIsAsserted, isLiteralExpression(asExpressionAST->expression));
        auto result = mlirGen(asExpressionAST->expression, noReceiverGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto exprValue = V(result);

        // `["a", "b"] as const`: a list of `"a" | "b"`, what its elements are given for (#2997), and `[1, 2] as const` one of
        // `1 | 2` (#3026)
        if (isConstAssertion(asExpressionAST) && !genContext.receiverType && !isInHelperSource(location, genContext))
        {
            auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(exprValue.getType());
            auto constantOp = exprValue.getDefiningOp<mlir_ts::ConstantOp>();
            auto values = constantOp ? dyn_cast<mlir::ArrayAttr>(constantOp.getValue()) : mlir::ArrayAttr();
            auto itemType = constArrayType ? constArrayType.getElementType() : mlir::Type();
            auto isText = isa_and_nonnull<mlir_ts::StringType>(itemType);
            auto isWhole = isa_and_nonnull<mlir::IntegerType>(itemType) && !itemType.isInteger(1);
            auto isNumber = isa_and_nonnull<mlir_ts::NumberType>(itemType);
            if (constArrayType && values && !values.empty() && (isText || isWhole || isNumber)
                && llvm::all_of(values, [&](mlir::Attribute value) {
                       return isText ? isa<mlir::StringAttr>(value)
                              : isNumber ? isa<mlir::FloatAttr>(value)
                                     : isa<mlir::IntegerAttr>(value) && mlir::cast<mlir::IntegerAttr>(value).getType() == itemType; }))
            {
                SmallVector<mlir::Type> literals;
                for (auto value : values)
                {
                    auto literal = mlir_ts::LiteralType::get(mlir::cast<mlir::TypedAttr>(value), itemType);
                    if (!llvm::is_contained(literals, mlir::Type(literal)))
                    {
                        literals.push_back(literal);
                    }
                }

                auto elementType = literals.size() == 1 ? literals.front() : getUnionType(literals);
                return V(builder.create<mlir_ts::ConstantOp>(location, mlir_ts::ConstArrayType::get(elementType, values.size()), values));
            }
        }

        // (a tuple made when the program runs stays one: as a constant tuple nothing counted what it holds, and -mm=rc gave
        // the string of `c ? ["a" + n, n] as const : ...` back at the end of its branch, #2973)
        if (isConstAssertion(asExpressionAST) && isa<mlir_ts::TupleType>(exprValue.getType()))
        {
            return exprValue;
        }

        if (auto reinterpreted = reinterpretReference(location, typeInfo, exprValue))
        {
            return reinterpreted;
        }

        // `p.split("=") as [string, string]`: a tuple of the array's first elements, each cast to its field's type, as
        // `[a[0], a[1]] as [string, string]` is; TypeScript allows the assertion (#1791). A read past the end is
        // what a read of the array there gives.
        // (under -mm=own only of plain values: anything else would be owned by the array and by the tuple, #2291)
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(typeInfo))
        {
            if (auto asTuple = arrayAssertedAsTuple(location, tupleType, exprValue, genContext))
            {
                return *asTuple;
            }
        }

        // (and an array in it, `o as { b: [number, number, string] }`: cast does so there, #2361)
        MLIRValueGuard<bool> nestedGuard(arraysAssertedAsTuples, true);

        // (asserted: an array of a union may be read as an array of members of it, castArrayElementwise)
        MLIRValueGuard<bool> assertionGuard(castIsAssertion);
        castIsAssertion = isa<mlir_ts::ArrayType>(typeInfo) && holdsListToAssert(exprValue.getType());
        MLIRValueGuard<bool> valueGuard(valueIsAsserted, isa<mlir_ts::UnionType>(typeInfo));
        auto assertedUnion = dyn_cast<mlir_ts::UnionType>(mth.stripOptionalType(exprValue.getType()));
        MLIRValueGuard<bool> memberGuard(memberIsAsserted, assertedUnion && llvm::is_contained(assertedUnion.getTypes(), typeInfo));
        CAST_A(castedValue, location, typeInfo, exprValue, genContext);
        return castedValue;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::arrayAssertedAsTuple(mlir::Location location, mlir_ts::TupleType tupleType,
                                                                          mlir::Value value, const GenContext &genContext)
    {
        auto arrayType = dyn_cast<mlir_ts::ArrayType>(value.getType());
        if (!arrayType
            || (compileOptions.memoryModel == MemoryModelOwn
                && (!isPlainValueType(arrayType.getElementType())
                    || !llvm::all_of(tupleType.getFields(), [&](const mlir_ts::FieldInfo &field) { return isPlainValueType(field.type); }))))
        {
            return std::nullopt;
        }

        auto elementsOf = [&]() -> ValueOrLogicalResult {
            SmallVector<mlir::Value> values;
            for (auto [index, field] : llvm::enumerate(tupleType.getFields()))
            {
                auto indexValue = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(),
                                                                      builder.getI32IntegerAttr((int)index));
                auto element = mlirGenElementAccess(location, value, indexValue, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(element)
                // (`e as [string, number[]]`: a list of some of the element's types, #3055)
                MLIRValueGuard<bool> assertionGuard(castIsAssertion,
                                                    isa<mlir_ts::ArrayType>(field.type) && holdsListToAssert(V(element).getType()));
                CAST_A(fieldValue, location, field.type, V(element), genContext);
                values.push_back(fieldValue);
            }

            return V(builder.create<mlir_ts::CreateTupleOp>(location, tupleType, values));
        };
        return elementsOf();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ComputedPropertyName computedPropertyNameAST, const GenContext &genContext)
    {
        auto result = mlirGen(computedPropertyNameAST->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto exprValue = V(result);
        return exprValue;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(YieldExpression yieldExpressionAST, const GenContext &genContext)
    {
        auto location = loc(yieldExpressionAST);
        // (what is yielded is a borrow the generator gives, not a tuple of copies: createTupleFromArrayLiteral)
        MLIRValueGuard<bool> yieldGuard(inYieldOperand, true);

        // see SupportedYieldScope
        auto supportedYield = supportedYields.find(yieldExpressionAST.operator->());
        if (supportedYield == supportedYields.end())
        {
            emitError(location) << TSLANG_CODE(20462) << "a yield inside an expression is not supported: the expression's other operands "
                                "do not survive the generator resuming; assign the yield to a variable first";
            return mlir::failure();
        }

        if (!!(yieldExpressionAST->internalFlags & InternalFlags::YieldInCatch))
        {
            emitError(location) << TSLANG_CODE(20463) << "a yield in a catch block of a generator is not supported: the generator can't resume "
                                "inside the block's exception handler; keep what the catch needs in a variable and "
                                "yield after the try statement";
            return mlir::failure();
        }

        if (yieldExpressionAST->asteriskToken)
        {
            // its value: what the delegate returns, the value of its last step (#1868)
            if (supportedYield->second)
            {
                EXIT_IF_FAILED(checkNextOfGenerator(location, yieldExpressionAST->expression, genContext));
                return mlirGenYieldStarValue(yieldExpressionAST, genContext);
            }

            return mlirGenYieldStar(yieldExpressionAST, genContext);
        }

        if (genContext.passResult)
        {
            genContext.passResult->functionReturnTypeShouldBeProvided = true;
        }

        // get state
        auto state = 0;
        if (genContext.state)
        {
            state = (*genContext.state)++;
        }
        else
        {
            assert(false);
        }

        // set restore point (return point)
        stringstream num;
        num << state;

        NodeFactory nf(NodeFactoryFlags::None);

        if (evaluateProperty(nf.createToken(SyntaxKind::ThisKeyword), GENERATOR_STEP, genContext))
        {
            // save return point - state -> this.step = xxx
            auto setStateExpr = nf.createBinaryExpression(
                nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), nf.createIdentifier(S(GENERATOR_STEP))),
                nf.createToken(SyntaxKind::EqualsToken), nf.createNumericLiteral(num.str(), TokenFlags::None));
            mlirGen(setStateExpr, genContext);
        }
        else
        {
            // save return point - state -> step = xxx
            auto setStateExpr = nf.createBinaryExpression(
                nf.createIdentifier(S(GENERATOR_STEP)),
                nf.createToken(SyntaxKind::EqualsToken), nf.createNumericLiteral(num.str(), TokenFlags::None));
            mlirGen(setStateExpr, genContext);
        }

        // return value
        auto yieldRetValue = getYieldReturnObject(nf, location, yieldExpressionAST->expression, false);
        // (the yield's own span, where it has one: the span read back from its location fell past the end of the
        // file, and what the literal holds - a closure's captures - was reported there, #1386)
        if (yieldExpressionAST->pos >= 0 && yieldExpressionAST->_end > yieldExpressionAST->pos)
        {
            yieldRetValue->pos = yieldExpressionAST->pos;
            yieldRetValue->_end = yieldExpressionAST->_end;
        }
        // `yield [k, v]` of a `Generator<[string, number]>`: a tuple, as `return` gives a literal its type. Made of its own
        // type, an array of a union, it ended the generator with nothing given
        GenContext yieldGenContext(genContext);
        // (and an object literal of a union's member, `yield { k: "a", s: d[key] }`, #3111)
        auto yielded = stripParentheses(yieldExpressionAST->expression);
        if (yielded == SyntaxKind::ArrayLiteralExpression || yielded == SyntaxKind::ObjectLiteralExpression)
        {
            if (auto exactReturnType = getExplicitReturnTypeOfCurrentFunction(genContext))
            {
                yieldGenContext.clearReceiverTypes();
                yieldGenContext.receiverType = exactReturnType;
            }
        }

        auto result = mlirGen(yieldRetValue, yieldGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto yieldValue = V(result);

        mlirGenReturnValue(location, yieldValue, true, genContext);

        std::stringstream label;
        label << GENERATOR_STATELABELPREFIX << state;
        builder.create<mlir_ts::StateLabelOp>(location, label.str());

        // resumed by return() or throw() of a generator typed Generator<...>: it finishes or throws here
        if (!!(yieldExpressionAST->internalFlags & InternalFlags::GeneratorResumable)
            && evaluateProperty(nf.createToken(SyntaxKind::ThisKeyword), GENERATOR_MODE_NAME, genContext))
        {
            EXIT_IF_FAILED(mlirGenGeneratorResumeChecks(location, genContext));
        }

        // The value passed to next(value) - next()'s parameter, which a generator typed Generator<T, TReturn,
        // TNext> has - or undefined. It is read after the label: the turn that resumes here is the one that uses it.
        // (a TNext that holds undefined, `number | undefined`, is given it by a next() with no value, #2752)
        if (auto sent = resolveIdentifier(location, GENERATOR_SENT_OR_UNDEFINED_NAME, genContext))
        {
            return sent;
        }

        if (auto sent = resolveIdentifier(location, GENERATOR_SENT_NAME, genContext))
        {
            // -mm=own: a value the generator uses is one it keeps (`const b = yield x` is a variable of the generator,
            // which lives between turns), and next() is called through the Generator interface, whose callers can't be
            // made to give their value up - a Shared<T> they can (a string is copied)
            auto sentType = sent.getType();
            if (auto optType = dyn_cast<mlir_ts::OptionalType>(sentType))
            {
                sentType = optType.getElementType();
            }

            if (compileOptions.memoryModel == MemoryModelOwn && supportedYield->second && !isa<mlir_ts::SharedType>(sentType) && !isa<mlir_ts::StringType>(sentType) &&
                mth.ownsHeapMemory(location, sentType))
            {
                emitError(location) << TSLANG_CODE(20465) << "-mm=own: a value of type '" << to_print(sentType)
                                    << "' sent by next() is kept by the generator, and its callers can't be made to give it "
                                       "up: give the generator's TNext as Shared<" << to_print(sentType) << ">";
                return mlir::failure();
            }

            // a TNext, as TypeScript types the `yield`: the parameter is optional (the first next(), a for...of,
            // give none), and a turn given none reads TNext's default (0 for a number, null for a class)
            if (auto optType = dyn_cast<mlir_ts::OptionalType>(sent.getType()))
            {
                auto valueOrDefault = builder.create<mlir_ts::ValueOrDefaultOp>(location, optType.getElementType(), sent);
                valueOrDefault->setAttr(EXPLICIT_CAST_ATTR_NAME, builder.getUnitAttr());
                return V(valueOrDefault);
            }

            return sent;
        }

        return V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(AwaitExpression awaitExpressionAST, const GenContext &genContext)
    {
#ifdef ENABLE_ASYNC
        // An await inside another's awaited expression (`await f(await g())`) is already in a task, in the `try`
        // that carries what the task throws (below): it runs there. As a task of its own, its await was in that
        // `try`'s region, where MLIR's async lowering can not suspend the outlined task ("reference to block defined
        // in another region"); and what it throws reaches that `try` as it is
        for (auto *parent = builder.getInsertionBlock() ? builder.getInsertionBlock()->getParentOp() : nullptr; parent;
             parent = parent->getParentOp())
        {
            if (isa<mlir_ts::FuncOp>(parent))
            {
                break;
            }

            if (isa<mlir::async::ExecuteOp>(parent))
            {
                return mlirGen(awaitExpressionAST->expression, genContext);
            }
        }

        // TODO: due to cloning code into next function, it is not fixing scope properly
        auto location = stripMetadata(loc(awaitExpressionAST));

        auto resultType = evaluate(awaitExpressionAST->expression, genContext);
        if (resultType && isa<mlir_ts::VoidType>(resultType))
        {
            resultType = mlir::Type();
        }

        // The result travels through a slot in the awaiting function rather than through
        // `!async.value<T>`. MLIR's async-to-LLVM conversion runs before the TypeScript types are
        // lowered (see transform.cpp - createConvertAsyncToLLVMPass, then createLowerToLLVMPass),
        // and it converts an async value's payload with its own LLVMTypeConverter, which knows
        // nothing about this dialect. So a payload of any TypeScript type - `number`, `string`,
        // `boolean`, a class, an array - failed with "failed to legalize operation
        // 'async.runtime.load'", and only awaits whose payload happened to be a builtin type
        // (`i32`, `i64`, `f32`) ever compiled. Section 9.56.
        //
        // A token carries no payload, so nothing has to convert. The awaited body writes into the
        // slot, `async.await` on the token is what orders that write before the read, and the
        // outlining pass passes the slot in as an argument like any other value the region uses
        // from above.
        mlir::Value resultSlot;
        if (resultType)
        {
            // A slot that will own the result is released by the scope, on the unwind leg too: in
            // the body of a TryOp - a `try`, or a block wrapped for its cleanup (on Itanium, any
            // block with a typed `catch`) - its storage goes in front of the TryOp, as an owned
            // local's does (allocateScopeOwnedVarsOutsideOfOperation), or the cleanup region
            // names a slot the body declares
            auto slotOwns = compileOptions.tracksOwnership() && mth.ownsHeapMemory(location, resultType);
            auto inFront = false;
            {
                mlir::OpBuilder::InsertionGuard insertGuard(builder);
                if (slotOwns && genContext.generatorSwitchOperation)
                {
                    // in a generator's next(), in front of its switch, as a hoisted local is (registerVariable): the
                    // scope's release of the slot is also on the way out of a turn resumed past the await (an async
                    // generator's `yield await f()` under rc and own: "operand #0 does not dominate this use")
                    builder.setInsertionPoint(genContext.generatorSwitchOperation);
                    inFront = true;
                }
                else if (slotOwns && genContext.currentOperation &&
                         (genContext.allocateScopeOwnedVarsOutsideOfOperation || genContext.allocateVarsOutsideOfOperation))
                {
                    // (a `switch` case's too: its scope ends after the switch)
                    builder.setInsertionPoint(genContext.currentOperation);
                    inFront = true;
                }
                else if (auto *around = slotOwns ? expressionInScope(builder.getInsertionBlock()) : nullptr)
                {
                    builder.setInsertionPoint(around);
                    inFront = true;
                }

                resultSlot = builder.create<mlir_ts::VariableOp>(location, mlir_ts::RefType::get(resultType),
                                                                 mlir::Value(), builder.getBoolAttr(false),
                                                                 builder.getIndexAttr(0));
                if (inFront)
                {
                    // the scope's end may come with nothing awaited (`c ? await f() : ""`): empty until then
                    builder.create<mlir_ts::StoreOp>(location, builder.create<mlir_ts::DefaultOp>(location, resultType), resultSlot);
                }
            }

            if (inFront)
            {
                // ...and what it was given the last time goes, awaited again before the scope ends (a loop's condition)
                builder.create<mlir_ts::ReleaseSlotOp>(location, resultSlot);
                builder.create<mlir_ts::StoreOp>(location, builder.create<mlir_ts::DefaultOp>(location, resultType), resultSlot);
            }
        }

        // The task is outlined into a function of its own and run on the runtime's thread pool: an exception out of
        // the awaited expression left the task, not the awaiting function, so no `try` around the `await` caught
        // it - it ended the program (std::terminate, or MLIR's "awaited operand is in error state"), or with --opt
        // was lost and the code after the await ran. It is caught in the task and thrown again in the awaiting
        // function, after the await:
        //
        //     let $m = 0, $e: any = <any>0;
        //     async.execute { try { <the expression, into the slot> } catch ($x) { $e = $x; $m = 1; } }
        //     async.await
        //     if ($m === 1) throw $e;
        //
        // As a YieldingFinally keeps what it throws through it (mlirGenTryWithYieldingFinally): the catch variable
        // owns what was caught, and the throw takes it, as for `catch (x) { e = x; } ... throw e;` written out.
        // Not while only the expression's type is asked for (evaluate, in tempFuncOp): the slots it declares are
        // released at the end of the function being generated, and those of the temporary function are gone by then
        auto carriesException = genContext.funcOp && genContext.funcOp != tempFuncOp;

        NodeFactory nf(NodeFactoryFlags::None);
        auto base = std::string("$aw") + std::to_string(awaitLocals++);
        auto modeName = base + "_m";
        auto errorName = base + "_e";
        auto caughtName = base + "_x";
        auto ident = [&](const std::string &name) { return nf.createIdentifier(stows(name)); };
        auto number = [&](int value) { return nf.createNumericLiteral(stows(std::to_string(value)), TokenFlags::None); };
        auto placed = [&](auto node) {
            node->pos = awaitExpressionAST->pos;
            node->_end = awaitExpressionAST->_end;
            return node;
        };

        // `$m` and `$e` are a scope's of their own, which ends after the throw below: in an async generator the
        // function's scope ends after its yields, and `$e` - an `any`, owned under rc and own - was kept past a yield
        // that left the turn ("this slot takes a reference that some path out of the function never gives back").
        // Made as mlirGen(Block) makes one; the slot is the awaiting scope's, as it was
        SymbolTableScopeT carryScope(symbolTable);
        GenContext carryGenContext(genContext);
        carryGenContext.parentBlockContext = &genContext;
        carryGenContext.isLoopBodyScope = false;
        carryGenContext.labelledScopeLabel.clear();
        carryGenContext.isSwitchScope = false;
        endSwitchHoisting(carryGenContext);
        carryGenContext.isUnwindCleanupScope = false;
        carryGenContext.isLoop = false;
        auto carryUsingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
        carryGenContext.usingVars = carryUsingVars.get();
        auto carryOwnedVars = std::make_unique<SmallVector<mlir::Value>>();
        carryGenContext.ownedVars = carryOwnedVars.get();

        if (carriesException)
        {
            auto declare = [&](const std::string &name, Expression init) {
                NodeArray<VariableDeclaration> declarations;
                declarations.push_back(nf.createVariableDeclaration(ident(name), undefined, undefined, init));
                return placed(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(declarations, NodeFlags::Let)));
            };

            // locals of the frame, as the slot is: in a generator's next() they were fields of the generator object,
            // and an `any` field owned under -mm=own was given back wrongly (an async generator's `await` between two
            // yields crashed). Nothing yields between the await and the throw after it. (Still put in front of the
            // code as a generator's locals are, where each resume of it jumps past them)
            GenContext localGenContext(carryGenContext);
            localGenContext.allocateVarsInContextThis = false;

            EXIT_IF_FAILED(mlirGen(declare(modeName, number(0)), localGenContext));
            // (a number in it, not `<any>undefined`, as a YieldingFinally's)
            EXIT_IF_FAILED(mlirGen(declare(errorName, nf.createTypeAssertion(nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(), number(0))),
                                   localGenContext));
        }

        ValueOrLogicalResult result(mlir::failure());
        auto slotOwnsResult = false;
        auto awaitedExpression = [&](const GenContext &bodyGenContext) -> mlir::LogicalResult {
            result = mlirGen(awaitExpressionAST->expression, bodyGenContext);
            if (!result)
            {
                return mlir::failure();
            }

            auto value = V(result);
            // No cast: `resultType` is what `evaluate` said this same expression produces,
            // and the yield that used to carry it had to match the execute's result type
            // for the op to verify at all.
            if (value && resultSlot)
            {
                // Under reference counting the slot is what keeps the result alive across
                // the await. Everything the awaited expression produced is a temporary of
                // the region's own block, so without this the value is released the moment
                // the region ends - before the awaiting function has read the slot. It read
                // correctly at -O0 and garbage at -O3, which is only ever a matter of what
                // reused the block first.
                //
                // Same two cases as a local's declaration: a value that already carries a
                // reference hands it over, anything else is retained. Either way the slot
                // is the owner from here, and the awaiting scope gives that reference back.
                if (compileOptions.tracksOwnership() && mth.ownsHeapMemory(location, resultType))
                {
                    if (producesOwnedReference(value))
                    {
                        consumeOwnedReference(value);
                    }
                    else
                    {
                        builder.create<mlir_ts::RetainOp>(location, value);
                    }

                    slotOwnsResult = true;
                }

                builder.create<mlir_ts::StoreOp>(location, value, resultSlot);
            }

            return mlir::success();
        };

        // the body is generated once the op is in the function, not by the op's builder: while it builds, the body's
        // region belongs to no op, and walking up the regions from the code in it crashed
        auto asyncExecOp = builder.create<mlir::async::ExecuteOp>(location, mlir::TypeRange(), mlir::ValueRange{},
                                                                  mlir::ValueRange{}, nullptr);
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            // (in front of the async.yield the op is built with when given no body)
            builder.setInsertionPoint(asyncExecOp.getBodyRegion().front().getTerminator());

            DITableScopeT debugAsyncCodeScope(debugScope);
            MLIRDebugInfoHelper mdi(builder, debugScope);

            // TODO: temp hack to break wrong chain on scopes because 'await' create extra function wrap
            mdi.clearDebugScope();
            mdi.setLexicalBlock(location);

            if (carriesException)
            {
                NodeArray<Statement> caughtStatements;
                caughtStatements.push_back(placed(nf.createExpressionStatement(
                    nf.createBinaryExpression(ident(errorName), nf.createToken(SyntaxKind::EqualsToken), ident(caughtName)))));
                caughtStatements.push_back(placed(nf.createExpressionStatement(
                    nf.createBinaryExpression(ident(modeName), nf.createToken(SyntaxKind::EqualsToken), number(1)))));
                auto catchAll = nf.createCatchClause(nf.createVariableDeclaration(ident(caughtName), undefined, undefined, undefined),
                                                     placed(nf.createBlock(caughtStatements, false)));
                auto tryStatement = placed(nf.createTryStatement(placed(nf.createBlock(NodeArray<Statement>(), false)), catchAll, undefined));

                // the try's body is the expression into the slot, generated in the body's own scope (awaitTryBody)
                // its locals are the task's, the catch variable in particular: put out of the op where the code is -
                // in a generator, where a local is kept across a yield - it was the task's argument, and on Windows
                // a catch pad's variable must be a local of the function the pad is in ("Argument operand must be
                // alloca or constant"). Nothing in a task yields
                // The task is a function of its own: no scope around it is one of its scopes. A `try` around the
                // await put the catch's slot (`.caught`) in front of itself, out of the task - the task's argument,
                // which -mm=own can't move out of (`$e = $x` was a copy, "cannot copy an 'any' that holds an
                // object") - and its cleanup released that slot of the task's
                GenContext taskGenContext(carryGenContext);
                taskGenContext.allocateVarsOutsideOfOperation = false;
                taskGenContext.allocateVarsInContextThis = false;
                taskGenContext.allocateScopeOwnedVarsOutsideOfOperation = false;
                taskGenContext.currentOperation = nullptr;
                taskGenContext.parentBlockContext = nullptr;
                taskGenContext.isUnwindCleanupScope = false;
                taskGenContext.unwindCleanupOp = nullptr;
                auto taskUsingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
                taskGenContext.usingVars = taskUsingVars.get();
                auto taskOwnedVars = std::make_unique<SmallVector<mlir::Value>>();
                taskGenContext.ownedVars = taskOwnedVars.get();

                awaitTryStatement = tryStatement;
                awaitTryBody = awaitedExpression;
                auto generated = mlirGen(tryStatement, taskGenContext);
                awaitTryStatement = TryStatement();
                awaitTryBody = nullptr;
                EXIT_IF_FAILED(generated)
                EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &taskGenContext));
            }
            else
            {
                EXIT_IF_FAILED(awaitedExpression(genContext))
            }
        }

        // a call to a void function succeeds with no value, and is awaited all the same: leaving
        // here dropped the token, so nothing waited for the task and `await f()` went straight
        // on (#440)
        EXIT_IF_FAILED(result)

        // Registered only now, and only if the store above actually happened: an owned slot is
        // released at scope exit whatever is in it, and a slot nothing wrote holds whatever the
        // frame held before. The attributes say the retain is elsewhere - inside the region, beside
        // the store - so the verifier does not go looking for one at the declaration.
        if (slotOwnsResult && genContext.ownedVars != nullptr)
        {
            auto varOp = resultSlot.getDefiningOp<mlir_ts::VariableOp>();
            varOp->setAttr(OWNED_LOCAL_ATTR_NAME, builder.getUnitAttr());
            varOp->setAttr(OWNED_LOCAL_CONSUMED_ATTR_NAME, builder.getUnitAttr());
            genContext.ownedVars->push_back(resultSlot);
        }

        builder.create<mlir::async::AwaitOp>(location, asyncExecOp.getToken());

        if (carriesException)
        {
            auto modeIsThrown = nf.createBinaryExpression(ident(modeName), nf.createToken(SyntaxKind::EqualsEqualsEqualsToken), number(1));
            EXIT_IF_FAILED(mlirGen(placed(nf.createIfStatement(modeIsThrown, placed(nf.createThrowStatement(ident(errorName))), undefined)),
                                   carryGenContext));
            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &carryGenContext));
        }

        if (resultSlot)
        {
            return V(builder.create<mlir_ts::LoadOp>(location, resultType, resultSlot));
        }

        return mlir::success();
#else
        return mlirGen(awaitExpressionAST->expression, genContext);
#endif
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(UnaryExpression unaryExpressionAST, const GenContext &genContext)
    {
        return mlirGen(unaryExpressionAST.as<Expression>(), genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(LeftHandSideExpression leftHandSideExpressionAST, const GenContext &genContext)
    {
        return mlirGen(leftHandSideExpressionAST.as<Expression>(), genContext);
    }

    // `++`/`--` on a get/set property (`o.prop++`): no reference to store back to, so the setter is called with the
    // getter's value plus or minus one, as `o.prop += 1` does. The value is the new one for a prefix operator, and
    // the old one for a postfix operator.
    ValueOrLogicalResult MLIRGenImpl::mlirGenAccessorIncrement(mlir::Location location, SyntaxKind opCode, mlir::Value accessorValue,
                                                               bool prefix, const GenContext &genContext)
    {
        // `counts[k]++` of a Record<string, number>: the entry may be missing, which is NaN then (#1719)
        auto place = accessorValue;
        if (isOptionalNumber(accessorValue.getType()))
        {
            auto number = numberOfOptional(location, place, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(number)
            accessorValue = V(number);
        }
        else if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(accessorValue.getType()))
        {
            CAST(accessorValue, location, optionalType.getElementType(), place, genContext);
        }

        auto one = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), builder.getI32IntegerAttr(1));
        mlir::Value step = one;
        if (accessorValue.getType() != step.getType())
        {
            CAST(step, location, accessorValue.getType(), one, genContext);
        }

        auto binaryOpCode = opCode == SyntaxKind::PlusPlusToken ? SyntaxKind::PlusToken : SyntaxKind::MinusToken;
        auto newValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
            location, accessorValue.getType(), builder.getI32IntegerAttr(static_cast<int32_t>(binaryOpCode)), accessorValue, step);

        auto saved = mlirGenSaveLogicOneItem(location, place, newValue, genContext);
        EXIT_IF_FAILED(saved)

        return prefix ? mlir::Value(newValue) : accessorValue;
    }

    // `counts[k]++` of an object literal and a `k` of its keys (`"a" | "b"`): read through a choice of its fields, which is no
    // place to store to - so `counts[k] += 1`, as an assignment of such a key is made; the value is the new one for a
    // prefix operator, the old one for a postfix one (#1888: "'++'/'--' on a get/set accessor property is not supported")
    ValueOrLogicalResult MLIRGenImpl::mlirGenKeyChoiceIncrement(mlir::Location location, SyntaxKind opCode, Expression operand,
                                                                bool prefix, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto assignOp = opCode == SyntaxKind::PlusPlusToken ? SyntaxKind::PlusEqualsToken : SyntaxKind::MinusEqualsToken;
        auto assignment = nf.createBinaryExpression(operand, nf.createToken(assignOp), nf.createNumericLiteral(S("1")));
        assignment->pos = operand->pos;
        assignment->_end = operand->_end;
        auto result = mlirGen(assignment.as<Expression>(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto newValue = V(result);
        if (prefix)
        {
            return newValue;
        }

        mlir::Value one = builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), builder.getI32IntegerAttr(1));
        if (newValue.getType() != one.getType())
        {
            CAST(one, location, newValue.getType(), one, genContext);
        }

        auto back = opCode == SyntaxKind::PlusPlusToken ? SyntaxKind::MinusToken : SyntaxKind::PlusToken;
        return V(builder.create<mlir_ts::ArithmeticBinaryOp>(location, newValue.getType(),
                                                              builder.getI32IntegerAttr(static_cast<int32_t>(back)), newValue, one));
    }

    // `++`/`--` on an `any` (`var x; x = 1; x++`): the number it holds plus or minus one, stored back boxed. The
    // value is a number, the new one for a prefix operator and the old one for a postfix one, as in TypeScript.
    ValueOrLogicalResult MLIRGenImpl::mlirGenAnyIncrement(mlir::Location location, SyntaxKind opCode, mlir::Value anyValue,
                                                          bool prefix, const GenContext &genContext)
    {
        mlir::Value numberValue;
        {
            CAST(numberValue, location, getNumberType(), anyValue, genContext);
        }

        mlir::Value one;
        {
            CAST(one, location, getNumberType(),
                 builder.create<mlir_ts::ConstantOp>(location, builder.getI32Type(), builder.getI32IntegerAttr(1)), genContext);
        }

        auto binaryOpCode = opCode == SyntaxKind::PlusPlusToken ? SyntaxKind::PlusToken : SyntaxKind::MinusToken;
        mlir::Value newValue = builder.create<mlir_ts::ArithmeticBinaryOp>(
            location, getNumberType(), builder.getI32IntegerAttr(static_cast<int32_t>(binaryOpCode)), numberValue, one);

        mlir::Value boxed;
        {
            CAST(boxed, location, anyValue.getType(), newValue, genContext);
        }

        auto saved = mlirGenSaveLogicOneItem(location, anyValue, boxed, genContext);
        EXIT_IF_FAILED(saved)

        return prefix ? newValue : numberValue;
    }

    static bool isAccessorValue(mlir::Value value)
    {
        // (an element of a Float32Array read as a number is its accessor under a cast, #2553)
        if (auto castOp = value.getDefiningOp<mlir_ts::CastOp>();
            castOp && castOp.getIn().getDefiningOp()
            && mlir::isa<mlir_ts::ThisIndexAccessorOp, mlir_ts::ThisIndirectIndexAccessorOp>(castOp.getIn().getDefiningOp()))
        {
            return true;
        }

        auto *defOp = value.getDefiningOp();
        return defOp && mlir::isa<mlir_ts::AccessorOp, mlir_ts::ThisAccessorOp, mlir_ts::ThisIndirectAccessorOp,
                                  mlir_ts::ThisIndexAccessorOp, mlir_ts::ThisIndirectIndexAccessorOp,
                                  mlir_ts::BoundIndirectAccessorOp, mlir_ts::BoundIndirectIndexAccessorOp>(defOp);
    }

    static bool isClampedElement(Expression target, const std::map<std::string, std::set<std::string>> &clamped,
                                 const GenContext &genContext);

    ValueOrLogicalResult MLIRGenImpl::mlirGen(PrefixUnaryExpression prefixUnaryExpressionAST, const GenContext &genContext)
    {
        auto location = loc(prefixUnaryExpressionAST);

        auto opCode = prefixUnaryExpressionAST->_operator;

        // `++a[i]` on a kernel's Uint8ClampedArray: `a[i] += 1`, clamped
        if ((opCode == SyntaxKind::PlusPlusToken || opCode == SyntaxKind::MinusMinusToken) &&
            isClampedElement(prefixUnaryExpressionAST->operand, gpuClampedParams, genContext))
        {
            return mlirGenClampedStep(prefixUnaryExpressionAST->operand, opCode, true, prefixUnaryExpressionAST,
                                      genContext);
        }

        auto expression = prefixUnaryExpressionAST->operand;
        if (opCode == SyntaxKind::ExclamationToken)
        {
            markTestedCondition(expression);
        }

        auto result = mlirGen(expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto expressionValue = V(result);

        // a `const` of a bigint, whose type is its value's: a bigint, `-a`, `~a` (#2384)
        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(expressionValue.getType());
            literalType && isa<mlir_ts::BigIntType>(literalType.getElementType())
            && (opCode == SyntaxKind::MinusToken || opCode == SyntaxKind::TildeToken))
        {
            CAST(expressionValue, location, literalType.getElementType(), expressionValue, genContext);
        }

        // special case "-" for literal value
        if (opCode == SyntaxKind::PlusToken || opCode == SyntaxKind::MinusToken || opCode == SyntaxKind::TildeToken || opCode == SyntaxKind::ExclamationToken)
        {
            if (auto constantOp = expressionValue.getDefiningOp<mlir_ts::ConstantOp>())
            {
                auto res = mlirGenPrefixUnaryExpression(location, opCode, constantOp, genContext);
                EXIT_IF_FAILED(res)
                if (res.value)
                {
                    return res.value;
                }
            }
        }

        // `-a[0]`, `~a[0]` of a byte: of the s32 it is as a number (#2546: -200 was 56)
        if ((opCode == SyntaxKind::MinusToken || opCode == SyntaxKind::TildeToken || opCode == SyntaxKind::PlusToken)
            && isNarrowInteger(expressionValue.getType()))
        {
            CAST(expressionValue, location, mlir::IntegerType::get(builder.getContext(), 32, mlir::IntegerType::Signed),
                 expressionValue, genContext);
        }

        switch (opCode)
        {
        case SyntaxKind::ExclamationToken:
            {
                auto boolValue = expressionValue;
                if (expressionValue.getType() != getBooleanType())
                {
                    CAST(boolValue, location, getBooleanType(), expressionValue, genContext);
                }

                return V(builder.create<mlir_ts::ArithmeticUnaryOp>(location, getBooleanType(),
                                                                    builder.getI32IntegerAttr((int)opCode), boolValue));
            }
        case SyntaxKind::TildeToken:
            {
                // `~` always yields a 32-bit int result per JS ToInt32 semantics - a raw
                // float type (e.g. `f64`/`f32`) satisfies isIntOrIndexOrFloat() just like an
                // int does, but still needs truncating to i32 the same way mlir_ts::NumberType
                // already does below; only a value that's already int/index can skip the cast.
                auto numberValue = expressionValue;
                if (!expressionValue.getType().isIntOrIndex() && !isa<mlir_ts::BigIntType>(expressionValue.getType()))
                {
                    CAST(numberValue, location, builder.getI32Type(), expressionValue, genContext);
                }
                // a number literal above int32 (a `const` of one): ToInt32 of it, as in JavaScript (TSLANG 234)
                else if (isIntegerLiteralValue(expressionValue))
                {
                    CAST(numberValue, location, mlir::IntegerType::get(builder.getContext(), 32, mlir::IntegerType::Signed),
                         expressionValue, genContext);
                }

                return V(builder.create<mlir_ts::ArithmeticUnaryOp>(
                    location, numberValue.getType(), builder.getI32IntegerAttr((int)opCode), numberValue));
            }
        case SyntaxKind::PlusToken:
        case SyntaxKind::MinusToken:
            {
                auto numberValue = expressionValue;
                if (isOptionalNumber(expressionValue.getType()))
                {
                    auto number = numberOfOptional(location, expressionValue, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(number)
                    numberValue = V(number);
                }
                // `+[5]`: the array's text read as a number, as Number([5]) does (`[]` is 0, `[1, 2]` NaN); a cast
                // straight to a number gave the array's address (#2011). So is a character, `+s[0]` (#2300)
                else if (isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::CharType>(expressionValue.getType()))
                {
                    mlir::Value text;
                    {
                        CAST(text, location, getStringType(), expressionValue, genContext);
                    }
                    CAST(numberValue, location, getNumberType(), text, genContext);
                }
                // (`-x` of a bigint is a bigint: it was read as a number, #2384)
                else if (expressionValue.getType() != getNumberType() && !expressionValue.getType().isIntOrIndexOrFloat()
                         && !(opCode == SyntaxKind::MinusToken && isa<mlir_ts::BigIntType>(expressionValue.getType())))
                {
                    CAST(numberValue, location, getNumberType(), expressionValue, genContext);
                }

                return V(builder.create<mlir_ts::ArithmeticUnaryOp>(
                    location, numberValue.getType(), builder.getI32IntegerAttr((int)opCode), numberValue));
            }
        case SyntaxKind::PlusPlusToken:
        case SyntaxKind::MinusMinusToken:
            // an assignment as well: a field of a @value value is readonly
            if (mlir::failed(checkValueFieldAssignment(location, expressionValue)) ||
                mlir::failed(checkReadonlyFieldAssignment(location, expressionValue, genContext)))
            {
                return mlir::failure();
            }

            if (isOptionalNumber(expressionValue.getType())
                || isAccessorValue(expressionValue) && mth.isNumericType(mth.stripOptionalType(expressionValue.getType())))
            {
                return mlirGenAccessorIncrement(location, opCode, expressionValue, true, genContext);
            }

            if (auto choice = expressionValue.getDefiningOp<mlir_ts::IfOp>();
                choice && (choice->hasAttr(CLASS_KEY_READ_ATTR_NAME) || choice->hasAttr(UNION_FIELD_READ_ATTR_NAME)))
            {
                return mlirGenKeyChoiceIncrement(location, opCode, expression, true, genContext);
            }

            // a narrowed name (`x = 5; x++` of a `number | string`) is no place to store to: `x += 1`
            // (and so is a narrowed field, `if (typeof this.v === "number") this.v++`)
            if ((expression == SyntaxKind::Identifier || expression == SyntaxKind::PropertyAccessExpression)
                && expressionValue.getDefiningOp<mlir_ts::SafeCastOp>()
                && mth.isNumericType(expressionValue.getType()) && narrowedVariableLoad(expressionValue))
            {
                return mlirGenKeyChoiceIncrement(location, opCode, expression, true, genContext);
            }

            // (a union too, which no narrowing told: a generator's local, `x = k; x++`, #2109)
            if (isa<mlir_ts::AnyType>(expressionValue.getType()) || isUnionWithNumber(expressionValue.getType()))
            {
                return mlirGenAnyIncrement(location, opCode, expressionValue, true, genContext);
            }

            return V(builder.create<mlir_ts::IncDecOp>(location, expressionValue.getType(),
                                                       builder.getI32IntegerAttr((int)opCode), expressionValue,
                                                       /*postfix=*/mlir::UnitAttr()));
        default:
            // `+ - ~ ! ++ --` are the complete set of TS prefix-unary operators, all handled
            // above; fail cleanly instead of crashing if that ever stops being true.
            emitError(location) << TSLANG_CODE(20466) << "unsupported prefix unary operator";
            return ValueOrLogicalResult(mlir::failure());
        }
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(PostfixUnaryExpression postfixUnaryExpressionAST, const GenContext &genContext)
    {
        auto location = loc(postfixUnaryExpressionAST);

        auto opCode = postfixUnaryExpressionAST->_operator;

        // `a[i]++` on a kernel's Uint8ClampedArray: `a[i] += 1`, clamped, its value the element before
        if ((opCode == SyntaxKind::PlusPlusToken || opCode == SyntaxKind::MinusMinusToken) &&
            isClampedElement(postfixUnaryExpressionAST->operand, gpuClampedParams, genContext))
        {
            return mlirGenClampedStep(postfixUnaryExpressionAST->operand, opCode, false, postfixUnaryExpressionAST,
                                      genContext);
        }

        auto expression = postfixUnaryExpressionAST->operand;
        auto result = mlirGen(expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto expressionValue = V(result);

        switch (opCode)
        {
        case SyntaxKind::PlusPlusToken:
        case SyntaxKind::MinusMinusToken:
            // an assignment as well: a field of a @value value is readonly
            if (mlir::failed(checkValueFieldAssignment(location, expressionValue)) ||
                mlir::failed(checkReadonlyFieldAssignment(location, expressionValue, genContext)))
            {
                return mlir::failure();
            }

            if (isOptionalNumber(expressionValue.getType())
                || isAccessorValue(expressionValue) && mth.isNumericType(mth.stripOptionalType(expressionValue.getType())))
            {
                return mlirGenAccessorIncrement(location, opCode, expressionValue, false, genContext);
            }

            if (auto choice = expressionValue.getDefiningOp<mlir_ts::IfOp>();
                choice && (choice->hasAttr(CLASS_KEY_READ_ATTR_NAME) || choice->hasAttr(UNION_FIELD_READ_ATTR_NAME)))
            {
                return mlirGenKeyChoiceIncrement(location, opCode, expression, false, genContext);
            }

            // a narrowed name (`x = 5; x++` of a `number | string`) is no place to store to: `x += 1`
            // (and so is a narrowed field, `if (typeof this.v === "number") this.v++`)
            if ((expression == SyntaxKind::Identifier || expression == SyntaxKind::PropertyAccessExpression)
                && expressionValue.getDefiningOp<mlir_ts::SafeCastOp>()
                && mth.isNumericType(expressionValue.getType()) && narrowedVariableLoad(expressionValue))
            {
                return mlirGenKeyChoiceIncrement(location, opCode, expression, false, genContext);
            }

            // (a union too, which no narrowing told: a generator's local, `x = k; x++`, #2109)
            if (isa<mlir_ts::AnyType>(expressionValue.getType()) || isUnionWithNumber(expressionValue.getType()))
            {
                return mlirGenAnyIncrement(location, opCode, expressionValue, false, genContext);
            }

            return V(builder.create<mlir_ts::IncDecOp>(location, expressionValue.getType(),
                                                       builder.getI32IntegerAttr((int)opCode), expressionValue,
                                                       /*postfix=*/builder.getUnitAttr()));
        default:
            // `++ --` are the complete set of TS postfix-unary operators, both handled above;
            // fail cleanly instead of crashing if that ever stops being true.
            emitError(location) << TSLANG_CODE(20467) << "unsupported postfix unary operator";
            return ValueOrLogicalResult(mlir::failure());
        }
    }

    // A branch of `c ? f : g` that is a function of untyped parameters (`function (n) { ... }`), with nothing that
    // receives the result to give them types: instantiated with `any`, as a `let` given one is. Left generic, the
    // merge was a generic value ("variable 'f' is referencing generic type"). Made inside the branch it is in.
    mlir::Value MLIRGenImpl::instantiateBranchFunction(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        if (!value || genContext.receiverType || !isGenericFunctionReference(value))
        {
            return value;
        }

        auto instantiated = instantiateGenericFunctionWithAny(location, value, genContext);
        if (instantiated.failed_or_no_value())
        {
            return value;
        }

        return V(instantiated);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ConditionalExpression conditionalExpressionAST, const GenContext &genContext)
    {
        auto location = loc(conditionalExpressionAST);
        auto typedOnly = std::exchange(typingConditionalBeside, false);
        auto typeOfBeside = [&](Expression expr, std::function<void(const GenContext &)> narrow) {
            typingConditionalBeside = stripParentheses(expr) == SyntaxKind::ConditionalExpression;
            auto type = evaluateSkippedBranch(expr, narrow, genContext);
            typingConditionalBeside = false;
            return type;
        };

        // condition
        auto condExpression = conditionalExpressionAST->condition;
        markTestedCondition(condExpression);
        auto result = mlirGen(condExpression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)

        auto condValue = V(result);

        // only the branch that runs is generated when the condition is known, see mlirGenSkippedBranch
        auto staticCondition = getStaticBoolean(condValue);
        if (!staticCondition.has_value() && isFalseByTypeOf(condExpression, genContext))
        {
            staticCondition = false;
        }

        if (condValue.getType() != getBooleanType())
        {
            CAST(condValue, location, getBooleanType(), condValue, genContext);
        }

        // detect value type
        // TODO: sync types for 'when' and 'else'

        auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{getVoidType()}, condValue, true);

        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        auto whenTrueExpression = conditionalExpressionAST->whenTrue;

        // a literal of integers beside a `number[]` is one too (arrayTypeBesideLiteral)
        GenContext whenTrueGenContext(genContext);
        if (!typedOnly && !staticCondition.has_value())
        {
            auto narrowTrue = [&](const GenContext &evalGenContext) {
                checkSafeCast(conditionalExpressionAST->condition, V(result), nullptr, evalGenContext);
            };
            auto narrowFalse = [&](const GenContext &evalGenContext) {
                ElseSafeCases safeCases;
                {
                    // (what it narrows for the true branch is undone: the name and its type)
                    SymbolTableScopeT varScope(symbolTable);
                    SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
                    checkSafeCast(conditionalExpressionAST->condition, V(result), &safeCases, evalGenContext);
                }

                addElseSafeCastStatements(safeCases, evalGenContext);
            };
            if (auto arrayType = arrayTypeBesideLiteral(
                    whenTrueExpression, [&]() { return typeOfBeside(whenTrueExpression, narrowTrue); },
                    [&]() { return typeOfBeside(conditionalExpressionAST->whenFalse, narrowFalse); }, genContext))
            {
                whenTrueGenContext.receiverType = arrayType;
            }
        }

        ElseSafeCases elseSafeCases;
        mlir::Value resultTrue;
        if (staticCondition.value_or(true))
        {
            // check if we do safe-cast here
            SymbolTableScopeT varScope(symbolTable);
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
            checkSafeCast(conditionalExpressionAST->condition, V(result), &elseSafeCases, genContext);
            typingConditionalBeside = typedOnly && stripParentheses(whenTrueExpression) == SyntaxKind::ConditionalExpression;
            auto result = mlirGen(whenTrueExpression, whenTrueGenContext);
            // a branch of no value (`c ? f() : 0` with `f(): void`, `c ? super() : 0`) is undefined, as in JavaScript
            // (the `ts.If` was left without a result: "'ts.If' op expects a non-empty block")
            if (!result.failed() && !result.value)
            {
                result = V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
            }

            if (!genContext.allowPartialResolve)
            {
                EXIT_IF_FAILED_OR_NO_VALUE(result)
            }

            resultTrue = V(result);
            // `c ? A : B` chooses between classes: their values, of `typeof A | typeof B`
            if (resultTrue)
            {
                auto classValue = classRefAsValue(location, resultTrue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(classValue)
                resultTrue = V(classValue);
                resultTrue = instantiateBranchFunction(location, resultTrue, genContext);
            }
        }
        else
        {
            resultTrue = mlirGenSkippedBranch(location, whenTrueExpression, [&](const GenContext &evalGenContext) {
                checkSafeCast(conditionalExpressionAST->condition, V(result), nullptr, evalGenContext);
            }, genContext);
        }

        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
        auto whenFalseExpression = conditionalExpressionAST->whenFalse;

        mlir::Value resultFalse;
        if (!staticCondition.value_or(false))
        {
            SymbolTableScopeT varScope(symbolTable);
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
            addElseSafeCastStatements(elseSafeCases, genContext);

            GenContext whenFalseGenContext(genContext);
            if (!typedOnly && resultTrue)
            {
                if (auto arrayType = arrayTypeBesideLiteral(
                        whenFalseExpression, [&]() { return typeOfBeside(whenFalseExpression, [](const GenContext &) {}); },
                        [&]() { return resultTrue.getType(); }, genContext))
                {
                    whenFalseGenContext.receiverType = arrayType;
                }
            }

            typingConditionalBeside = typedOnly && stripParentheses(whenFalseExpression) == SyntaxKind::ConditionalExpression;
            auto result2 = mlirGen(whenFalseExpression, whenFalseGenContext);
            if (!result2.failed() && !result2.value)
            {
                result2 = V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
            }

            if (!genContext.allowPartialResolve)
            {
                EXIT_IF_FAILED_OR_NO_VALUE(result2)
            }

            resultFalse = V(result2);
            if (resultFalse)
            {
                auto classValue = classRefAsValue(location, resultFalse, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(classValue)
                resultFalse = V(classValue);
                resultFalse = instantiateBranchFunction(location, resultFalse, genContext);
            }
        }
        else
        {
            resultFalse = mlirGenSkippedBranch(location, whenFalseExpression, [&](const GenContext &evalGenContext) {
                addElseSafeCastStatements(elseSafeCases, evalGenContext);
            }, genContext);
        }

        if (resultTrue && resultFalse)
        {
            // An array literal is an array here, as TypeScript has `i < 3 ? ["a"] : null` a
            // `string[] | null`: each branch makes its own. Left a `const_array | null`, the union had
            // to be cast to `string[] | null` by a generated function, whose narrowing of the literal
            // to an array was a copy given back outside the branch it was made in ("operand #0 does
            // not dominate this use").
            auto widenArrayLiteral = [&](mlir::Type type) {
                return isa<mlir_ts::ConstArrayType>(type) ? mth.removeConstType(type) : type;
            };
            auto trueType = widenArrayLiteral(resultTrue.getType());
            auto falseType = widenArrayLiteral(resultFalse.getType());

            // an empty array literal is an array of the other branch's elements: TypeScript has
            // `c ? [1] : []` a `number[]`. Left an `any[]`, the merge was a union `s32[] | any[]`
            // whose `for...of` read the array through the union's tag and crashed
            auto isEmptyArrayLiteral = [](mlir::Type type) {
                auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type);
                return constArrayType && constArrayType.getSize() == 0;
            };
            if (isEmptyArrayLiteral(resultFalse.getType()) && isa<mlir_ts::ArrayType>(trueType))
            {
                falseType = trueType;
            }
            else if (isEmptyArrayLiteral(resultTrue.getType()) && isa<mlir_ts::ArrayType>(falseType))
            {
                trueType = falseType;
            }
            auto defaultUnionType = getUnionType(location, trueType, falseType);
            auto merged = false;
            auto resultType = mth.findBaseType(trueType, falseType, merged, defaultUnionType);
            // an instance of a class and one of its base (`c ? shape : new Circle()`) is of the base, as in TypeScript
            auto baseOfClasses = [&](mlir::Type derived, mlir::Type base) {
                auto derivedClass = dyn_cast<mlir_ts::ClassType>(derived);
                auto baseClass = dyn_cast<mlir_ts::ClassType>(base);
                auto classInfo = derivedClass && baseClass ? getClassInfoByFullName(derivedClass.getName().getValue()) : ClassInfo::TypePtr();
                return classInfo && classInfo->hasBase(baseClass);
            };
            if (trueType != falseType)
            {
                resultType = baseOfClasses(trueType, falseType) ? falseType : baseOfClasses(falseType, trueType) ? trueType : resultType;
                // (and two classes of one base where that is wanted, `const s: Shape = c ? new Circle() : new Square()`)
                auto wanted = genContext.receiverType;
                if (wanted && baseOfClasses(trueType, wanted) && baseOfClasses(falseType, wanted))
                {
                    resultType = wanted;
                }
            }

            // two functions (`c ? f : g`): the one taking the most parameters, which the other is cast to; a union
            // of them could not be called ("not a function to call")
            if (auto commonFunctionType = getCommonFunctionType(trueType, falseType))
            {
                resultType = commonFunctionType;
            }

            // a union holding an object literal (`c ? null : { h, n }`, `null | {h, n}`) cannot be cast
            // to anything after the merge: no `typeof` tells a tuple apart. Given what receives it
            // (`Two | null`, a return or a declaration's type), each branch is cast to that instead
            // (or an optional one, `c ? undefined : { h, n }`: it boxes the literal only after the merge)
            // (a literal that holds a function is an object of its fields: `c ? { run: (a) => a + 1 } : { run: (a) => a }` was a
            // union of two, and the object was taken for the interface itself, #2900)
            auto isMadeOfFields = [](mlir::Type type) {
                auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
                return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type)
                       || (objectType && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectStorageType>(objectType.getStorageType()));
            };
            auto unionHoldsTuple = [&](mlir::Type type) {
                if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
                {
                    return isMadeOfFields(optionalType.getElementType());
                }

                auto unionType = dyn_cast<mlir_ts::UnionType>(type);
                return unionType && llvm::any_of(unionType.getTypes(), isMadeOfFields);
            };
            // Only a receiver that is an interface, or one of several (`c ? { href } : { type }` given to an `A | B`), with null or
            // undefined: the receiver type reaches
            // nested expressions too (`(c ? undefined : { n: 1 })?.n` given to a `number`), where the
            // `?:` is not what is received
            auto interfaceReceiver = [&](mlir::Type type) {
                if (!type)
                {
                    return false;
                }

                type = mth.stripOptionalType(type);
                if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
                {
                    auto members = llvm::make_filter_range(unionType.getTypes(), [](mlir::Type subType) {
                        return !isa<mlir_ts::NullType, mlir_ts::UndefinedType>(subType); });
                    return !members.empty() && llvm::all_of(members, llvm::IsaPred<mlir_ts::InterfaceType>);
                }

                return isa<mlir_ts::InterfaceType>(type);
            };
            if (interfaceReceiver(genContext.receiverType) && unionHoldsTuple(resultType))
            {
                resultType = genContext.receiverType;
            }

            // (`c ? ["ok", 1] : ["err", "x"]` given to a union of tuples: each is one of its members already)
            if (auto receiverUnion = dyn_cast_if_present<mlir_ts::UnionType>(
                    genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type());
                receiverUnion && trueType != falseType && isa<mlir_ts::TupleType>(trueType) && isa<mlir_ts::TupleType>(falseType)
                && llvm::is_contained(receiverUnion.getTypes(), trueType) && llvm::is_contained(receiverUnion.getTypes(), falseType))
            {
                resultType = receiverUnion;
            }

            // (`n > 0 ? { ok: true, v } : { ok: false, e }` given to a union of those object types, or null: each branch makes
            // the object. Merged as records, a second choice made the objects of them, and -mm=own saw no owner, #2847)
            if (auto receiverUnion = dyn_cast_if_present<mlir_ts::UnionType>(
                    genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type());
                receiverUnion && resultType != genContext.receiverType)
            {
                auto fieldNames = [&](mlir::Type type) {
                    llvm::SmallVector<mlir_ts::FieldInfo> fields;
                    llvm::SmallVector<mlir::Attribute> names;
                    if (mlir::succeeded(mth.getFields(type, fields, true)))
                    {
                        llvm::transform(fields, std::back_inserter(names), [](auto &field) { return field.id; });
                    }

                    return names;
                };
                auto hasTuple = false;
                auto hasNumber = false;
                auto isMember = [&](mlir::Type type) {
                    if (type == genContext.receiverType || type == receiverUnion || llvm::is_contained(receiverUnion.getTypes(), type)
                        || (isa<mlir_ts::UndefinedType>(type) && isa<mlir_ts::OptionalType>(genContext.receiverType)))
                    {
                        return true;
                    }

                    if (!isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type))
                    {
                        // (`k ? t : 5` for a `string | number`: merged as `string | 5`, a call made it the target's)
                        auto base = mth.stripLiteralType(type);
                        hasNumber = hasNumber || mth.isNumericType(base);
                        return isa<mlir_ts::LiteralType>(type) && llvm::is_contained(receiverUnion.getTypes(), base)
                               || mth.isNumericType(base) && llvm::is_contained(receiverUnion.getTypes(), mlir_ts::NumberType::get(builder.getContext()));
                    }

                    hasTuple = true;
                    auto names = fieldNames(type);
                    return !names.empty() && llvm::any_of(receiverUnion.getTypes(), [&](mlir::Type member) {
                        auto objectType = dyn_cast<mlir_ts::ObjectType>(member);
                        return objectType && isa<mlir_ts::TupleType>(objectType.getStorageType()) && fieldNames(objectType.getStorageType()) == names;
                    });
                };
                auto trueIsMember = isMember(trueType);
                auto falseIsMember = isMember(falseType);
                if (trueIsMember && falseIsMember && (hasTuple || (hasNumber && isa<mlir_ts::UnionType>(resultType))))
                {
                    resultType = genContext.receiverType;
                }
            }

            ifOp.getResult(0).setType(resultType);

            // The array a branch makes of its literal is a new block, and the branch hands it out
            // with a reference of its own, as `new C()` is (markFreshBlockOwned): the `ts.If` then
            // carries one reference whichever branch ran (consumeConditionalResults), and -mm=own
            // sees the merge as fresh rather than as two values neither of which owns it.
            // (A literal whose element type the receiver gave is built as an array already.)
            auto arrayOfLiteral = [&](mlir::Value value) -> mlir::Value {
                auto array = value;
                if (isa<mlir_ts::ConstArrayType>(value.getType()))
                {
                    // an empty literal is made an array of the merged type's elements directly
                    auto arrayType = isEmptyArrayLiteral(value.getType()) && isa<mlir_ts::ArrayType>(resultType)
                        ? resultType
                        : mth.removeConstType(value.getType());
                    auto result = cast(location, arrayType, value, genContext);
                    if (result.failed_or_no_value())
                    {
                        return mlir::Value();
                    }

                    array = V(result);
                }
                else if (!value.getDefiningOp<mlir_ts::CreateArrayOp>())
                {
                    return value;
                }

                auto *definingOp = array.getDefiningOp();
                if (compileOptions.tracksOwnership() && definingOp && !definingOp->hasAttr(OWNED_RESULT_ATTR_NAME))
                {
                    builder.create<mlir_ts::RetainOp>(location, array);
                    definingOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                }

                return array;
            };

            // -mm=rc: so is a tuple a branch makes (`c ? ["ok", s + "!"] : ["err", n]`): what it holds was given back at the
            // end of the branch, and the tuple outside it held freed memory
            auto ownTupleOfBranch = [&](mlir::Value value) {
                auto castOp = value.getDefiningOp<mlir_ts::CastOp>();
                if (castOp && isa<mlir_ts::UnionType, mlir_ts::OptionalType>(castOp.getType()))
                {
                    value = castOp.getIn();
                }
                else if (auto optionalValueOp = value.getDefiningOp<mlir_ts::OptionalValueOp>())
                {
                    value = optionalValueOp.getIn();
                }

                auto tupleOp = value.getDefiningOp<mlir_ts::CreateTupleOp>();
                // -mm=own: a string read from a place is copied where it is kept, and the tuple keeps it (a parameter's in
                // one branch, `c ? [s + "!", "k" + s] : [s + "?", s]`, was moved into it by the function's signature and not
                // by its body, which freed it too, #1661)
                // The tuple is made of its elements, or filled by a store of each (a literal of a declared type)
                if (compileOptions.memoryModel == MemoryModelOwn)
                {
                    auto copyRead = [&](mlir::OpOperand &operand) {
                        auto element = operand.get();
                        if (isa<mlir_ts::StringType>(element.getType()) && element.getDefiningOp<mlir_ts::LoadOp>())
                        {
                            mlir::OpBuilder::InsertionGuard guard(builder);
                            builder.setInsertionPoint(operand.getOwner());
                            operand.set(builder.create<mlir_ts::StringCopyOp>(location, element.getType(), element));
                        }
                    };

                    auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
                    auto filled = loadOp && isa<mlir_ts::TupleType>(loadOp.getType())
                        ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                    if (tupleOp)
                    {
                        for (auto &operand : tupleOp->getOpOperands()) copyRead(operand);
                    }
                    else if (filled && filled->getBlock() == loadOp->getBlock() && filled.getInitializer()
                             && isa<mlir_ts::ConstTupleType>(filled.getInitializer().getType()))
                    {
                        for (auto *user : llvm::to_vector(filled->getUsers()))
                        {
                            auto propertyRefOp = dyn_cast<mlir_ts::PropertyRefOp>(user);
                            if (!propertyRefOp) continue;
                            for (auto *propertyUser : llvm::to_vector(propertyRefOp->getUsers()))
                            {
                                if (auto storeOp = dyn_cast<mlir_ts::StoreOp>(propertyUser)) copyRead(storeOp.getValueMutable());
                            }
                        }
                    }
                }

                if (compileOptions.isRefCounted() && compileOptions.memoryModel != MemoryModelOwn && tupleOp
                    && !tupleOp->hasAttr(OWNED_RESULT_ATTR_NAME) && mth.ownsHeapMemory(location, value.getType()))
                {
                    // taken over before it is made: what was made for it is given back right after its last use, which this is
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    builder.setInsertionPoint(tupleOp);
                    mlirGenRetainCaptured(location, tupleOp->getOperands());
                    tupleOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                }
            };

            auto falseArray = arrayOfLiteral(resultFalse);
            if (!falseArray)
            {
                return mlir::failure();
            }

            CAST_A(falseRes, location, resultType, falseArray, genContext)
            ownTupleOfBranch(falseRes);
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{falseRes});

            // finish type of IfOp and WhenTrue clause
            builder.setInsertionPointToEnd(&ifOp.getThenRegion().back());

            auto trueArray = arrayOfLiteral(resultTrue);
            if (!trueArray)
            {
                return mlir::failure();
            }

            CAST_A(trueRes, location, resultType, trueArray, genContext);
            ownTupleOfBranch(trueRes);
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{trueRes});
        }
        else
        {
            // to support partial result
            auto partialResult = resultTrue ? resultTrue : resultFalse;
            if (!partialResult)
            {
                return mlir::failure();
            }

            // (each branch gives a value, the one not known too: what reads the choice's branches found an empty one, and
            // `const h = c ? nope : g` of an unknown name crashed the compiler, #2969)
            auto partialType = partialResult.getType();
            ifOp.getResult(0).setType(partialType);
            for (auto [region, branchResult] : {std::make_pair(&ifOp.getThenRegion(), resultTrue), std::make_pair(&ifOp.getElseRegion(), resultFalse)})
            {
                builder.setInsertionPointToEnd(&region->back());
                builder.create<mlir_ts::ResultOp>(
                    location, mlir::ValueRange{branchResult ? branchResult : V(builder.create<mlir_ts::UndefOp>(location, partialType))});
            }
        }

        builder.setInsertionPointAfter(ifOp);

        return ifOp.getResult(0);
    }

    // JavaScript's ToUint8Clamp, a Uint8ClampedArray's write: into 0..255, rounded half to even, NaN 0. Generic (as
    // the Math helpers), so that it is made where it is used: a function made while a kernel was only looked at
    // (evaluate) is not kept, though its name would be
    static const char *U8_CLAMP_HELPER_SOURCE =
        "function __u8_clamp<TU8Clamp = int>(__v: number): number {\n"
        "    if (!(__v > 0)) return 0;\n"
        "    if (__v >= 255) return 255;\n"
        "    const __f = call_intrinsic<number>(\"llvm.floor\", __v);\n"
        "    const __h = __f + 0.5;\n"
        "    if (__v > __h) return __f + 1;\n"
        "    if (__v < __h) return __f;\n"
        "    return call_intrinsic<number>(\"llvm.floor\", __f * 0.5) * 2 == __f ? __f : __f + 1;\n"
        "}\n";

    // whether `target` is an element of the current @kernel's Uint8ClampedArray parameter (`a[i]`)
    static bool isClampedElement(Expression target, const std::map<std::string, std::set<std::string>> &clamped,
                                 const GenContext &genContext)
    {
        if (clamped.empty() || !genContext.funcOp || target != SyntaxKind::ElementAccessExpression)
        {
            return false;
        }

        auto base = target.as<ElementAccessExpression>()->expression;
        if (base != SyntaxKind::Identifier)
        {
            return false;
        }

        auto funcOp = genContext.funcOp;
        auto found = clamped.find(funcOp.getName().str());
        return found != clamped.end() && found->second.count(MLIRHelper::getName(base.as<Identifier>())) > 0;
    }

    // A write to an element of a kernel's Uint8ClampedArray (a u8[] there) is clamped, as JavaScript's: `a[i] = v`
    // is `a[i] = .u8_clamp(v)`, `a[i] += v` is `a[i] = .u8_clamp(a[i] + v)` (docs/gpu.md). The write itself is
    // then as any element's, its checks included.
    ValueOrLogicalResult MLIRGenImpl::mlirGenClampedWrite(BinaryExpression binaryExpressionAST,
                                                          const GenContext &genContext)
    {
        auto location = loc(binaryExpressionAST);
        if (!ensureSourceHelper(location, "u8_clamp", U8_CLAMP_HELPER_SOURCE, genContext))
        {
            return mlir::failure();
        }

        auto opCode = (SyntaxKind)binaryExpressionAST->operatorToken;
        MLIRLogicHelper::isNeededToSaveData(opCode);
        NodeFactory nf(NodeFactoryFlags::None);
        Expression value = binaryExpressionAST->right;
        if (opCode != SyntaxKind::EqualsToken)
        {
            value = nf.createBinaryExpression(binaryExpressionAST->left, nf.createToken(opCode), value);
            value->pos = binaryExpressionAST->pos;
            value->_end = binaryExpressionAST->_end;
        }

        NodeArray<Expression> arguments;
        arguments.push_back(value);
        auto clamp = nf.createCallExpression(nf.createIdentifier(S(".u8_clamp")), undefined, arguments);
        clamp->pos = binaryExpressionAST->pos;
        clamp->_end = binaryExpressionAST->_end;
        auto assignment =
            nf.createBinaryExpression(binaryExpressionAST->left, nf.createToken(SyntaxKind::EqualsToken), clamp);
        assignment->pos = binaryExpressionAST->pos;
        assignment->_end = binaryExpressionAST->_end;
        return mlirGen(assignment.as<BinaryExpression>(), genContext);
    }

    // `++a[i]`, `a[i]--` and the rest on a kernel's Uint8ClampedArray: `a[i] += 1` (or -= 1), clamped; the value is
    // the element after (prefix) or before (postfix)
    ValueOrLogicalResult MLIRGenImpl::mlirGenClampedStep(Expression operand, SyntaxKind opCode, bool prefix, Node at,
                                                         const GenContext &genContext)
    {
        mlir::Value before;
        if (!prefix)
        {
            auto read = mlirGen(operand, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(read)
            before = V(read);
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto step = nf.createBinaryExpression(
            operand,
            nf.createToken(opCode == SyntaxKind::PlusPlusToken ? SyntaxKind::PlusEqualsToken : SyntaxKind::MinusEqualsToken),
            nf.createNumericLiteral(S("1")));
        step->pos = at->pos;
        step->_end = at->_end;
        auto written = mlirGen(step.as<BinaryExpression>(), genContext);
        EXIT_IF_FAILED(written)
        if (prefix)
        {
            return mlirGen(operand, genContext);
        }

        return before;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(BinaryExpression binaryExpressionAST, const GenContext &genContext)
    {
        auto location = loc(binaryExpressionAST);

        auto opCode = (SyntaxKind)binaryExpressionAST->operatorToken;
        // `xs = t` of a tuple and an `xs: readonly T[]`
        if (opCode == SyntaxKind::EqualsToken && isReadonlyArrayPlace(binaryExpressionAST->left))
        {
            if (auto array = tupleAsReadonlyArray(binaryExpressionAST->right, genContext);
                array.operator->() != binaryExpressionAST->right.operator->())
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto assignment = nf.createBinaryExpression(binaryExpressionAST->left, binaryExpressionAST->operatorToken, array);
                assignment->pos = binaryExpressionAST->pos;
                assignment->_end = binaryExpressionAST->_end;
                assignment->parent = binaryExpressionAST->parent;
                return mlirGen(assignment.as<BinaryExpression>(), genContext);
            }
        }

        if (opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::EqualsEqualsToken
            || opCode == SyntaxKind::ExclamationEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
        {
            markTested(binaryExpressionAST->left, isLiteralOrNullish(binaryExpressionAST->right) ? TestedAs::Any : TestedAs::Nullish);
            markTested(binaryExpressionAST->right, isLiteralOrNullish(binaryExpressionAST->left) ? TestedAs::Any : TestedAs::Nullish);
        }

        // -mm=own: `o.run === undefined` of an optional function member is `!o.run`, which only looks at the member: compared as
        // a value, the function took the object ("'o' is used here after its value was moved", #1620)
        auto isEqual = opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::EqualsEqualsToken;
        if (compileOptions.memoryModel == MemoryModelOwn
            && (isEqual || opCode == SyntaxKind::ExclamationEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
            && binaryExpressionAST->left == SyntaxKind::PropertyAccessExpression)
        {
            auto right = binaryExpressionAST->right;
            auto loose = opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken;
            auto isMissing = (right == SyntaxKind::Identifier && MLIRHelper::getName(right.as<Identifier>()) == UNDEFINED_NAME)
                || (loose && right == SyntaxKind::NullKeyword);
            auto memberType = isMissing
                ? dyn_cast_if_present<mlir_ts::OptionalType>(evaluate(binaryExpressionAST->left, genContext)) : mlir_ts::OptionalType();
            if (memberType && mth.isAnyFunctionType(memberType.getElementType()))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto negate = [&](Expression operand) -> Expression {
                    auto negated = nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::ExclamationToken), operand);
                    negated->pos = binaryExpressionAST->pos;
                    negated->_end = binaryExpressionAST->_end;
                    return negated.as<Expression>();
                };
                auto missing = negate(binaryExpressionAST->left);
                return mlirGen(isEqual ? missing : negate(missing), genContext);
            }
        }

        // a write to a kernel's Uint8ClampedArray: clamped (once: the rewritten write's value is the clamp's call)
        if (isClampedElement(binaryExpressionAST->left, gpuClampedParams, genContext))
        {
            auto right = binaryExpressionAST->right;
            auto isClampCall = opCode == SyntaxKind::EqualsToken && right == SyntaxKind::CallExpression &&
                               right.as<CallExpression>()->expression == SyntaxKind::Identifier &&
                               MLIRHelper::getName(right.as<CallExpression>()->expression.as<Identifier>()) == ".u8_clamp";
            // `=`, or a compound one (`+=`: isNeededToSaveData says, for those only)
            auto assigns = opCode;
            if (!isClampCall && (opCode == SyntaxKind::EqualsToken || MLIRLogicHelper::isNeededToSaveData(assigns)))
            {
                return mlirGenClampedWrite(binaryExpressionAST, genContext);
            }
        }

        auto saveResult = MLIRLogicHelper::isNeededToSaveData(opCode);

        auto leftExpression = binaryExpressionAST->left;
        auto rightExpression = binaryExpressionAST->right;

        // `a &&= b`, `a ||= b`, `a ??= b`: assigned only where `a` does not decide
        if (saveResult && (opCode == SyntaxKind::AmpersandAmpersandToken || opCode == SyntaxKind::BarBarToken ||
                           opCode == SyntaxKind::QuestionQuestionToken))
        {
            auto result = mlirGenLogicalAssignment(binaryExpressionAST, opCode, genContext);
            if (!result.failed())
            {
                widenWrittenNames(location, {Node(binaryExpressionAST)}, genContext);
            }

            return result;
        }

        // the right side of `a && b` may not have run: what it writes is read from its place after it
        auto widenAfter = [&](ValueOrLogicalResult result) {
            if (!result.failed())
            {
                widenWrittenNames(location, {Node(rightExpression)}, genContext);
            }

            return result;
        };

        if (opCode == SyntaxKind::AmpersandAmpersandToken || opCode == SyntaxKind::BarBarToken)
        {
            return widenAfter(mlirGenAndOrLogic(binaryExpressionAST, genContext,
                                                opCode == SyntaxKind::AmpersandAmpersandToken, saveResult));
        }

        if (opCode == SyntaxKind::QuestionQuestionToken)
        {
            return widenAfter(mlirGenQuestionQuestionLogic(binaryExpressionAST, saveResult, genContext));
        }

        if (opCode == SyntaxKind::InKeyword)
        {
            return mlirGenInLogic(binaryExpressionAST, genContext);
        }

        if (opCode == SyntaxKind::InstanceOfKeyword)
        {
            // (it asks the object, and runs no code of the program's but a `[Symbol.hasInstance]`)
            auto codeRunBefore = codeRunCount;
            auto isInstance = mlirGenInstanceOfLogic(binaryExpressionAST, genContext);
            if (!runsCode(binaryExpressionAST) && !accessorNames.contains(".hasInstance"))
            {
                codeRunCount = codeRunBefore;
            }

            return isInstance;
        }

        if (auto compared = constructorCompare(binaryExpressionAST, genContext))
        {
            return *compared;
        }

        if (opCode == SyntaxKind::EqualsToken)
        {
            return mlirGenSaveLogic(binaryExpressionAST, genContext);
        }

        if (opCode == SyntaxKind::PlusToken && !genContext.allowConstEval)
        {
            if (auto distributed = plusOverCondition(binaryExpressionAST, genContext))
            {
                return mlirGen(distributed, genContext);
            }
        }

        // `a + "-" + b + "!"`: one string built for the whole chain, not one per `+`
        if (opCode == SyntaxKind::PlusToken && !genContext.allowConstEval
            && leftExpression == SyntaxKind::BinaryExpression
            && (SyntaxKind)leftExpression.as<BinaryExpression>()->operatorToken == SyntaxKind::PlusToken)
        {
            return mlirGenPlusChain(binaryExpressionAST, genContext);
        }

        auto result = mlirGen(leftExpression, genContext);
        if (opCode == SyntaxKind::CommaToken)
        {
            //in case of "comma" op the result of left op can be "nothing"
            EXIT_IF_FAILED(result)
        }
        else
        {
            EXIT_IF_FAILED_OR_NO_VALUE(result)    
        }

        auto leftExpressionValue = V(result);
        // `(assert(x !== undefined), x)`: the assertion narrows what comes after it
        // (only there: the scopes end with the comma expression)
        std::optional<SymbolTableScopeT> assertionScope;
        std::optional<SafeTypesMapScopeT> assertionSafeTypesScope;
        if (opCode == SyntaxKind::CommaToken)
        {
            assertionScope.emplace(symbolTable);
            assertionSafeTypesScope.emplace(safeTypesMap);
            narrowByAssertionCall(leftExpression, leftExpressionValue, genContext);
        }

        auto result2 = mlirGen(rightExpression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result2)
        auto rightExpressionValue = V(result2);

        // `"" + null`: null's text (#1549)
        if (opCode == SyntaxKind::PlusToken)
        {
            auto nullAsText = [&](mlir::Value &value, mlir::Value other) {
                if (isa<mlir_ts::NullType>(value.getType()) && isa<mlir_ts::StringType>(mth.stripLiteralType(other.getType())))
                {
                    value = builder.create<mlir_ts::ConstantOp>(location, getStringType(), getStringAttr("null"));
                }
            };
            nullAsText(leftExpressionValue, rightExpressionValue);
            nullAsText(rightExpressionValue, leftExpressionValue);
        }

        // `typeof x === "name"` where x has a type known at compile time: the descriptor's name is
        // known now, and the run-time compare is a plain string compare, so fold it. The boolean
        // literal lets `if` skip a branch that can never run - in a generic specialised for an array,
        // such a branch can hold casts an array cannot take, which crash LLVM lowering.
        // (a `typeof x` written in the comparison was made for it alone. One a `const` names is read again: freed after the
        // first comparison, the next one crashed, #2887)
        auto dropDescriptors = [&]() {
            for (auto &[side, value] : {std::pair(leftExpression, leftExpressionValue), std::pair(rightExpression, rightExpressionValue)})
            {
                auto descriptorOp = stripParentheses(side) == SyntaxKind::TypeOfExpression ? value.getDefiningOp<mlir_ts::TypeDescriptorOp>()
                                                                                         : mlir_ts::TypeDescriptorOp();
                if (descriptorOp && descriptorOp->use_empty())
                {
                    descriptorOp->erase();
                }
            }
        };

        if (auto compared = typeOfCompareByKind(location, opCode, leftExpression, leftExpressionValue, rightExpression,
                                                rightExpressionValue, genContext))
        {
            dropDescriptors();
            return *compared;
        }

        if (auto folded = foldStaticTypeOfCompare(location, opCode, leftExpressionValue, rightExpressionValue))
        {
            dropDescriptors();
            return *folded;
        }

        // check if const expr.
        if (genContext.allowConstEval)
        {
            LLVM_DEBUG(llvm::dbgs() << "Evaluate const: '" << leftExpressionValue << "' and '" << rightExpressionValue << "'\n";);

            auto leftConstOp = dyn_cast<mlir_ts::ConstantOp>(leftExpressionValue.getDefiningOp());
            auto rightConstOp = dyn_cast<mlir_ts::ConstantOp>(rightExpressionValue.getDefiningOp());
            if (leftConstOp && rightConstOp)
            {
                // try to evaluate
                return evaluateBinaryOp(location, opCode, leftConstOp, rightConstOp, genContext);
            }
        }

        if (!saveResult)
        {
            if (auto folded = foldConstantBinary(location, opCode, leftExpressionValue, rightExpressionValue))
            {
                return *folded;
            }
        }

        mlir::Type computedType;
        auto computed = mlirGenBinaryValues(location, opCode, leftExpressionValue, rightExpressionValue, genContext, saveResult, &computedType);
        // `x += 1` of a narrowed name: narrowed to what it was given, as `x = x + 1` is
        if (saveResult && computed.value && leftExpression == SyntaxKind::Identifier)
        {
            renarrowAfterAssignment(location, MLIRHelper::getName(leftExpression.as<Identifier>()), leftExpressionValue,
                                    computedType ? computedType : computed.value.getType(), genContext);
        }

        if (saveResult && computed.value)
        {
            auto safeCastOp = leftExpressionValue.getDefiningOp<mlir_ts::SafeCastOp>();
            renarrowPlaceAfterAssignment(leftExpression, safeCastOp ? safeCastOp.getValue().getType() : leftExpressionValue.getType(),
                                         computedType ? computedType : computed.value.getType(), genContext);
        }

        return computed;
    }

    // `a + "-" + b + "!"` built as one string: `+` groups from the left, so as separate operations
    // every `+` allocated a string, copied what the one before built and left it to be given back
    // (three allocations here), and `"c" + "d"` in `"a" + b + "c" + "d"` were never two constants
    // side by side to fold.
    //
    // The operands are generated from the left, as before. Up to the first string the `+`s are what
    // they always were, so `1 + 2 + "x"` still adds before it concatenates ("3x"). From there each
    // string, number, integer or boolean is converted to a string as `"a" + x` converts it (a
    // run of constants merged into one constant), and the run ends in one StringConcat, as a
    // template literal does. An operand of any other type (any, a union, an object) ends the run:
    // the string built so far and that operand go through the `+` they always did.
    // `(s ? s + "," : "") + x` is `s ? s + "," + x : "" + x`, in JavaScript too, whatever the values are: the text is copied
    // once, and `s = ...` of it can make `s` longer in place (textAssignedByCondition, #2708). Only where one of the two starts
    // with a text that is added to, and what is added after them is short, as it is made twice. Null where it is not that.
    Expression MLIRGenImpl::plusOverCondition(BinaryExpression root, const GenContext &genContext)
    {
        auto isPlus = [](Expression expression) {
            return expression == SyntaxKind::BinaryExpression
                && (SyntaxKind)expression.as<BinaryExpression>()->operatorToken == SyntaxKind::PlusToken;
        };
        SmallVector<BinaryExpression> chain{root};
        auto first = stripParentheses(root->left);
        while (isPlus(first))
        {
            chain.push_back(first.as<BinaryExpression>());
            first = stripParentheses(chain.back()->left);
        }

        if (first != SyntaxKind::ConditionalExpression)
        {
            return {};
        }

        auto condition = first.as<ConditionalExpression>();
        auto isGrown = [&](Expression branch) {
            auto text = textAddedTo(branch);
            return text && isa_and_nonnull<mlir_ts::StringType>(evaluate(text, genContext));
        };
        const auto maxNodes = 24u;
        auto nodes = 0u;
        auto isShort = llvm::all_of(chain, [&](BinaryExpression plus) { return isPlainShort(plus->right, nodes, maxNodes); });
        if (!isShort || (!isGrown(condition->whenTrue) && !isGrown(condition->whenFalse)))
        {
            return {};
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = root->pos;
            node->_end = root->_end;
            return node;
        };
        auto added = [&](Expression branch) {
            branch = stripParentheses(branch);
            for (auto plus : llvm::reverse(chain))
            {
                branch = placed(nf.createBinaryExpression(branch, nf.createToken(SyntaxKind::PlusToken), plus->right)).as<Expression>();
            }

            return branch;
        };
        return placed(nf.createConditionalExpression(condition->condition, nf.createToken(SyntaxKind::QuestionToken),
                                                     added(condition->whenTrue), nf.createToken(SyntaxKind::ColonToken),
                                                     added(condition->whenFalse))).as<Expression>();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPlusChain(BinaryExpression root, const GenContext &genContext)
    {
        SmallVector<Expression> operands;
        SmallVector<BinaryExpression> plusNodes;
        collectPlusChain(root, operands, plusNodes);

        auto stringType = getStringType();
        auto baseType = [](mlir::Type type) {
            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
            {
                return literalType.getElementType();
            }

            return type;
        };
        auto isString = [&](mlir::Value value) { return isa<mlir_ts::StringType>(baseType(value.getType())); };
        auto isPart = [&](mlir::Value value) {
            auto type = baseType(value.getType());
            if (auto intType = dyn_cast<mlir::IntegerType>(type))
            {
                return intType.getWidth() > 1;
            }

            return isa<mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::NullType>(type);
        };

        // the run being built: string values, constant text not yet given a value
        SmallVector<mlir::Value> parts;
        std::string pendingText;
        auto hasPendingText = false;
        auto flushText = [&](mlir::Location location) {
            if (hasPendingText)
            {
                parts.push_back(builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(pendingText)));
                pendingText.clear();
                hasPendingText = false;
            }
        };

        auto addPart = [&](mlir::Location location, mlir::Value value) -> mlir::LogicalResult {
            // `"" + null` (#1549)
            if (isa<mlir_ts::NullType>(value.getType()))
            {
                pendingText += "null";
                hasPendingText = true;
                return mlir::success();
            }

            if (auto constantOp = foldableConstant(value))
            {
                if (auto text = constantAsJSString(constantOp))
                {
                    pendingText += *text;
                    hasPendingText = true;
                    return mlir::success();
                }
            }

            flushText(location);
            if (value.getType() != stringType)
            {
                MLIRValueGuard<bool> textGuard(inTextConversion, true);
                CAST(value, location, stringType, value, genContext);
            }

            parts.push_back(value);
            return mlir::success();
        };

        auto inRun = false;
        auto finishRun = [&](mlir::Location location) -> mlir::Value {
            inRun = false;
            if (parts.empty())
            {
                auto text = pendingText;
                pendingText.clear();
                hasPendingText = false;
                return mlirGenFoldedString(location, text);
            }

            flushText(location);
            auto concatValue =
                builder.create<mlir_ts::StringConcatOp>(location, stringType, mlir::ArrayRef<mlir::Value>{parts});
            parts.clear();

            // a new string, as `"a" + b` builds: its receiver takes it over, or it is given back at
            // the end of the block
            markFreshBlockOwned(location, concatValue);
            return concatValue;
        };

        auto result = mlirGen(operands.front(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        mlir::Value acc = V(result);

        for (auto index = 1u; index < operands.size(); index++)
        {
            auto location = loc(plusNodes[index - 1]);

            auto operandResult = mlirGen(operands[index], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(operandResult)
            auto value = V(operandResult);

            if (inRun)
            {
                if (isPart(value))
                {
                    if (mlir::failed(addPart(location, value)))
                    {
                        return mlir::failure();
                    }

                    continue;
                }

                acc = finishRun(location);
            }
            else if (isPart(acc) && isPart(value) && (isString(acc) || isString(value)))
            {
                inRun = true;
                if (mlir::failed(addPart(location, acc)) || mlir::failed(addPart(location, value)))
                {
                    return mlir::failure();
                }

                continue;
            }

            if (auto folded = foldConstantBinary(location, SyntaxKind::PlusToken, acc, value))
            {
                acc = V(*folded);
                continue;
            }

            auto stepResult = mlirGenBinaryValues(location, SyntaxKind::PlusToken, acc, value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(stepResult)
            acc = V(stepResult);
        }

        if (inRun)
        {
            acc = finishRun(loc(root));
        }

        return V(acc);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenBinaryValues(mlir::Location location, SyntaxKind opCode, mlir::Value leftExpressionValue,
                                                          mlir::Value rightExpressionValue, const GenContext &genContext,
                                                          bool saveResult, mlir::Type *computedType)
    {
        // a @value value is copied wherever it goes: two of them have no identity to compare, and
        // comparing their fields here would answer differently from the TypeScript program. So also
        // when either may be missing (`T | null`), and against anything else: only null and
        // undefined are compared with one
        auto isNullish = [](mlir::Value value) { return isa<mlir_ts::NullType, mlir_ts::UndefinedType>(value.getType()); };
        if ((opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken
             || opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
            && leftExpressionValue && rightExpressionValue
            && (MLIRTypeHelper::holdsValueType(leftExpressionValue.getType()) || MLIRTypeHelper::holdsValueType(rightExpressionValue.getType()))
            && !isNullish(leftExpressionValue) && !isNullish(rightExpressionValue))
        {
            emitError(location) << TSLANG_CODE(20468) << "a @" VALUE_DECORATOR " type has no identity; compare its fields";
            return mlir::failure();
        }

        // a class compared (`token === C`): by its value, the class it names; a bare class reference has
        // nothing to lower to
        if ((opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken
             || opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
            && leftExpressionValue && rightExpressionValue)
        {
            for (auto *operand : {&leftExpressionValue, &rightExpressionValue})
            {
                if ((*operand).getDefiningOp<mlir_ts::ClassRefOp>())
                {
                    auto classValue = classRefAsClassValue(location, *operand, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(classValue)
                    *operand = V(classValue);
                }
            }
        }

        // `unknown | null` (`any | null`) is the box alone, its null a box of null: compared as the box it is (its pointer
        // compared with null was never null - `u === null` was false)
        if ((opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken
             || opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
            && leftExpressionValue && rightExpressionValue)
        {
            for (auto *operand : {&leftExpressionValue, &rightExpressionValue})
            {
                mlir::Type baseType;
                if (auto unionType = dyn_cast<mlir_ts::UnionType>((*operand).getType());
                    unionType && !mth.isUnionTypeNeedsTag(location, unionType, baseType)
                    && isa_and_nonnull<mlir_ts::AnyType, mlir_ts::UnknownType>(baseType))
                {
                    mlir::Value box = builder.create<mlir_ts::GetValueFromUnionOp>(location, baseType, *operand);
                    *operand = isa<mlir_ts::AnyType>(baseType) ? box : builder.create<mlir_ts::CastOp>(location, getAnyType(), box);
                }
            }
        }

        if (auto folded = foldNullishCompare(location, opCode, leftExpressionValue, rightExpressionValue))
        {
            return *folded;
        }

        // an `unknown` is the `any` box it holds, compared as one: on the right of an `any` it was boxed again, so
        // `a === u` of the same box was false (TSLANG 169)
        if ((opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken
             || opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
            && leftExpressionValue && rightExpressionValue)
        {
            for (auto *operand : {&leftExpressionValue, &rightExpressionValue})
            {
                if (isa<mlir_ts::UnknownType>((*operand).getType()))
                {
                    *operand = builder.create<mlir_ts::CastOp>(location, getAnyType(), *operand);
                }
            }
        }

        // `b == "0"` of a boolean and a string: both as numbers, as JavaScript's `==` does (`false == "0"` is true, #1820).
        // It was false.
        if ((opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
            && leftExpressionValue && rightExpressionValue)
        {
            auto baseOf = [](mlir::Type t) {
                auto literalType = dyn_cast<mlir_ts::LiteralType>(t);
                return literalType ? literalType.getElementType() : t;
            };
            auto leftType = baseOf(leftExpressionValue.getType());
            auto rightType = baseOf(rightExpressionValue.getType());
            if ((isa<mlir_ts::BooleanType>(leftType) && isa<mlir_ts::StringType>(rightType))
                || (isa<mlir_ts::StringType>(leftType) && isa<mlir_ts::BooleanType>(rightType)))
            {
                CAST_A(leftNumber, location, getNumberType(), leftExpressionValue, genContext);
                CAST_A(rightNumber, location, getNumberType(), rightExpressionValue, genContext);
                leftExpressionValue = leftNumber;
                rightExpressionValue = rightNumber;
            }
        }

        // in every model but -mm=own an `object` is an `any` box (MLIRGenImpl::cast): compared as `any`, so by what the boxes
        // hold (`<object>c === c` is true; two boxes of one class object are the same object). Against null or
        // undefined it stays the pointer's test.
        if (compileOptions.memoryModel != MemoryModelOwn
            && (opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken
                || opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
            && leftExpressionValue && rightExpressionValue
            && !isNullish(leftExpressionValue) && !isNullish(rightExpressionValue))
        {
            auto isObjectOfAny = [](mlir::Type t) {
                auto objectType = dyn_cast<mlir_ts::ObjectType>(t);
                return objectType && isa<mlir_ts::AnyType>(objectType.getStorageType());
            };

            // a union or an optional holding one is compared member by member (binaryOpLogicForUnions)
            auto isUnionOrOptional = [](mlir::Type t) { return isa<mlir_ts::UnionType, mlir_ts::OptionalType>(t); };
            if ((isObjectOfAny(leftExpressionValue.getType()) || isObjectOfAny(rightExpressionValue.getType()))
                && !isUnionOrOptional(leftExpressionValue.getType()) && !isUnionOrOptional(rightExpressionValue.getType()))
            {
                CAST_A(leftAny, location, getAnyType(), leftExpressionValue, genContext);
                CAST_A(rightAny, location, getAnyType(), rightExpressionValue, genContext);
                leftExpressionValue = leftAny;
                rightExpressionValue = rightAny;
            }
        }

        if (auto folded = foldLiteralCompare(location, opCode, leftExpressionValue, rightExpressionValue))
        {
            return *folded;
        }

        // `s + 5` of an `s: string | null`: the text joined, or the null added as a 0 (an undefined as NaN), by what it holds.
        // The number was made a `string | null`, which nothing adds (#2720), and `1 + s` was typed a number
        if (opCode == SyntaxKind::PlusToken && leftExpressionValue && rightExpressionValue
            && isSumOfTextOrNothing(leftExpressionValue.getType(), rightExpressionValue.getType()))
        {
            auto sumResult = mlirGenSumOfTextOrNothing(location, leftExpressionValue, rightExpressionValue, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(sumResult)
            auto sum = V(sumResult);
            return saveResult ? mlirGenSaveLogicOneItem(location, leftExpressionValue, sum, genContext) : ValueOrLogicalResult(sum);
        }

        auto resultReturnUnions =
            binaryOpLogicForUnions(location, opCode, leftExpressionValue, rightExpressionValue, genContext);
        if (resultReturnUnions.value || resultReturnUnions.failed())
        {
            return resultReturnUnions;
        }

        auto resultReturnUnionAndValue =
            binaryOpLogicForUnionAndValue(location, opCode, leftExpressionValue, rightExpressionValue, genContext);
        if (resultReturnUnionAndValue.value || resultReturnUnionAndValue.failed())
        {
            return resultReturnUnionAndValue;
        }

        auto leftExpressionValueBeforeCast = leftExpressionValue;
        auto rightExpressionValueBeforeCast = rightExpressionValue;

        if (mlir::failed(unwrapForBinaryOp(location, opCode, leftExpressionValue, rightExpressionValue, genContext)))
        {
            return mlir::failure();
        }

        if (mlir::failed(instantiateGenericsForBinaryOp(location, leftExpressionValue, rightExpressionValue, genContext))) 
        {
            return mlir::failure();
        }

        // `a + 1` of an `any`: joined or added by what it holds, as two `any`s are - it was read as a number, "a" + 1 gave
        // NaN (#2117)
        auto besideNumber = false;
        // (the number it is written beside, as it is: where the `any` holds a number the two are added with no box
        // made for this one, #2489)
        mlir::Value writtenNumber;
        auto numberIsLeft = false;
        if (opCode == SyntaxKind::PlusToken && leftExpressionValue && rightExpressionValue)
        {
            // (a boolean is one in arithmetic: `e.message + true` was NaN, or refused where a string is asked, #2661. A null and
            // an undefined go the way of two `any`s, below)
            auto isNumber = [&](mlir::Type type) {
                type = mth.stripLiteralType(type);
                return mth.isNumericType(type) || isa<mlir_ts::BooleanType>(type);
            };
            for (auto [one, other] : {std::pair(&leftExpressionValue, &rightExpressionValue),
                                      std::pair(&rightExpressionValue, &leftExpressionValue)})
            {
                if (isa<mlir_ts::AnyType>((*one).getType()) && isa<mlir_ts::NullType, mlir_ts::UndefinedType>((*other).getType()))
                {
                    CAST_A(otherAny, location, getAnyType(), *other, genContext);
                    *other = otherAny;
                }
            }

            if (isa<mlir_ts::AnyType>(leftExpressionValue.getType()) && isNumber(rightExpressionValue.getType()))
            {
                writtenNumber = rightExpressionValue;
                besideNumber = true;
            }
            else if (isa<mlir_ts::AnyType>(rightExpressionValue.getType()) && isNumber(leftExpressionValue.getType()))
            {
                writtenNumber = leftExpressionValue;
                numberIsLeft = true;
                besideNumber = true;
            }
        }

        if (besideNumber)
        {
            auto anyValue = numberIsLeft ? rightExpressionValue : leftExpressionValue;
            auto resultAny = mlirGenAnyPlusNumber(location, anyValue, writtenNumber, numberIsLeft, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(resultAny)
            if (saveResult)
            {
                return mlirGenSaveLogicOneItem(location, leftExpressionValueBeforeCast, V(resultAny), genContext);
            }

            return resultAny;
        }

        // `a + b` of two `any`s: a string or a number - or a bigint - known at run time (mlirGenAnyPlusAny)
        if (opCode == SyntaxKind::PlusToken && leftExpressionValue && rightExpressionValue &&
            isa<mlir_ts::AnyType>(leftExpressionValue.getType())
            && isa<mlir_ts::AnyType>(rightExpressionValue.getType()))
        {
            auto resultAny = mlirGenAnyPlusAny(location, leftExpressionValue, rightExpressionValue, genContext, besideNumber);
            EXIT_IF_FAILED_OR_NO_VALUE(resultAny)
            if (saveResult)
            {
                return mlirGenSaveLogicOneItem(location, leftExpressionValueBeforeCast, V(resultAny), genContext);
            }

            return resultAny;
        }

        // `x + 1` of an `x: number | string` no narrowing told the type of - a generator's local, which an assignment does not
        // narrow (#2109): joined or added by what it holds, as two `any`s are
        if (opCode == SyntaxKind::PlusToken && leftExpressionValue && rightExpressionValue
            && isPrimitiveSumOfUnion(leftExpressionValue.getType(), rightExpressionValue.getType()))
        {
            CAST_A(leftAny, location, getAnyType(), leftExpressionValue, genContext);
            CAST_A(rightAny, location, getAnyType(), rightExpressionValue, genContext);
            auto sumAny = mlirGenAnyPlusAny(location, leftAny, rightAny, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(sumAny)
            SmallVector<mlir::Type> sumTypes{getNumberType(), getStringType()};
            auto sumType = getUnionType(sumTypes);
            CAST_A(sum, location, sumType, V(sumAny), genContext);
            if (saveResult)
            {
                return mlirGenSaveLogicOneItem(location, leftExpressionValueBeforeCast, sum, genContext);
            }

            return sum;
        }

        // An `any` compared for equality with a primitive (`u == 1`, `"x" === u`, `u != false`) is compared as an
        // `any`: the lowering boxes the primitive on the stack and AnyCompareOp answers - undefined and null (a null
        // `any` too) equal no primitive, numbers by value whatever their widths, `==` coercing as JavaScript does.
        // The `any` was read as the other side's type instead: a number through .unbox<T>, which threw "Can't cast
        // from any type" for undefined; a string on the left made undefined "undefined" (`"undefined" == u` was
        // true); and a boolean on the left reached the lowering as a pointer beside an i1 ("'llvm.icmp' op requires
        // all operands to have the same type"). Equality is symmetric, so the `any` goes on the left.
        auto isEquality = opCode == SyntaxKind::EqualsEqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken
                          || opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken;
        auto isBoxablePrimitive = [&](mlir::Type type) {
            type = mth.stripLiteralType(type);
            // not f16 or f128, whose conversions need compiler-rt
            if (auto floatType = dyn_cast<mlir::FloatType>(type))
            {
                return floatType.getWidth() == 32 || floatType.getWidth() == 64;
            }

            return isa<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::CharType,
                       mlir_ts::BigIntType, mlir::IntegerType>(type);
        };
        // (asked only of an equality whose sides both have values: a side of `,` may have none while a function
        // expression in it is discovered - `f ??= (f, (a => a))` - and reading its type crashed the compiler built by
        // GCC 13 and later, the Ubuntu 24.04 and 26.04 release legs of v0.0-pre-alpha137)
        auto bothValues = leftExpressionValue && rightExpressionValue;
        auto leftIsAny = isEquality && bothValues && isa<mlir_ts::AnyType>(leftExpressionValue.getType());
        auto rightIsAny = isEquality && bothValues && isa<mlir_ts::AnyType>(rightExpressionValue.getType());
        if (isEquality && bothValues && leftIsAny != rightIsAny
            && isBoxablePrimitive(leftIsAny ? rightExpressionValue.getType() : leftExpressionValue.getType()))
        {
            auto anyValue = leftIsAny ? leftExpressionValue : rightExpressionValue;
            auto otherValue = leftIsAny ? rightExpressionValue : leftExpressionValue;

            // `o == 5` of an `any` holding an object or a class object: its valueOf's number, as JavaScript's `==` takes
            // an object's primitive (#1902: it was false); not `===`, and anything else as before
            auto otherType = mth.stripLiteralType(otherValue.getType());
            if ((opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::ExclamationEqualsToken)
                && !genContext.allowPartialResolve && isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType>(otherType))
            {
                // (-mm=own reads no object literal's valueOf through an `any`'s keys: a class object's only)
                SmallVector<const char *> tags{"class"};
                if (compileOptions.memoryModel != MemoryModelOwn)
                {
                    tags.push_back("object");
                }

                mlir::Value holdsObject;
                for (auto tag : tags)
                {
                    auto typeOfValue = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), anyValue);
                    auto tagValue = builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(tag));
                    mlir::Value same = builder.create<mlir_ts::StringCompareOp>(
                        location, getBooleanType(), typeOfValue, tagValue, builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsToken));
                    holdsObject = holdsObject ? builder.create<mlir_ts::LogicalBinaryOp>(
                                                           location, getBooleanType(),
                                                           builder.getI32IntegerAttr((int)SyntaxKind::BarBarToken), holdsObject, same)
                                                    .getResult()
                                              : same;
                }

                auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{getBooleanType()}, holdsObject, true);

                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                CAST_A(primitive, location, getNumberType(), anyValue, genContext);
                CAST_A(otherNumber, location, getNumberType(), otherValue, genContext);
                auto byValueOf = binaryOpLogic(location, opCode, primitive, otherNumber, genContext);
                if (!byValueOf)
                {
                    return mlir::failure();
                }

                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{byValueOf});

                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                auto asAny = binaryOpLogic(location, opCode, anyValue, otherValue, genContext);
                if (!asAny)
                {
                    return mlir::failure();
                }

                builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{asAny});

                builder.setInsertionPointAfter(ifOp);
                return V(ifOp.getResults().front());
            }

            auto compared = binaryOpLogic(location, opCode, anyValue, otherValue, genContext);
            if (!compared)
            {
                return mlir::failure();
            }

            return V(compared);
        }

        if (mlir::failed(adjustTypesForBinaryOp(location, opCode, leftExpressionValue, rightExpressionValue, genContext)))
        {
            return mlir::failure();
        }

        auto resultReturn = binaryOpLogic(location, opCode, leftExpressionValue, rightExpressionValue, genContext);
        if (computedType && resultReturn)
        {
            *computedType = resultReturn.getType();
        }

        if (saveResult)
        {
            return mlirGenSaveLogicOneItem(location, leftExpressionValueBeforeCast, resultReturn, genContext);
        }

        return resultReturn;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(SpreadElement spreadElement, const GenContext &genContext)
    {
        return mlirGen(spreadElement->expression, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ParenthesizedExpression parenthesizedExpression, const GenContext &genContext)
    {
        return mlirGen(parenthesizedExpression->expression, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(QualifiedName qualifiedName, const GenContext &genContext)
    {
        auto location = loc(qualifiedName);

        auto expression = qualifiedName->left;
        if (auto global = globalThisMember(location, expression, MLIRHelper::getName(qualifiedName->right), genContext))
        {
            return global;
        }

        auto result = mlirGenModuleReference(expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto expressionValue = V(result);

        auto name = MLIRHelper::getName(qualifiedName->right);

        return mlirGenPropertyAccessExpression(location, expressionValue, name, genContext);
    }

    // `globalThis.x` where no `globalThis` is declared: the global `x`, named from the module's root ("can't resolve
    // name: globalThis")
    mlir::Value MLIRGenImpl::globalThisMember(mlir::Location location, Node expression, StringRef name,
                                              const GenContext &genContext)
    {
        if (expression != SyntaxKind::Identifier || MLIRHelper::getName(expression.as<Identifier>()) != "globalThis")
        {
            return mlir::Value();
        }

        {
            // declared by the program: that one
            MLIRNamespaceGuard probeGuard(currentNamespace);
            if (resolveIdentifier(location, "globalThis", genContext))
            {
                return mlir::Value();
            }
        }

        // (what the file declares at its top level too, which is in its module's namespace: #1577)
        MLIRNamespaceGuard nsGuard(currentNamespace);
        currentNamespace = fileNamespace();
        return resolveIdentifier(location, StringRef(name).copy(stringAllocator), genContext);
    }

    // does a chain of members and calls begin at an empty array literal, or a `new` with no type arguments?
    static bool startsFromUntypedValue(Expression expression)
    {
        while (true)
        {
            if (expression == SyntaxKind::ParenthesizedExpression)
            {
                expression = expression.as<ParenthesizedExpression>()->expression;
            }
            else if (expression == SyntaxKind::PropertyAccessExpression)
            {
                expression = expression.as<PropertyAccessExpression>()->expression.as<Expression>();
            }
            else if (expression == SyntaxKind::CallExpression)
            {
                expression = expression.as<CallExpression>()->expression.as<Expression>();
            }
            else
            {
                break;
            }
        }

        return (expression == SyntaxKind::ArrayLiteralExpression && expression.as<ArrayLiteralExpression>()->elements.size() == 0) ||
               (expression == SyntaxKind::NewExpression && expression.as<NewExpression>()->typeArguments.size() == 0);
    }

    // A method that changes the array an `any` is known to hold (isAnyKnownToBeArray): the array in the box, whatever its
    // elements are, is changed through its keys (#1707). `push` and `pop` add and drop its last; any other method is run on
    // an array of the elements, each boxed, which is written back. What `sort`, `reverse` and `fill` give is that array.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenAnyArrayChange(mlir::Location location, CallExpression callExpression,
                                                                           const GenContext &genContext)
    {
        auto callee = stripParentheses(callExpression->expression);
        if (callee != SyntaxKind::PropertyAccessExpression || compileOptions.memoryModel == MemoryModelOwn)
        {
            return std::nullopt;
        }

        auto access = callee.as<PropertyAccessExpression>();
        auto object = access->expression.as<Expression>();
        auto name = MLIRHelper::getName(access->name);
        if (!llvm::is_contained({"push", "pop", "shift", "unshift", "splice", "sort", "reverse", "fill", "copyWithin"}, name)
            || !isAnyKnownToBeArray(object) || !isa_and_nonnull<mlir_ts::AnyType>(evaluate(object, genContext)))
        {
            return std::nullopt;
        }

        auto change = [&]() -> ValueOrLogicalResult {
            auto objectResult = mlirGen(object, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(objectResult)
            auto box = V(objectResult);

            auto notArray = "    if (typeof __b != 'array') " + throwTypeErrorSource("the value of type any is not an array") + "\n";
            auto hasSpread = llvm::any_of(callExpression->arguments, [](auto argument) { return argument == SyntaxKind::SpreadElement; });
            if (name == "push" && callExpression->arguments.size() > 0 && !hasSpread)
            {
                GenContext argumentGenContext(genContext);
                argumentGenContext.clearReceiverTypes();
                SmallVector<mlir::Value> values;
                for (auto argument : callExpression->arguments)
                {
                    auto argumentResult = mlirGen(argument, argumentGenContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(argumentResult)
                    CAST_A(value, location, getAnyType(), V(argumentResult), genContext);
                    values.push_back(value);
                }

                ValueOrLogicalResult length = mlir::failure();
                for (auto value : values)
                {
                    length = callInspectHelper(location, "any_array_push",
                        "function __any_array_push<TBox>(__b: TBox, __v: any): number {\n" + notArray +
                        "    const __n = <number>__b[\"length\"];\n"
                        "    __b[__n] = __v;\n"
                        "    return __n + 1;\n"
                        "}\n", {box, value}, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(length)
                }

                return length;
            }

            if (name == "pop")
            {
                return callInspectHelper(location, "any_array_pop",
                    "function __any_array_pop<TBox>(__b: TBox): any {\n" + notArray +
                    "    const __n = <number>__b[\"length\"];\n"
                    "    if (__n == 0) return undefined;\n"
                    "    const __v = __b[__n - 1];\n"
                    "    __b[\"length\"] = __n - 1;\n"
                    "    return __v;\n"
                    "}\n", {box}, genContext);
            }

            auto arrayType = getArrayType(getAnyType());
            CAST_A(elements, location, arrayType, box, genContext);

            // `<elements>.sort(f)`, the elements a constant of this call
            SymbolTableScopeT varScope(symbolTable);
            GenContext elementsGenContext(genContext);
            elementsGenContext.switchCasesScope = nullptr;
            elementsGenContext.allocateVarsInContextThis = false;
            elementsGenContext.ownedVars = nullptr;
            if (!registerVariable(location, ".any_array_elements", false, VariableType::Const,
                    [&](mlir::Location, const GenContext &) -> TypeValueInitType { return {arrayType, elements, TypeProvided::Yes}; },
                    elementsGenContext, false, true))
            {
                return mlir::failure();
            }

            NodeFactory nf(NodeFactoryFlags::None);
            auto elementsName = nf.createIdentifier(S(".any_array_elements"));
            auto method = nf.createPropertyAccessExpression(elementsName, access->name);
            auto call = nf.createCallExpression(method, undefined, callExpression->arguments);
            for (Node made : {elementsName.as<Node>(), method.as<Node>(), call.as<Node>()})
            {
                made->pos = callExpression->pos;
                made->_end = callExpression->_end;
            }

            auto callResult = mlirGen(call.as<Expression>(), genContext);
            EXIT_IF_FAILED(callResult)

            auto stored = callInspectHelper(location, "any_array_store",
                "function __any_array_store<TBox>(__b: TBox, __values: any[]): void {\n" + notArray +
                "    for (let __i = 0; __i < __values.length; __i++) __b[__i] = __values[__i];\n"
                "    __b[\"length\"] = __values.length;\n"
                "}\n", {box, elements}, genContext);
            EXIT_IF_FAILED(stored)
            return callResult;
        };

        return change();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(PropertyAccessExpression propertyAccessExpression, const GenContext &genContext)
    {
        auto result = mlirGenPropertyRead(propertyAccessExpression, genContext);
        return result.failed_or_no_value()
            ? result : valueAsTested(loc(propertyAccessExpression), propertyAccessExpression, V(result), genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenPropertyRead(PropertyAccessExpression propertyAccessExpression, const GenContext &genContext)
    {
        auto location = loc(propertyAccessExpression);
        // (the field read is one of a place's a test may have narrowed: `o.s.kind`)
        auto fieldTested = std::exchange(testedField, StringRef());
        auto fieldIsAsked = std::exchange(testedFieldIsAsked, false);
        auto forMember = std::exchange(readForMember, false);
        auto isTested = testedPlaces.contains(static_cast<const void *>(Node(propertyAccessExpression).operator->()));
        if (propertyAccessExpression->questionDotToken)
        {
            markTested(propertyAccessExpression->expression.as<Expression>(), TestedAs::Nullish);
            markElementAsked(propertyAccessExpression->expression.as<Expression>());
        }

        // a property a local function is given after it (`f.count` of `const f = () => ++f.count; f.count = 0`): the hidden
        // `let` that holds it (lowerLocalExpandoProperties, #1937)
        if (auto expando = findExpandoAccess(propertyAccessExpression))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto hidden = nf.createIdentifier(convertUTF8toWide(*expando));
            hidden->pos = propertyAccessExpression->pos;
            hidden->_end = propertyAccessExpression->_end;
            return mlirGen(hidden.as<Expression>(), genContext);
        }

        auto expression = propertyAccessExpression->expression.as<Expression>();
        if (auto global = globalThisMember(location, expression, MLIRHelper::getName(propertyAccessExpression->name), genContext))
        {
            return global;
        }

        // `g.name` in g's own body (`function g() { return g.name; }`): "g". While g's return type is found its name is
        // no name yet, "can't resolve name: g" (#1912)
        if (MLIRHelper::getName(propertyAccessExpression->name) == "name" && expression == SyntaxKind::Identifier)
        {
            auto identifierName = MLIRHelper::getName(expression.as<Identifier>());
            auto bodyName = genContext.bodyFuncProto ? genContext.bodyFuncProto->getNameWithoutNamespace() : StringRef();
            bodyName = bodyName.take_until([](char c) { return c == '<'; });
            if (!bodyName.empty() && bodyName == identifierName && !symbolTable.lookup(identifierName).first)
            {
                return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(identifierName)));
            }
        }

        // `x.constructor.name`: the name of the actual class (#1691)
        if (MLIRHelper::getName(propertyAccessExpression->name) == "name")
        {
            if (auto object = objectOfConstructor(expression, genContext))
            {
                return mlirGenActualClassText(location, object, MEMBERS_HEADER_NAME, genContext);
            }

            if (auto object = anyOfConstructor(expression, genContext))
            {
                return mlirGenClassTextOfAny(location, object, MEMBERS_HEADER_NAME, genContext);
            }
        }

        // `this.constructor`, `x.constructor`: the actual class, as a value of x's class's type (#1974)
        if (auto object = objectOfConstructor(propertyAccessExpression, genContext))
        {
            return mlirGenActualClassValue(location, object, genContext);
        }

        // the type the access, or the call of it, is expected to be is not the object's: `const p: [A, B][] = ["a"].map(f)`
        // made the literal `["a"]` a [A, B][], and read garbage (#1568). Kept where the object has no type of its own:
        // `[].concat(xs)`, `new Map().set(k, v)`
        std::optional<GenContext> objectGenContext;
        if ((genContext.receiverType || genContext.receiverFuncType) && !startsFromUntypedValue(expression))
        {
            objectGenContext.emplace(genContext);
            objectGenContext->clearReceiverTypes();
        }

        testedField = MLIRHelper::getName(propertyAccessExpression->name, stringAllocator);
        testedFieldIsAsked = isTested;
        readForMember = !propertyAccessExpression->questionDotToken;
        auto result = mlirGen(expression, objectGenContext ? *objectGenContext : genContext);
        testedField = StringRef();
        testedFieldIsAsked = readForMember = false;
        EXIT_IF_FAILED(result)
        // a call that returns nothing (`f().then(cb)` of an `async function f()` returning nothing, #1238): its
        // value is undefined, whose members are any value's - `then` the default library's, which runs `cb`. With
        // no value the access and the call of it were left out without a word (`g().foo()` of a `void` g too).
        // Not in a run that infers types, where no value may mean one not known yet.
        if (!result.value && expression == SyntaxKind::CallExpression && !genContext.dummyRun && !genContext.allowPartialResolve)
        {
            result = V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
        }

        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto expressionValue = V(result);

        auto namePtr = MLIRHelper::getName(propertyAccessExpression->name, stringAllocator);

        // `o.#m` of an `any` (or an `unknown`) names the private member of the class the code is in, as JavaScript's
        // `#m` does: o is read as one of that class (the name was looked up in the box at run time, where no private
        // member is: "called is not a function", #1923)
        if (propertyAccessExpression->name == SyntaxKind::PrivateIdentifier && genContext.thisClassType
            && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(expressionValue.getType()))
        {
            CAST(expressionValue, location, genContext.thisClassType, expressionValue, genContext);
        }

        // `f.name` of a function named in the source: its name, known here (`function k() {}`, `k.name` is "k"; an arrow
        // given to a const is named by it). It was "Can't resolve property 'name'" (#1912)
        if (namePtr == "name" && mth.isAnyFunctionType(expressionValue.getType()))
        {
            if (auto symbolRefOp = expressionValue.getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                // (its symbol without a generic's type arguments, its namespaces or a shadowing `.u.`)
                auto functionName = symbolRefOp.getIdentifier();
                functionName = functionName.take_until([](char c) { return c == '<'; });
                auto lastDot = functionName.rfind('.');
                if (lastDot != StringRef::npos)
                {
                    functionName = functionName.drop_front(lastDot + 1);
                }

                if (!functionName.empty())
                {
                    return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(functionName)));
                }
            }
        }

        // `A.name` of a class itself, whose own static `name` goes first: its name in the source (#2192)
        if (namePtr == "name" && isa<mlir_ts::ClassType>(expressionValue.getType()))
        {
            auto classInfo = getClassInfoByFullName(mlir::cast<mlir_ts::ClassType>(expressionValue.getType()).getName().getValue());
            std::string className;
            if (classInfo && expressionValue.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                className = classInfo->name.take_until([](char c) { return c == '<'; }).str();
            }
            else if (expression == SyntaxKind::Identifier)
            {
                // (a class expression a const holds)
                auto variableName = MLIRHelper::getName(expression.as<Identifier>());
                auto variable = symbolTable.lookup(variableName).second;
                if (!variable && getGlobalsMap().count(variableName))
                {
                    variable = getGlobalsMap().lookup(variableName);
                }

                className = variable && variable->functionLength == WrittenFunction::ClassLength ? variable->functionName : std::string();
            }

            if (!className.empty() && !evaluateProperty(location, expressionValue, "name", genContext))
            {
                return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(className)));
            }
        }

        // `f.length` of one, and both of a function a const holds that reads itself or its variables (#2161)
        if ((namePtr == "length" || namePtr == "name") && mth.isAnyFunctionType(expressionValue.getType()))
        {
            auto length = -1;
            StringRef writtenName;
            if (auto symbolRefOp = expressionValue.getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                auto found = functionLengths.find(symbolRefOp.getIdentifier());
                length = found != functionLengths.end() ? found->second : -1;
            }
            else if (expression == SyntaxKind::Identifier)
            {
                auto variableName = MLIRHelper::getName(expression.as<Identifier>());
                auto variable = symbolTable.lookup(variableName).second;
                if (!variable && getGlobalsMap().count(variableName))
                {
                    variable = getGlobalsMap().lookup(variableName);
                }

                if (variable)
                {
                    length = variable->functionLength;
                    writtenName = StringRef(variable->functionName).copy(stringAllocator);
                }
            }

            if (namePtr == "length" && length >= 0)
            {
                return V(builder.create<mlir_ts::ConstantOp>(location, builder.getIntegerType(32, true), builder.getSI32IntegerAttr(length)));
            }

            // ...known at run time only: a parameter's, `all.length >= f.length` (#2304)
            if (namePtr == "length")
            {
                if (auto lengthValue = functionLengthAtRunTime(location, expressionValue))
                {
                    return V(lengthValue);
                }
            }

            if (namePtr == "name" && !writtenName.empty())
            {
                return V(builder.create<mlir_ts::ConstantOp>(location, getStringType(), builder.getStringAttr(writtenName)));
            }
        }

        // `Array.isArray(x) ? x.map(f) : 0` of an `any` or an `unknown`: the map of an array of its elements. It was
        // looked up in the box at run time: "called is not a function" (#1707)
        if (isa<mlir_ts::AnyType>(expressionValue.getType()) && isArrayReadMember(namePtr) && isAnyKnownToBeArray(expression)
            && compileOptions.memoryModel != MemoryModelOwn && !isInHelperSource(location, genContext))
        {
            CAST(expressionValue, location, getArrayType(getAnyType()), expressionValue, genContext);
        }

        if (namePtr == "raw" && expression == SyntaxKind::Identifier && isa<mlir_ts::ArrayType>(expressionValue.getType())
            && isa<mlir_ts::StringType>(mlir::cast<mlir_ts::ArrayType>(expressionValue.getType()).getElementType())
            && templateStringsParameters.contains(MLIRHelper::getName(expression.as<ts::Identifier>())))
        {
            return templateRawStrings(location, expressionValue, genContext);
        }

        // `Symbol.iterator`, where the program or a library declares a `Symbol` without that member:
        // still the language's own (TSLANG_ISSUES 38)
        if (auto wellKnown = wellKnownSymbolName(propertyAccessExpression);
            !wellKnown.empty() && !isa<mlir_ts::SymbolType>(expressionValue.getType()) &&
            !evaluateProperty(location, expressionValue, wellKnown.str(), genContext))
        {
            return V(builder.create<mlir_ts::ConstantOp>(location, getSymbolType(), builder.getStringAttr(wellKnown)));
        }

        // `d.name` of a dictionary is its entry `name`
        if (auto entry = mlirGenDictionaryEntry(location, expressionValue, namePtr,
                                                !!propertyAccessExpression->questionDotToken, genContext))
        {
            return *entry;
        }

        auto propAccessStrRef = mlir::StringRef(placeOf(propertyAccessExpression)).copy(stringAllocator);

        auto isConditional = propertyAccessExpression->questionDotToken && !optionalChainPresent.contains(optionalChainKey(expression));
        llvm::SaveAndRestore<bool> forCall(interfaceFunctionForCall, calleeAccess == Node(propertyAccessExpression).operator->());
        auto fieldResult = mlirGenPropertyAccessExpression(location, expressionValue, namePtr, isConditional, genContext);

        // a narrowed field: read as it is now, cast to the type the test narrowed it to
        auto narrowed = safeTypesMap.lookup({ expressionValue.getType(), propAccessStrRef });
        auto safeType = narrowed.type;
        if (safeType && !fieldResult.failed_or_no_value() && V(fieldResult).getType() != safeType)
        {
            if ((narrowed.presentOnly && !forMember)
                || readsAsDeclared(propertyAccessExpression, fieldTested, fieldIsAsked, V(fieldResult).getType(), narrowed, genContext))
            {
                return fieldResult;
            }

            if (mlir::failed(checkStillNarrowed(location, V(fieldResult), narrowed, genContext)))
            {
                return mlir::failure();
            }

            if (narrowed.presentOnly)
            {
                return fieldResult;
            }

            LLVM_DEBUG(llvm::dbgs() << "\n\t...safe type fieldname: \t "
                << propAccessStrRef << "." << namePtr << "type: " << expressionValue.getType() << " = " << safeType;);
            auto fieldValue = V(fieldResult);
            auto castValue = castToNarrowedType(location, fieldValue, safeType, genContext);
            if (!castValue)
            {
                return mlir::failure();
            }

            return V(builder.create<mlir_ts::SafeCastOp>(location, safeType, castValue, fieldValue));
        }

        return fieldResult;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenAssignedPropertyAccess(PropertyAccessExpression propertyAccessExpression, const GenContext &genContext)
    {
        // what an assignment writes is the field itself, never the value a narrowing cast from it
        auto location = loc(propertyAccessExpression);

        auto result = mlirGen(propertyAccessExpression->expression.as<Expression>(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)

        auto namePtr = MLIRHelper::getName(propertyAccessExpression->name, stringAllocator);
        if (auto entry = mlirGenDictionaryEntry(location, V(result), namePtr,
                                                !!propertyAccessExpression->questionDotToken, genContext))
        {
            return *entry;
        }

        llvm::SaveAndRestore<bool> forCall(interfaceFunctionForCall, true);
        return mlirGenPropertyAccessExpression(location, V(result), namePtr,
                                               !!propertyAccessExpression->questionDotToken, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ElementAccessExpression elementAccessExpression, const GenContext &genContext)
    {
        auto fieldTested = std::exchange(testedField, StringRef());
        auto fieldIsAsked = std::exchange(testedFieldIsAsked, false);
        auto forMember = std::exchange(readForMember, false);
        auto elementResult = mlirGenUnnarrowedElementAccess(elementAccessExpression, genContext);
        if (elementResult.failed_or_no_value() || narrowedPlaces.empty()
            || elementAccessExpression->argumentExpression != SyntaxKind::NumericLiteral
            || !isNarrowableReference(elementAccessExpression))
        {
            return elementResult;
        }

        // a narrowed element of a tuple: read as it is now, cast to the type the test narrowed it to, as a field is
        auto place = placeOf(elementAccessExpression);
        auto places = narrowedPlaces.find(StringRef(place).take_until([](char c) { return StringRef(".[?!").contains(c); }));
        if (places == narrowedPlaces.end() || llvm::none_of(places->second, [&](auto &known) { return known.first == place; }))
        {
            return elementResult;
        }

        auto elementValue = V(elementResult);
        auto narrowed = safeTypesMap.lookup({evaluate(elementAccessExpression->expression, genContext), StringRef(place)});
        auto safeType = narrowed.type;
        if (!safeType || safeType == elementValue.getType() || (narrowed.presentOnly && !forMember)
            || readsAsDeclared(elementAccessExpression, fieldTested, fieldIsAsked, elementValue.getType(), narrowed, genContext))
        {
            return elementResult;
        }

        auto location = loc(elementAccessExpression);
        if (mlir::failed(checkStillNarrowed(location, elementValue, narrowed, genContext)))
        {
            return mlir::failure();
        }

        if (narrowed.presentOnly)
        {
            return elementResult;
        }

        auto castValue = castToNarrowedType(location, elementValue, safeType, genContext);
        if (!castValue)
        {
            return mlir::failure();
        }

        return V(builder.create<mlir_ts::SafeCastOp>(location, safeType, castValue, elementValue));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenUnnarrowedElementAccess(ElementAccessExpression elementAccessExpression, const GenContext &genContext)
    {
        auto location = loc(elementAccessExpression);

        auto conditinalAccess = !!elementAccessExpression->questionDotToken;
        if (conditinalAccess)
        {
            markElementAsked(elementAccessExpression->expression.as<Expression>());
        }

        // the type the access is expected to be is not the array's, nor the index's: `first([[k1]][0])` of
        // `first(ks: K[])` made the literal `[[k1]]` a K[] (#1385)
        GenContext noReceiverGenContext(genContext);
        noReceiverGenContext.clearReceiverTypes();

        // `(a as Record<string, unknown>)[k]` of an `a` of type any or unknown: read by key from what the any holds,
        // `(a as any)[k]`. An any holding an object is not the library's ObjectDictionary a Record is, and the cast
        // threw "Can't cast from any type" (#1812). Not under -mm=own, which reads no `any` by key: there the cast makes
        // the dictionary (castAnyToRetypedDictionary, #2064)
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            auto object = stripParentheses(elementAccessExpression->expression);
            Expression inner = undefined;
            if (object == SyntaxKind::AsExpression)
            {
                inner = object.as<AsExpression>()->expression;
            }
            else if (object == SyntaxKind::TypeAssertionExpression)
            {
                inner = object.as<TypeAssertion>()->expression;
            }

            // (a literal is no `any`, and found out about without the type it is asserted to, its functions were made as an
            // object's methods: `({ x: () => a } as Record<string, () => number>)[op]`, #2357)
            if (inner && !conditinalAccess && stripParentheses(inner) != SyntaxKind::ObjectLiteralExpression)
            {
                auto innerType = evaluate(inner, noReceiverGenContext);
                auto saidType = innerType && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(innerType)
                    ? evaluate(object, noReceiverGenContext) : mlir::Type();
                auto classType = dyn_cast_or_null<mlir_ts::ClassType>(saidType);
                if (classType && classType.getName().getValue().starts_with("ObjectDictionary"))
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto asAny = nf.createAsExpression(inner, nf.createToken(SyntaxKind::AnyKeyword));
                    asAny->pos = object->pos;
                    asAny->_end = object->_end;
                    auto access = nf.createElementAccessExpression(asAny, elementAccessExpression->argumentExpression);
                    access->pos = elementAccessExpression->pos;
                    access->_end = elementAccessExpression->_end;
                    access->parent = elementAccessExpression->parent;
                    return mlirGen(access.as<Expression>(), genContext);
                }
            }
        }

        // `[][0]`: an array of nothing has no element, nor a type of one to read (it crashed, #2341)
        if (auto literal = stripParentheses(elementAccessExpression->expression);
            literal == SyntaxKind::ArrayLiteralExpression && literal.as<ArrayLiteralExpression>()->elements.size() == 0)
        {
            auto index = mlirGen(elementAccessExpression->argumentExpression, noReceiverGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(index)
            return V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
        }

        // (`x[0]` reads a member of x, as `x.length` does)
        testedField = elementAccessExpression->expression == SyntaxKind::Identifier ? "[" : StringRef();
        auto result = mlirGen(elementAccessExpression->expression.as<Expression>(), noReceiverGenContext);
        testedField = StringRef();
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto expression = V(result);

        // default access <array>[index]
        if (!conditinalAccess)
        {
            auto result2 = mlirGen(elementAccessExpression->argumentExpression.as<Expression>(), noReceiverGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result2)
            auto argumentExpression = V(result2);

            return mlirGenElementRead(elementAccessExpression, expression, argumentExpression, genContext);
        }

        // <array>?.[index] access
        CAST_A(condValue, location, getBooleanType(), expression, genContext);
        return conditionalValue(location, condValue, 
            [&]() { 
                auto result2 = mlirGen(elementAccessExpression->argumentExpression.as<Expression>(), noReceiverGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result2)
                auto argumentExpression = V(result2);

                // conditinalAccess should be false here
                auto result3 = mlirGenElementRead(elementAccessExpression, expression, argumentExpression, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result3)
                auto value = V(result3);

                auto optValue = 
                    isa<mlir_ts::OptionalType>(value.getType())
                        ? value
                        : mlirGenOptionalValueOf(location, value);
                return ValueOrLogicalResult(optValue); 
            }, 
            [&](mlir::Type trueValueType) { 
                auto optUndefValue = builder.create<mlir_ts::OptionalUndefOp>(location, trueValueType);
                return ValueOrLogicalResult(optUndefValue); 
            });
    }

    // `object[index]`; of an array and asked about (markElementAsked), `T | undefined`: undefined outside the array
    ValueOrLogicalResult MLIRGenImpl::mlirGenElementRead(ElementAccessExpression elementAccessExpression, mlir::Value object,
                                                         mlir::Value index, const GenContext &genContext)
    {
        auto location = loc(elementAccessExpression);
        // (`rows[i]?.[j]` is `T | undefined` anyway)
        auto isAsked = checksReads()
            && (elementAccessExpression->questionDotToken
                || elementsAsked.contains(static_cast<const void *>(Node(elementAccessExpression).operator->())));
        // (`number[] | undefined`: there, as mlirGenElementAccess takes it)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(object.getType());
            optionalType && isAsked && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::UnionType>(optionalType.getElementType()))
        {
            object = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), object);
        }

        mlir::Type arrayType = object.getType();
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(arrayType); unionType && isAsked)
        {
            // (`number[] | null`, one pointer)
            mlir::Type baseType;
            if (!mth.isUnionTypeNeedsTag(location, unionType, baseType) && baseType)
            {
                arrayType = baseType;
            }
        }

        if (!isAsked || !isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(arrayType)
            || !mth.isNumericType(mth.stripLiteralType(index.getType())))
        {
            return mlirGenElementAccess(location, object, index, false, genContext);
        }

        if (arrayType != object.getType() || isa<mlir_ts::ConstArrayType>(arrayType))
        {
            auto valueType = isa<mlir_ts::ConstArrayType>(arrayType)
                ? mlir::Type(getArrayType(mlir::cast<mlir_ts::ConstArrayType>(arrayType).getElementType())) : arrayType;
            CAST(object, location, valueType, object, genContext);
        }

        // (a negative index is a large one here)
        CAST_A(position, location, mth.getIndexType(), index, genContext);
        CAST_A(length, location, mth.getIndexType(),
               V(builder.create<mlir_ts::LengthOfOp>(location, builder.getIndexType(), object)), genContext);
        CAST_A(unsignedPosition, location, builder.getIntegerType(64, false), position, genContext);
        CAST_A(unsignedLength, location, builder.getIntegerType(64, false), length, genContext);
        auto isInside = V(builder.create<mlir_ts::LogicalBinaryOp>(
            location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::LessThanToken), unsignedPosition, unsignedLength));
        return conditionalValue(location, isInside,
            [&]() -> ValueOrLogicalResult {
                auto element = mlirGenElementAccess(location, object, position, false, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(element)
                auto value = V(element);
                return ValueOrLogicalResult(isa<mlir_ts::OptionalType>(value.getType()) ? value : mlirGenOptionalValueOf(location, value));
            },
            [&](mlir::Type trueValueType) {
                return ValueOrLogicalResult(V(builder.create<mlir_ts::OptionalUndefOp>(location, trueValueType)));
            });
    }

    // The calls of JavaScript's `Object`, unless the program declares its own `Object` value (it was a type only:
    // "'Object' is a type here, not a value").
    // - `Object.keys(o)` (and `Object.getOwnPropertyNames(o)`), `Object.values(o)` and `Object.entries(o)` of an object
    //   or a tuple, whose fields are known when it is compiled, are made of them: `["a", "b"]`, `[o.a, o.b]`,
    //   `[["a", o.a], ["b", o.b]]` - the keys `for...in` walks (forInFieldKeys). Of a dictionary they are its entries'
    //   (its `keys`, the default library's objectDictionaryValues and objectDictionaryEntries); the keys of an `any`
    //   are looked up at run time.
    // - `Object.hasOwn(o, k)` of a dictionary or an array is `k in o`; of anything else, whether `k` is one of `Object.keys(o)` (a
    //   method or an accessor is not an own key, as in JavaScript, where it is the prototype's).
    // - A dictionary is the one object that gains and loses keys: `Object.preventExtensions`, `Object.seal` and
    //   `Object.freeze` close it (its `close`; of an `any`, ANY_KEYS_OP_CLOSE), and `Object.isExtensible`, `isSealed`
    //   and `isFrozen` ask how far it is closed (`closed`, ANY_KEYS_OP_CLOSED). Any other object's keys are fixed when
    //   it is made, as a sealed object's are: closing it is `o` itself, and it is sealed, not extensible and not
    //   frozen (its fields are written). An array grows, so it is extensible, and it is not closed. What is no object
    //   (a number, a string) is frozen, as JavaScript says.
    // - `Object.assign(d, ...sources)` copies into a dictionary each source's fields or entries, as `{ ...s }` does,
    //   and is `d`.
    // - `Object.fromEntries(pairs)` of an array of [key, value] pairs is a dictionary of them
    //   (objectDictionaryFromEntries).
    // `Object.assign(t, { b: 3 }, u)` into a value whose fields are fixed when it is made: each field a source has is
    // written into t's field of that name (`t.b = 3`, `t.x = u.x`, ...), and the call is t. Only where t has every field
    // each source gives - TypeScript's `T & U` is then T - and t and each source are read with no side effect, or a
    // source is a literal of plain fields; anything else is the error below (none here)
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenObjectAssignFields(mlir::Location location,
                                                                               NodeArray<Expression> arguments,
                                                                               mlir::Type targetType,
                                                                               const GenContext &genContext)
    {
        std::function<bool(Expression)> readsOnly = [&](Expression expression) {
            if (expression == SyntaxKind::Identifier || expression == SyntaxKind::ThisKeyword)
            {
                return true;
            }

            if (expression == SyntaxKind::PropertyAccessExpression)
            {
                auto access = expression.as<PropertyAccessExpression>();
                return !access->questionDotToken && readsOnly(access->expression);
            }

            return false;
        };

        auto target = arguments.front();
        llvm::SmallVector<mlir_ts::FieldInfo> targetFields;
        if (!readsOnly(target) || mlir::failed(mth.getFields(targetType, targetFields)))
        {
            return std::nullopt;
        }

        auto targetHas = [&](StringRef name) {
            return llvm::any_of(targetFields, [&](mlir_ts::FieldInfo &field) {
                auto id = dyn_cast_or_null<mlir::StringAttr>(field.id);
                return id && id.getValue() == name;
            });
        };

        NodeFactory nf(NodeFactoryFlags::None);
        // (field name, the value written to it)
        SmallVector<std::pair<std::string, Expression>> writes;
        // the sources' `key?: T` fields, written only where the source has them: a Partial<T> put 0 in those it has not (#1688)
        llvm::SmallPtrSet<void *, 4> optionalWrites;
        for (auto source : llvm::drop_begin(arguments))
        {
            if (source == SyntaxKind::ObjectLiteralExpression)
            {
                for (auto property : source.as<ObjectLiteralExpression>()->properties)
                {
                    if (property != SyntaxKind::PropertyAssignment && property != SyntaxKind::ShorthandPropertyAssignment)
                    {
                        return std::nullopt;
                    }

                    auto propertyName = property.as<PropertyAssignment>()->name;
                    if (propertyName != SyntaxKind::Identifier)
                    {
                        return std::nullopt;
                    }

                    auto name = MLIRHelper::getName(propertyName);
                    if (!targetHas(name))
                    {
                        return std::nullopt;
                    }

                    auto value = property == SyntaxKind::ShorthandPropertyAssignment
                                     ? propertyName.as<Expression>()
                                     : property.as<PropertyAssignment>()->initializer;
                    writes.push_back({name, value});
                }

                continue;
            }

            auto sourceType = evaluate(source, genContext);
            llvm::SmallVector<mlir_ts::FieldInfo> sourceFields;
            if (!readsOnly(source) || !sourceType || mlir::failed(mth.getFields(sourceType, sourceFields)))
            {
                return std::nullopt;
            }

            for (auto &field : sourceFields)
            {
                auto id = dyn_cast_or_null<mlir::StringAttr>(field.id);
                // (a class's own, `.vtable`, ...: not a property)
                if (id && id.getValue().starts_with("."))
                {
                    continue;
                }

                if (!id || !targetHas(id.getValue()))
                {
                    return std::nullopt;
                }

                Expression read = nf.createPropertyAccessExpression(source, nf.createIdentifier(stows(id.getValue().str())));
                if (isa<mlir_ts::OptionalType>(field.type))
                {
                    optionalWrites.insert(read.operator->());
                }

                writes.push_back({id.getValue().str(), read});
            }
        }

        for (auto &[name, value] : writes)
        {
            auto assignment = nf.createBinaryExpression(
                nf.createPropertyAccessExpression(target, nf.createIdentifier(stows(name))),
                nf.createToken(SyntaxKind::EqualsToken), value);
            assignment->pos = value->pos;
            assignment->_end = value->_end;
            if (optionalWrites.contains(value.operator->()))
            {
                assignment->right = nf.createNonNullExpression(value);
                auto isThere = nf.createBinaryExpression(value, nf.createToken(SyntaxKind::ExclamationEqualsEqualsToken),
                                                         nf.createIdentifier(S(UNDEFINED_NAME)));
                auto writeIfThere = nf.createIfStatement(isThere, nf.createExpressionStatement(assignment.as<Expression>()), undefined);
                writeIfThere->pos = arguments.front()->pos;
                writeIfThere->_end = arguments.front()->_end;
                if (mlir::failed(mlirGen(writeIfThere, genContext)))
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                continue;
            }

            auto result = mlirGen(assignment.as<Expression>(), genContext);
            if (mlir::failed(result))
            {
                return ValueOrLogicalResult(mlir::failure());
            }
        }

        return mlirGen(target, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenObjectBuiltin(mlir::Location location, StringRef method,
                                                           NodeArray<Expression> arguments, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);

        // a function of the default library: an error where it is not there
        auto libraryFunction = [&](StringRef name) -> mlir::Value {
            auto function = resolveIdentifier(location, name, genContext);
            if (!function)
            {
                emitError(location) << TSLANG_CODE(20469) << "'Object." << method << "' needs the default library's '" << name
                                    << "', which is not there";
            }

            return function;
        };

        // a function made here from source once a module (`name` begins with "." for the "__" of `source`, as the
        // scanner puts it)
        auto helperFunction = [&](StringRef name, StringRef source) -> mlir::Value {
            auto function = resolveIdentifier(location, name, genContext);
            if (!function)
            {
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;
                if (mlir::failed(parsePartialStatements(stows(source.str()))))
                {
                    return mlir::Value();
                }

                function = resolveIdentifier(location, name, genContext);
            }

            return function;
        };

        // `Object.is(a, b)`: `===`, but NaN is NaN and 0 is not -0
        if (method == "is")
        {
            auto leftType = evaluate(arguments[0], genContext);
            auto rightType = evaluate(arguments[1], genContext);
            // a number or an integer (`0` and `-0` are `s32` literals; `-0` folds to the number -0)
            auto isNumeric = [&](mlir::Type type) {
                auto stripped = type ? mth.stripLiteralType(type) : mlir::Type();
                return stripped && (isa<mlir_ts::NumberType>(stripped) || isa<mlir::IntegerType>(stripped));
            };
            // an `any`, an `unknown` or a union that may hold a number: which it holds is known at run time only
            auto mayHoldNumber = [&](mlir::Type type) {
                if (!type)
                {
                    return false;
                }

                type = mth.stripLiteralType(type);
                if (isa<mlir_ts::AnyType>(type) || isa<mlir_ts::UnknownType>(type))
                {
                    return true;
                }

                if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
                {
                    return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) {
                        auto stripped = mth.stripLiteralType(member);
                        return isa<mlir_ts::NumberType>(stripped) || isa<mlir::IntegerType>(stripped);
                    });
                }

                return false;
            };

            if (mayHoldNumber(leftType) || mayHoldNumber(rightType))
            {
                auto is = helperFunction(
                    ".object_is_any",
                    "function __object_is_any<T>(a: T, b: T): boolean {\n"
                    "if (a !== a) return b !== b;\n"
                    "if (a !== b) return false;\n"
                    "if (typeof a == \"number\" || typeof b == \"number\") {\n"
                    "const x: number = <number>a; const y: number = <number>b;\n"
                    "return x !== 0 || 1 / x === 1 / y; }\n"
                    "return true;\n}\n");
                if (!is)
                {
                    return mlir::failure();
                }

                auto anyType = getAnyType();
                SmallVector<mlir::Value, 4> operands;
                for (auto argument : arguments)
                {
                    auto result = mlirGen(argument, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(result)
                    auto anyValue = cast(location, anyType, V(result), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(anyValue)
                    operands.push_back(V(anyValue));
                }

                return mlirGenCallExpression(location, is, {}, operands, genContext);
            }

            if (!isNumeric(leftType) || !isNumeric(rightType))
            {
                auto equals = nf.createBinaryExpression(arguments[0], nf.createToken(SyntaxKind::EqualsEqualsEqualsToken),
                                                        arguments[1]);
                equals->pos = arguments[0]->pos;
                equals->_end = arguments[1]->_end;
                return mlirGen(equals.as<Expression>(), genContext);
            }

            auto is = helperFunction(".object_is_number",
                                     "function __object_is_number<T>(a: T, b: T): boolean {\n"
                                     "return a === b ? (a !== 0 || 1 / a === 1 / b) : (a !== a && b !== b);\n}\n");
            if (!is)
            {
                return mlir::failure();
            }

            auto numberType = getNumberType();
            SmallVector<mlir::Value, 4> operands;
            for (auto argument : arguments)
            {
                auto result = mlirGen(argument, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                auto numberValue = cast(location, numberType, V(result), genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(numberValue)
                operands.push_back(V(numberValue));
            }

            return mlirGenCallExpression(location, is, {}, operands, genContext);
        }

        // `Object.create(null)`: an object of no keys, which takes any - a dictionary of `any`. A prototype given is
        // the error: an object here has no prototype to read missing keys from
        if (method == "create")
        {
            if (arguments.size() != 1 || arguments[0] != SyntaxKind::NullKeyword)
            {
                emitError(location) << TSLANG_CODE(20470) << "'Object.create' of a prototype is not supported: an object has no prototype here "
                                       "to read the keys it has not got from. Make the object, a class instance or a "
                                       "literal, or give it null for a dictionary of 'any'";
                return mlir::failure();
            }

            auto create = helperFunction(".object_create_null",
                                         "function __object_create_null<T>(): { [key: string]: T } { return {}; }\n");
            if (!create)
            {
                return mlir::failure();
            }

            // ...or, given to a dictionary's type (`Object.create(null) as Record<string, number>`), that dictionary (#2298)
            GenContext createGenContext(genContext);
            NodeArray<TypeNode> typeArguments;
            auto valueType = genContext.receiverType ? dictionaryValueTypeOf(genContext.receiverType, genContext) : mlir::Type();
            if (valueType)
            {
                createGenContext.typeAliasMap.insert_or_assign(".CREATE_T", valueType);
                typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".CREATE_T")).as<Node>()));
            }
            else
            {
                typeArguments.push_back(nf.createToken<TypeNode>(SyntaxKind::AnyKeyword));
            }

            SmallVector<mlir::Value, 4> operands;
            return mlirGenCallExpression(location, create, typeArguments, operands, createGenContext);
        }

        // `Object.defineProperty(o, k, { value: v })`: `o[k] = v`, for a dictionary or an `any`; the descriptor's
        // `writable`, `enumerable` and `configurable` are not kept (nothing here is read-only, hidden or fixed by
        // them). A getter or a setter is the error
        if (method == "defineProperty")
        {
            Expression valueExpression;
            auto descriptor = arguments[2];
            while (descriptor == SyntaxKind::TypeAssertionExpression || descriptor == SyntaxKind::AsExpression
                   || descriptor == SyntaxKind::ParenthesizedExpression)
            {
                descriptor = descriptor == SyntaxKind::TypeAssertionExpression
                                 ? descriptor.as<TypeAssertion>()->expression
                                 : descriptor == SyntaxKind::AsExpression
                                       ? descriptor.as<AsExpression>()->expression
                                       : descriptor.as<ParenthesizedExpression>()->expression;
            }

            auto plain = descriptor == SyntaxKind::ObjectLiteralExpression;
            if (plain)
            {
                for (auto property : descriptor.as<ObjectLiteralExpression>()->properties)
                {
                    auto name = property == SyntaxKind::PropertyAssignment
                                    ? MLIRHelper::getName(property.as<PropertyAssignment>()->name)
                                    : std::string();
                    if (name == "value")
                    {
                        valueExpression = property.as<PropertyAssignment>()->initializer;
                    }
                    else if (name != "writable" && name != "enumerable" && name != "configurable")
                    {
                        plain = false;
                    }
                }
            }

            // the object is read twice, for `o[k] = v` and for the result: a variable, or a field of one
            std::function<bool(Expression)> readsOnly = [&](Expression expression) {
                if (expression == SyntaxKind::Identifier || expression == SyntaxKind::ThisKeyword)
                {
                    return true;
                }

                return expression == SyntaxKind::PropertyAccessExpression
                       && !expression.as<PropertyAccessExpression>()->questionDotToken
                       && readsOnly(expression.as<PropertyAccessExpression>()->expression);
            };

            auto objectType = evaluate(arguments[0], genContext);
            if (!readsOnly(arguments[0]))
            {
                emitError(location) << TSLANG_CODE(20471) << "'Object.defineProperty' of what an expression gives is not supported: give it a "
                                       "variable or a field holding the object";
                return mlir::failure();
            }

            if (!plain || !valueExpression || !objectType
                || !(dictionaryClassInfoOf(objectType, genContext) || isa<mlir_ts::AnyType>(objectType)))
            {
                emitError(location) << TSLANG_CODE(20472) << "'Object.defineProperty' is supported for a dictionary or an 'any' given a "
                                       "literal descriptor of a 'value' (and 'writable', 'enumerable', 'configurable', "
                                       "which are not kept); a getter, a setter, or another object is not";
                return mlir::failure();
            }

            auto elementAccess = nf.createElementAccessExpression(arguments[0], arguments[1]);
            elementAccess->pos = arguments[0]->pos;
            elementAccess->_end = arguments[1]->_end;
            auto assignment = nf.createBinaryExpression(elementAccess, nf.createToken(SyntaxKind::EqualsToken), valueExpression);
            assignment->pos = valueExpression->pos;
            assignment->_end = valueExpression->_end;
            auto assigned = mlirGen(assignment.as<Expression>(), genContext);
            EXIT_IF_FAILED(assigned)
            return mlirGen(arguments[0], genContext);
        }

        if (method == "hasOwn")
        {
            // a dictionary's entry, an array's index
            auto objectType = evaluate(arguments[0], genContext);
            if (dictionaryClassInfoOf(objectType, genContext) || isa_and_nonnull<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(objectType))
            {
                auto inExpression = nf.createBinaryExpression(arguments[1], nf.createToken(SyntaxKind::InKeyword), arguments[0]);
                // the positions of the call's arguments, for the diagnostics of what is made of it
                inExpression->pos = arguments[0]->pos;
                inExpression->_end = arguments[1]->_end;
                return mlirGen(inExpression.as<Expression>(), genContext);
            }

            // ("_" in front of "__", as the scanner puts it)
            auto hasOwnName = ".object_has_own";
            auto hasOwn = resolveIdentifier(location, hasOwnName, genContext);
            if (!hasOwn)
            {
                std::string src = "function __object_has_own<T>(keys: T[], key: T): boolean {\n"
                                  "for (let i = 0; i < keys.length; i++) { if (keys[i] == key) return true; }\n"
                                  "return false;\n}\n";
                MLIRLocationGuard vgLoc(overwriteLoc);
                overwriteLoc = location;
                if (mlir::failed(parsePartialStatements(stows(src))))
                {
                    return mlir::failure();
                }

                hasOwn = resolveIdentifier(location, hasOwnName, genContext);
                if (!hasOwn)
                {
                    return mlir::failure();
                }
            }

            NodeArray<Expression> objectArgument;
            objectArgument.push_back(arguments[0]);
            auto keysResult = mlirGenObjectBuiltin(location, "keys", objectArgument, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(keysResult)
            auto keys = V(keysResult);
            // the keys are a constant array; given as `T[]` they are copied to the heap, a new block nothing took.
            // It arrives with a reference of its own and the end of the block gives it back (the callee keeps
            // nothing; the elements are literals, which no release frees)
            if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(keys.getType());
                constArrayType && constArrayType.getSize() > 0 && compileOptions.memoryModel == MemoryModelOwn)
            {
                CAST_A(keysArray, location, getArrayType(constArrayType.getElementType()), keys, genContext);
                keys = keysArray;
                auto *definingOp = keys.getDefiningOp();
                if (definingOp && !definingOp->hasAttr(OWNED_RESULT_ATTR_NAME))
                {
                    builder.create<mlir_ts::RetainOp>(location, keys);
                    definingOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                }
            }

            auto keyResult = mlirGen(arguments[1], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(keyResult)
            CAST_A(keyValue, location, getStringType(), V(keyResult), genContext);
            SmallVector<mlir::Value, 4> operands{keys, keyValue};
            return mlirGenCallExpression(location, hasOwn, {}, operands, genContext);
        }

        // `Object.groupBy(items, f)`: a dictionary of arrays, each item in the array of the key `f(item, index)` gives,
        // keys in the order they first come
        if (method == "groupBy")
        {
            auto group = helperFunction(
                ".object_group_by",
                "function __object_group_by<T, K>(items: T[], f: (item: T, index: number) => K): "
                "{ [key: string]: T[] } {\n"
                "const out: { [key: string]: T[] } = {};\n"
                "for (let i = 0; i < items.length; i++) {\n"
                "const item = items[i];\n"
                "const k = \"\" + f(item, i);\n"
                "if (k in out) out[k].push(item); else out[k] = [item];\n"
                "}\n"
                "return out;\n}\n");
            if (!group)
            {
                return mlir::failure();
            }

            // the items as an array (T inferred through `Iterable<T>` was `any`): one that is not an array, a Set or
            // a generator, is spread into one, `[...items]`
            auto itemsType = evaluate(arguments[0], genContext);
            auto itemsExpression = arguments[0];
            if (itemsType && !isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(itemsType))
            {
                NodeArray<Expression> spreadItems;
                spreadItems.push_back(nf.createSpreadElement(arguments[0]));
                auto arrayLiteral = nf.createArrayLiteralExpression(spreadItems, false);
                arrayLiteral->pos = arguments[0]->pos;
                arrayLiteral->_end = arguments[0]->_end;
                itemsExpression = arrayLiteral;
            }

            auto itemsResult = mlirGen(itemsExpression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(itemsResult)
            auto items = V(itemsResult);

            // `f` is made as `(item: T, index: number) => string` of the items' T, so that an arrow's untyped
            // parameters are those (they were `any`: `w[0]` of a string item was refused under -mm=own)
            mlir::Type itemType;
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(items.getType()))
            {
                itemType = arrayType.getElementType();
            }
            else if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(items.getType()))
            {
                itemType = constArrayType.getElementType();
                CAST(items, location, mlir_ts::ArrayType::get(itemType), items, genContext);
            }

            GenContext callbackGenContext(genContext);
            if (itemType)
            {
                // (a key that is a number, `x => x.length`: its text is the key, #2228)
                mlir::Type keyType = getStringType();
                auto callbackOf = [&](mlir::ArrayRef<mlir::Type> results) {
                    llvm::SmallVector<mlir::Type> inputs{mth.wideStorageType(itemType), getNumberType()};
                    return mlir_ts::HybridFunctionType::get(builder.getContext(), inputs, results, false);
                };
                if (arguments[1] == SyntaxKind::ArrowFunction || arguments[1] == SyntaxKind::FunctionExpression)
                {
                    mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
                    GenContext asked(genContext);
                    asked.postponedMessages = &postponedMessages;
                    auto made = instantiateSpecializedFunctionTypeHelper(
                        location, arguments[1].as<FunctionLikeDeclarationBase>(), callbackOf({}), true, asked);
                    auto returned = made ? mth.getReturnTypeFromFuncRef(made) : mlir::Type();
                    if (returned && mth.isNumericType(mth.stripLiteralType(returned)))
                    {
                        keyType = getNumberType();
                    }
                }
                else if (auto given = evaluate(arguments[1], genContext); given && mth.isAnyFunctionType(given))
                {
                    auto returned = mth.getReturnTypeFromFuncRef(given);
                    if (returned && mth.isNumericType(mth.stripLiteralType(returned)))
                    {
                        keyType = getNumberType();
                    }
                }

                auto callbackType = callbackOf(keyType);
                callbackGenContext.receiverFuncType = callbackType;
                callbackGenContext.receiverType = callbackType;
            }

            auto callbackResult = mlirGen(arguments[1], callbackGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(callbackResult)

            SmallVector<mlir::Value, 4> operands{items, V(callbackResult)};
            return mlirGenCallExpression(location, group, {}, operands, genContext);
        }

        if (method == "fromEntries")
        {
            notePairLiterals(arguments.front());
            auto entriesType = evaluate(arguments.front(), genContext);
            // a Map, or what its `entries()` gives: the array of the pairs it walks (#1612)
            if (entriesType && arguments.front() != SyntaxKind::ArrayLiteralExpression
                && !isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(entriesType))
            {
                NodeArray<Expression> spread;
                spread.push_back(nf.createSpreadElement(arguments.front()));
                auto pairs = nf.createArrayLiteralExpression(spread, false);
                pairs->pos = arguments.front()->pos;
                pairs->_end = arguments.front()->_end;
                if (auto pairsType = evaluate(pairs.as<Expression>(), genContext))
                {
                    arguments[0] = pairs;
                    entriesType = pairsType;
                }
            }

            mlir::Type pairType;
            if (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(entriesType))
            {
                pairType = arrayType.getElementType();
            }
            else if (auto constArrayType = dyn_cast_or_null<mlir_ts::ConstArrayType>(entriesType))
            {
                pairType = constArrayType.getElementType();
            }

            // a literal of pairs of other value types (`[["a", 1], ["c", true]]`, an array of a union of arrays): made as
            // pairs of a string and the union of the values (#1836; "not supported")
            mlir::Type entriesReceiverType;
            if (auto unionPairType = dyn_cast_or_null<mlir_ts::UnionType>(pairType);
                unionPairType && arguments.front() == SyntaxKind::ArrayLiteralExpression)
            {
                SmallVector<mlir::Type> valueTypes;
                auto allArrays = llvm::all_of(unionPairType.getTypes(), [&](mlir::Type member) {
                    mlir::Type elementType;
                    if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(member))
                    {
                        elementType = arrayType.getElementType();
                    }
                    else if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(member))
                    {
                        elementType = constArrayType.getElementType();
                    }

                    if (!elementType)
                    {
                        return false;
                    }

                    if (auto elementUnion = dyn_cast<mlir_ts::UnionType>(elementType))
                    {
                        valueTypes.append(elementUnion.getTypes().begin(), elementUnion.getTypes().end());
                    }
                    else
                    {
                        valueTypes.push_back(elementType);
                    }

                    return true;
                });
                if (allArrays && !valueTypes.empty())
                {
                    for (auto &valueTypeItem : valueTypes)
                    {
                        valueTypeItem = mth.wideStorageType(mth.stripLiteralType(valueTypeItem));
                    }

                    auto pairValueType = getUnionType(valueTypes);
                    SmallVector<mlir_ts::FieldInfo> pairFields;
                    pairFields.push_back({mlir::Attribute(), getStringType(), false, mlir_ts::AccessLevel::Public});
                    pairFields.push_back({mlir::Attribute(), pairValueType, false, mlir_ts::AccessLevel::Public});
                    pairType = getTupleType(pairFields);
                    entriesReceiverType = getArrayType(pairType);
                }
            }

            // each entry an array of two (`line.split("=")`): made a pair first (#1634)
            auto pairsAreArrays = isa_and_nonnull<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(pairType);

            mlir::Type valueType;
            if (pairsAreArrays)
            {
                auto arrayPairType = dyn_cast<mlir_ts::ArrayType>(pairType);
                valueType = arrayPairType ? arrayPairType.getElementType() : mlir::cast<mlir_ts::ConstArrayType>(pairType).getElementType();
            }
            else if (auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(pairType); tupleType && tupleType.getFields().size() == 2)
            {
                valueType = tupleType.getFields()[1].type;
            }
            else if (auto constTupleType = dyn_cast_or_null<mlir_ts::ConstTupleType>(pairType);
                     constTupleType && constTupleType.getFields().size() == 2)
            {
                valueType = constTupleType.getFields()[1].type;
            }

            if (!valueType)
            {
                emitError(location) << TSLANG_CODE(20473) << "'Object.fromEntries' of a value of type '" << to_print(entriesType)
                                    << "' is not supported: give it an array of [key, value] pairs";
                return mlir::failure();
            }

            auto function = libraryFunction(OBJECT_DICTIONARY_FROM_ENTRIES_NAME);
            if (!function)
            {
                return mlir::failure();
            }

            // the dictionary's values: the pairs' value type, an integer widened to a number - but not in a union (`[k, o[k]]`
            // of `{ a: 1, c: true }`, `string | s32 | boolean`): a member widened is laid out otherwise, and the array cast
            // read the s32 1 as a number's bits, 5e-324 (#1836)
            auto strippedValueType = mth.stripLiteralType(valueType);
            auto dictionaryValueType = isa<mlir_ts::UnionType>(strippedValueType) ? strippedValueType : mth.wideStorageType(strippedValueType);
            // ...but a union of pairs of arrays with an `index` in it (`[w, w.length]`, `string | index`): its members
            // widened, each pair's value converted to it by __array_pairs - a dictionary of `index`es could not be read
            // back out of an `any` ("'ts.Cast' op type '!ts.any' can't be stored in '!ts.union<!ts.string, index>'", #1946)
            mlir::Type pairElementType;
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(strippedValueType); unionType && pairsAreArrays
                && llvm::any_of(unionType.getTypes(), [](mlir::Type member) { return isa<mlir::IndexType>(member); }))
            {
                SmallVector<mlir::Type> members;
                for (auto member : unionType.getTypes())
                {
                    members.push_back(isa<mlir::IndexType>(member) ? getNumberType() : member);
                }

                pairElementType = strippedValueType;
                dictionaryValueType = getUnionType(members);
            }

            GenContext entriesGenContext(genContext);
            if (entriesReceiverType)
            {
                entriesGenContext.receiverType = entriesReceiverType;
            }

            auto entriesResult = mlirGen(arguments.front(), entriesGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(entriesResult)
            auto entriesValue = V(entriesResult);
            if (entriesReceiverType && entriesValue.getType() != entriesReceiverType)
            {
                CAST(entriesValue, location, entriesReceiverType, entriesValue, genContext);
            }

            if (pairsAreArrays && pairElementType)
            {
                // (each value converted on its own: an array of a union cast whole is read as the other's layout, #1836)
                auto pairsOf = helperFunction(".array_pairs_as", "function __array_pairs_as<T, U>(items: U[][]): [string, T][] {\n"
                                                                 "const out: [string, T][] = [];\n"
                                                                 "for (let i = 0; i < items.length; i++) {\n"
                                                                 "const item = items[i];\n"
                                                                 "const value: T = <T>item[1];\n"
                                                                 "out.push([`${item[0]}`, value]);\n"
                                                                 "}\n"
                                                                 "return out;\n}\n");
                if (!pairsOf)
                {
                    return mlir::failure();
                }

                CAST(entriesValue, location, getArrayType(getArrayType(pairElementType)), entriesValue, genContext);
                GenContext pairsGenContext(genContext);
                pairsGenContext.typeAliasMap.insert({".PAIRS_T", dictionaryValueType});
                pairsGenContext.typeAliasMap.insert({".PAIRS_U", pairElementType});
                NodeArray<TypeNode> pairsTypeArguments;
                pairsTypeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".PAIRS_T")).as<Node>()));
                pairsTypeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".PAIRS_U")).as<Node>()));
                SmallVector<mlir::Value, 4> pairOperands{entriesValue};
                auto pairsResult = mlirGenCallExpression(location, pairsOf, pairsTypeArguments, pairOperands, pairsGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(pairsResult)
                entriesValue = V(pairsResult);
            }
            else if (pairsAreArrays)
            {
                auto pairsOf = helperFunction(".array_pairs", "function __array_pairs<T>(items: T[][]): [string, T][] {\n"
                                                              "const out: [string, T][] = [];\n"
                                                              "for (let i = 0; i < items.length; i++) {\n"
                                                              "const item = items[i];\n"
                                                              "out.push([`${item[0]}`, item[1]]);\n"
                                                              "}\n"
                                                              "return out;\n}\n");
                if (!pairsOf)
                {
                    return mlir::failure();
                }

                CAST(entriesValue, location, getArrayType(getArrayType(dictionaryValueType)), entriesValue, genContext);
                SmallVector<mlir::Value, 4> pairOperands{entriesValue};
                auto pairsResult = mlirGenCallExpression(location, pairsOf, {}, pairOperands, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(pairsResult)
                entriesValue = V(pairsResult);
            }

            // T, the dictionary's values, is the pairs' value type; E the pairs'
            GenContext fromGenContext(genContext);
            fromGenContext.typeAliasMap.insert({".FROM_ENTRIES_T", dictionaryValueType});
            fromGenContext.typeAliasMap.insert({".FROM_ENTRIES_E", entriesValue.getType()});
            NodeArray<TypeNode> typeArguments;
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".FROM_ENTRIES_T")).as<Node>()));
            typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".FROM_ENTRIES_E")).as<Node>()));
            SmallVector<mlir::Value, 4> operands{entriesValue};
            return mlirGenCallExpression(location, function, typeArguments, operands, fromGenContext);
        }

        if (method == "assign")
        {
            // `Object.assign({}, a, { b: 1 })`, into a literal: the literal `{ ...{}, ...a, ...{ b: 1 } }`, of the fields
            // of all of them, as the type TypeScript gives it is
            if (arguments.front() == SyntaxKind::ObjectLiteralExpression)
            {
                // a literal's own properties are put in as they are: spread, under -mm=own a new string in it was never
                // given back (`{ ...{ s: "q" + i } }` leaks so). One naming a key put in before is spread, which writes
                // over it
                NodeArray<ObjectLiteralElementLike> properties;
                llvm::StringSet<> names;
                for (auto argument : arguments)
                {
                    auto plain = argument == SyntaxKind::ObjectLiteralExpression;
                    if (plain)
                    {
                        for (auto property : argument.as<ObjectLiteralExpression>()->properties)
                        {
                            plain = plain
                                    && (property == SyntaxKind::PropertyAssignment
                                        || property == SyntaxKind::ShorthandPropertyAssignment)
                                    && property.as<PropertyAssignment>()->name == SyntaxKind::Identifier
                                    && !names.contains(MLIRHelper::getName(property.as<PropertyAssignment>()->name));
                        }
                    }

                    if (!plain)
                    {
                        properties.push_back(nf.createSpreadAssignment(argument));
                        continue;
                    }

                    for (auto property : argument.as<ObjectLiteralExpression>()->properties)
                    {
                        names.insert(MLIRHelper::getName(property.as<PropertyAssignment>()->name));
                        properties.push_back(property);
                    }
                }

                auto literal = nf.createObjectLiteralExpression(properties, false);
                literal->pos = arguments.front()->pos;
                literal->_end = arguments.back()->_end;
                return mlirGen(literal.as<Expression>(), genContext);
            }

            auto targetType = evaluate(arguments.front(), genContext);

            // `Object.assign((v: number) => "#" + v, { prefix: "p" })`, into a function: the object a callable interface is,
            // `{ .call: f, prefix: "p" }` - the function to call, then the sources' fields (#1937)
            if (targetType && mth.isAnyFunctionType(targetType) && arguments.size() > 1)
            {
                NodeArray<ObjectLiteralElementLike> properties;
                // (in parentheses: an arrow written as a literal's property is its method, taking the literal as `this`)
                auto callee = nf.createParenthesizedExpression(arguments.front());
                callee->pos = arguments.front()->pos;
                callee->_end = arguments.front()->_end;
                auto call = nf.createPropertyAssignment(nf.createIdentifier(S(CALL_FIELD_NAME)), callee);
                properties.push_back(call);
                for (auto [index, argument] : llvm::enumerate(arguments))
                {
                    if (index > 0)
                    {
                        properties.push_back(nf.createSpreadAssignment(argument));
                    }
                }

                auto literal = nf.createObjectLiteralExpression(properties, false);
                literal->pos = arguments.front()->pos;
                literal->_end = arguments.back()->_end;
                return mlirGen(literal.as<Expression>(), genContext);
            }

            if (targetType && !dictionaryClassInfoOf(targetType, genContext))
            {
                auto assigned = mlirGenObjectAssignFields(location, arguments, targetType, genContext);
                if (assigned.has_value())
                {
                    return assigned.value();
                }
            }

            auto targetResult = mlirGen(arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(targetResult)
            auto target = V(targetResult);
            if (!dictionaryClassInfoOf(target.getType(), genContext))
            {
                // `Object.assign(new V(), { y: 9 })`: into the object made, named here (#2216)
                if (arguments.size() > 1 && isa<mlir_ts::ClassType, mlir_ts::ObjectType>(target.getType()))
                {
                    SymbolTableScopeT varScope(symbolTable);
                    GenContext targetGenContext(genContext);
                    targetGenContext.switchCasesScope = nullptr;
                    targetGenContext.allocateVarsInContextThis = false;
                    if (!registerVariable(location, ".assign_target", false, VariableType::Const,
                            [&](mlir::Location, const GenContext &) -> TypeValueInitType { return {target.getType(), target, TypeProvided::Yes}; },
                            targetGenContext, false, true))
                    {
                        return mlir::failure();
                    }

                    auto targetName = nf.createIdentifier(S(".assign_target"));
                    targetName->pos = arguments.front()->pos;
                    targetName->_end = arguments.front()->_end;
                    NodeArray<Expression> namedArguments;
                    namedArguments.push_back(targetName);
                    for (auto argument : llvm::drop_begin(arguments))
                    {
                        namedArguments.push_back(argument);
                    }

                    if (auto assigned = mlirGenObjectAssignFields(location, namedArguments, target.getType(), genContext))
                    {
                        return assigned.value();
                    }
                }

                emitError(location) << TSLANG_CODE(20474) << "'Object.assign' into a value of type '" << to_print(target.getType())
                                    << "' is not supported: its keys are fixed when it is made; give it a dictionary";
                return mlir::failure();
            }

            for (auto [index, source] : llvm::enumerate(arguments))
            {
                if (index == 0)
                {
                    continue;
                }

                auto sourceResult = mlirGen(source, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(sourceResult)
                // -mm=own: a literal given (`Object.assign(d, { a: "z" + i })`) goes into a local of its own, which gives
                // back what it holds once its strings are copied into the dictionary: left in a slot nothing owns, they
                // were never given back
                auto sourceValue = ownedLiteralArgument(loc(source), source, V(sourceResult), genContext);
                if (mlir::failed(mlirGenSpreadIntoDictionary(loc(source), target, sourceValue, genContext)))
                {
                    return mlir::failure();
                }
            }

            return target;
        }

        if (method == "getOwnPropertyNames")
        {
            method = "keys";
        }

        auto argument = arguments.front();
        auto result = mlirGen(argument, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto objectValue = V(result);
        // an object literal frozen where a type is declared (`const o: { q: number } = Object.freeze({ q: 1 })`): made of
        // that type first. Converted after it, the object the program has was another than the frozen one (#2166)
        if (auto receiverObject = dyn_cast_or_null<mlir_ts::ObjectType>(genContext.receiverType);
            receiverObject && (method == "freeze" || method == "seal" || method == "preventExtensions")
            && isa<mlir_ts::TupleType>(receiverObject.getStorageType()) && objectValue.getType() != genContext.receiverType
            && isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType>(objectValue.getType()))
        {
            CAST(objectValue, location, genContext.receiverType, objectValue, genContext);
        }

        // the enum itself, named (a value of it is a number or a string): its members
        if (auto enumType = dyn_cast<mlir_ts::EnumType>(objectValue.getType());
            enumType && objectValue.getDefiningOp<mlir_ts::ConstantOp>()
            && isa<mlir::DictionaryAttr>(objectValue.getDefiningOp<mlir_ts::ConstantOp>().getValue())
            && (method == "keys" || method == "values" || method == "entries"))
        {
            SmallVector<std::pair<std::string, mlir::Attribute>> entries;
            enumKeysAndValues(enumType, entries);

            auto constantOf = [&](mlir::Attribute attr) -> Expression {
                if (auto text = dyn_cast<mlir::StringAttr>(attr))
                {
                    return nf.createStringLiteral(stows(text.getValue().str()));
                }

                auto intAttr = dyn_cast<mlir::IntegerAttr>(attr);
                auto number = intAttr ? llvm::toString(intAttr.getValue(), 10, !intAttr.getType().isUnsignedInteger())
                                      : numberToJSString(mlir::cast<mlir::FloatAttr>(attr).getValueAsDouble());
                auto negative = StringRef(number).starts_with("-");
                auto literal = nf.createNumericLiteral(stows(negative ? number.substr(1) : number), TokenFlags::None);
                return negative ? nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::MinusToken), literal).as<Expression>()
                                : literal.as<Expression>();
            };

            NodeArray<Expression> members;
            for (auto &[key, value] : entries)
            {
                if (method == "entries")
                {
                    NodeArray<Expression> pair;
                    pair.push_back(nf.createStringLiteral(stows(key)));
                    pair.push_back(constantOf(value));
                    members.push_back(nf.createArrayLiteralExpression(pair, false));
                    continue;
                }

                members.push_back(method == "keys" ? nf.createStringLiteral(stows(key)).as<Expression>() : constantOf(value));
            }

            auto membersLiteral = nf.createArrayLiteralExpression(members, false);
            membersLiteral->pos = argument->pos;
            membersLiteral->_end = argument->_end;
            auto membersResult = mlirGen(membersLiteral.as<Expression>(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(membersResult)
            auto membersValue = V(membersResult);
            auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(membersValue.getType());
            // (its values are of the enum, #1601; not of one of numbers and strings, as enumOfMemberAccess says)
            if (method == "values" && constArrayType && !isa<mlir_ts::UnionType>(enumType.getElementType()))
            {
                return cast(location, getArrayType(enumType), membersValue, genContext);
            }

            return constArrayType
                ? cast(location, mlir_ts::ArrayType::get(mth.wideStorageType(mth.stripLiteralType(constArrayType.getElementType()))),
                       membersValue, genContext)
                : ValueOrLogicalResult(membersValue);
        }

        // `Object.keys(g[k])`, an element of a dictionary: what it holds, as `g[k].x` reads it. TypeScript's type of it
        // has no `undefined` (#1680)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(objectValue.getType());
            optionalType && (method == "keys" || method == "values" || method == "entries"
                             // (`Object.isSealed(m.groups!)` was told as an object's of fixed fields: true)
                             || (dictionaryClassInfoOf(optionalType.getElementType(), genContext)
                                 && llvm::is_contained({"preventExtensions", "seal", "freeze", "isExtensible", "isSealed", "isFrozen"}, method))))
        {
            SmallVector<std::string> keysOfIt;
            auto elementType = optionalType.getElementType();
            if (dictionaryClassInfoOf(elementType, genContext) || forInFieldKeys(elementType, keysOfIt))
            {
                CAST(objectValue, location, elementType, objectValue, genContext);
            }
        }

        auto isAny = isa<mlir_ts::AnyType, mlir_ts::UnknownType>(objectValue.getType())
                     || (isBoxedObject(objectValue.getType()) && (method == "values" || method == "entries"));
        // a value of type `object` (object<any>): its keys, as an `any`'s, are known at run time only. So are those of the
        // object an interface value holds (#1663)
        if (method == "keys")
        {
            isAny = isAny || isInterfaceOrMissing(objectValue.getType()) || isUnionOfClasses(objectValue.getType(), genContext);
            // (and an object of a class with subclasses: those of its own class, #3067)
            if (auto classType = dyn_cast<mlir_ts::ClassType>(objectValue.getType()); classType && !isAny && mayHoldSubclass(classType))
            {
                requestMemberTable(classType);
                isAny = true;
            }

            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(objectValue.getType()))
            {
                isAny = isAny || isa<mlir_ts::AnyType>(objectType.getStorageType());
            }
        }

        auto dictionaryInfo = dictionaryClassInfoOf(objectValue.getType(), genContext);
        auto isDictionary = dictionaryInfo != nullptr;

        auto closeLevel = method == "preventExtensions" ? 1 : method == "seal" ? 2 : method == "freeze" ? 3 : 0;
        if (closeLevel || method == "isExtensible" || method == "isSealed" || method == "isFrozen")
        {
            auto levelValue = [&](int level) -> mlir::Value {
                return builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(level));
            };

            // how far it is closed: 0 open, 1 no key added, 2 nor deleted, 3 nor any value written
            mlir::Value closed;
            // a dictionary of a library older than its `close` and `closed` (or a program's own) is never closed
            if (isDictionary && (dictionaryInfo->getMethodIndex("close") < 0 || dictionaryInfo->getMethodIndex("closed") < 0))
            {
                if (closeLevel)
                {
                    emitError(location) << TSLANG_CODE(20475) << "'Object." << method << "' of a dictionary needs the default library's '"
                                        << OBJECT_DICTIONARY_CLASS_NAME << "' with 'close' and 'closed', which are not there";
                    return mlir::failure();
                }

                return V(builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(method == "isExtensible")));
            }

            if (isDictionary)
            {
                if (closeLevel)
                {
                    SmallVector<mlir::Value, 4> operands{levelValue(closeLevel)};
                    auto closeResult = mlirGenDictionaryCall(location, objectValue, "close", operands, genContext);
                    if (mlir::failed(closeResult.result))
                    {
                        return mlir::failure();
                    }

                    return objectValue;
                }

                SmallVector<mlir::Value, 4> noOperands;
                auto closedResult = mlirGenDictionaryCall(location, objectValue, "closed", noOperands, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(closedResult)
                CAST(closed, location, getNumberType(), V(closedResult), genContext);
            }
            else if (isAny)
            {
                mlir::Value box = objectValue;
                if (!isa<mlir_ts::AnyType>(box.getType()))
                {
                    CAST(box, location, getAnyType(), box, genContext);
                }

                auto noKey = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
                if (closeLevel)
                {
                    auto closeResult = mlirGenAnyKey(location, box, noKey, ANY_KEYS_OP_CLOSE, genContext, levelValue(closeLevel));
                    if (mlir::failed(closeResult.result))
                    {
                        return mlir::failure();
                    }

                    return objectValue;
                }

                auto closedResult = mlirGenAnyKey(location, box, noKey, ANY_KEYS_OP_CLOSED, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(closedResult)
                closed = V(closedResult);
            }
            else
            {
                // an object whose fields are fixed (an object literal's, a class's): Object.freeze registers it with the
                // default library (__object_freeze), Object.isFrozen asks it, and a write to a field of it in a program that
                // freezes throws (frozenFieldWriteCheck; #1787, USER RULING 2026-12-18)
                // (an `as const` object is held by its fields, with no address to know it by: frozen, it is an object, #2138.
                // An array is known by its elements)
                if (closeLevel == 3 && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(objectValue.getType()))
                {
                    auto tupleType = mth.convertConstTupleTypeToTupleType(objectValue.getType());
                    auto fields = mlir::cast<mlir_ts::TupleType>(tupleType).getFields();
                    if (!fields.empty() && llvm::all_of(fields, [](auto &field) { return !!field.id; }))
                    {
                        CAST(objectValue, location, mlir_ts::ObjectType::get(tupleType), objectValue, genContext);
                    }
                }

                if (isa<mlir_ts::ConstArrayType>(objectValue.getType()))
                {
                    CAST(objectValue, location, getArrayType(mlir::cast<mlir_ts::ConstArrayType>(objectValue.getType()).getElementType()), objectValue, genContext);
                }

                auto fixedObject = isa<mlir_ts::ObjectType, mlir_ts::ClassType, mlir_ts::ArrayType>(objectValue.getType());
                if (fixedObject && (closeLevel == 3 || method == "isFrozen"))
                {
                    if (auto registryCall = mlirGenFrozenRegistryCall(location, closeLevel == 3 ? "__object_freeze" : "__object_is_frozen",
                                                                      objectValue, genContext))
                    {
                        auto called = *registryCall;
                        EXIT_IF_FAILED(called)
                        if (closeLevel == 3)
                        {
                            return objectValue;
                        }

                        return called;
                    }
                }

                if (closeLevel)
                {
                    return objectValue;
                }

                auto type = mth.stripLiteralType(mth.stripOptionalType(objectValue.getType()));
                auto level = isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(type) ? 0
                             : mth.isNumericType(type) ||
                                     isa<mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::NullType, mlir_ts::UndefinedType>(type)
                                 ? 3
                                 : 2;
                auto answer = method == "isExtensible" ? level == 0 : method == "isSealed" ? level >= 2 : level == 3;
                return V(builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(answer)));
            }

            auto compare = [&](SyntaxKind op, int level) -> mlir::Value {
                return builder.create<mlir_ts::LogicalBinaryOp>(location, getBooleanType(), builder.getI32IntegerAttr((int)op),
                                                                closed, levelValue(level));
            };

            return method == "isExtensible" ? compare(SyntaxKind::EqualsEqualsToken, 0)
                   : method == "isSealed"   ? compare(SyntaxKind::GreaterThanEqualsToken, 2)
                                            : compare(SyntaxKind::EqualsEqualsToken, 3);
        }

        // an `any`'s keys are known at run time only: its keys adapter lists them (ANY_KEYS_OP_KEYS)
        if (method == "keys" && isAny)
        {
            if (!isa<mlir_ts::AnyType>(objectValue.getType()))
            {
                CAST(objectValue, location, getAnyType(), objectValue, genContext);
            }

            auto noKey = builder.create<mlir_ts::UndefOp>(location, getUndefinedType());
            return mlirGenAnyKey(location, objectValue, noKey, ANY_KEYS_OP_KEYS, genContext);
        }

        // its values and entries, read by those keys (#2236). Not under -mm=own, which reads no `any` by key
        if (isAny && (method == "values" || method == "entries") && compileOptions.memoryModel != MemoryModelOwn)
        {
            if (!isa<mlir_ts::AnyType>(objectValue.getType()))
            {
                CAST(objectValue, location, getAnyType(), objectValue, genContext);
            }

            auto entries = method == "entries";
            auto read = helperFunction(entries ? ".any_entries" : ".any_values",
                entries ? "function __any_entries<T>(o: T): [string, any][] {\nconst r: [string, any][] = [];\n"
                          "for (const k in o) r.push([k, o[k]]);\nreturn r;\n}\n"
                        : "function __any_values<T>(o: T): any[] {\nconst r: any[] = [];\n"
                          "for (const k in o) r.push(o[k]);\nreturn r;\n}\n");
            if (!read)
            {
                return mlir::failure();
            }

            SmallVector<mlir::Value, 4> operands{objectValue};
            return mlirGenCallExpression(location, read, {}, operands, genContext);
        }

        // a dictionary's keys, values or entries, in the order its entries were added
        if (isDictionary)
        {
            if (method == "keys")
            {
                SmallVector<mlir::Value, 4> noOperands;
                return mlirGenDictionaryCall(location, objectValue, "keys", noOperands, genContext);
            }

            auto function = libraryFunction(method == "values" ? OBJECT_DICTIONARY_VALUES_NAME : OBJECT_DICTIONARY_ENTRIES_NAME);
            if (!function)
            {
                return mlir::failure();
            }

            SmallVector<mlir::Value, 4> operands{objectValue};
            return mlirGenCallExpression(location, function, {}, operands, genContext);
        }

        // the keys of an object of one of several shapes are those of the shape it is (as `for...in` walks them, #1569)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(objectValue.getType());
            unionType && method == "keys" && isUnionToldApartByTag(location, unionType, false, true)
            && llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                   SmallVector<std::string> memberKeys;
                   return forInFieldKeys(member, memberKeys);
               }))
        {
            auto keysType = mlir_ts::ArrayType::get(getStringType());
            return mlirGenOfUnionMember(location, keysType, objectValue, [&](mlir::Value memberValue) -> ValueOrLogicalResult {
                SmallVector<std::string> memberKeys;
                forInFieldKeys(memberValue.getType(), memberKeys);
                NodeArray<Expression> names;
                for (auto &key : memberKeys)
                {
                    names.push_back(nf.createStringLiteral(stows(key)));
                }

                auto namesLiteral = nf.createArrayLiteralExpression(names, false);
                namesLiteral->pos = argument->pos;
                namesLiteral->_end = argument->_end;
                auto result = mlirGen(namesLiteral.as<Expression>(), genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                return cast(location, keysType, V(result), genContext);
            }, genContext);
        }

        SmallVector<std::string> keys;
        if (!forInFieldKeys(objectValue.getType(), keys))
        {
            emitError(location) << TSLANG_CODE(20476) << "'Object." << method << "' of a value of type '" << to_print(objectValue.getType())
                                << "' is not supported: its keys are not known; give it an object or a tuple";
            return mlir::failure();
        }

        // the object, by a name of its own, read once
        SymbolTableScopeT objectScope(symbolTable);
        auto objectName = StringRef(".object_builtin_arg");
        auto varDecl = std::make_shared<VariableDeclarationDOM>(objectName, objectValue.getType(), location);
        declare(location, varDecl, objectValue, genContext);

        NodeArray<Expression> elements;
        SmallVector<Expression> reads;
        for (auto &key : keys)
        {
            auto keyLiteral = nf.createStringLiteral(stows(key));
            auto readField = [&]() -> Expression {
                return nf.createElementAccessExpression(nf.createIdentifier(stows(objectName.str())),
                                                        nf.createStringLiteral(stows(key)));
            };
            // `key?: T`: only where the object has it, `...(o.key !== undefined ? ["key"] : [])` (#1696)
            auto isOptional = isOptionalField(objectValue.getType(), key);
            auto read = isOptional ? nf.createNonNullExpression(readField()).as<Expression>() : readField();
            reads.push_back(read);
            Expression element = keyLiteral;
            if (method == "values")
            {
                element = read;
            }
            else if (method == "entries")
            {
                NodeArray<Expression> pair;
                pair.push_back(keyLiteral);
                pair.push_back(read);
                element = nf.createArrayLiteralExpression(pair, false);
            }

            if (isOptional)
            {
                NodeArray<Expression> one;
                one.push_back(element);
                auto isThere = nf.createBinaryExpression(readField(), nf.createToken(SyntaxKind::ExclamationEqualsEqualsToken),
                                                         nf.createIdentifier(S(UNDEFINED_NAME)));
                element = nf.createSpreadElement(nf.createConditionalExpression(
                    isThere, nf.createToken(SyntaxKind::QuestionToken), nf.createArrayLiteralExpression(one, false),
                    nf.createToken(SyntaxKind::ColonToken), nf.createArrayLiteralExpression(NodeArray<Expression>(), false)));
            }

            elements.push_back(element);
        }

        auto arrayLiteral = nf.createArrayLiteralExpression(elements, false);
        // the positions of the call, for the diagnostics of what is made of it
        arrayLiteral->pos = argument->pos;
        arrayLiteral->_end = argument->_end;
        GenContext arrayGenContext(genContext);
        arrayGenContext.receiverType = mlir::Type();
        auto anyOptional = llvm::any_of(keys, [&](StringRef key) { return isOptionalField(objectValue.getType(), key); });
        // the values of an `as const` object keep their literal types, `const all: C[] = Object.values(COLORS)` (#2363)
        auto literalValues = false;
        if (method == "values" && !anyOptional && !keys.empty())
        {
            literalValues = llvm::all_of(reads, [&](Expression read) {
                auto literalType = dyn_cast_or_null<mlir_ts::LiteralType>(evaluate(read, genContext));
                return literalType && isa<mlir_ts::StringType>(literalType.getElementType());
            });
        }

        if ((method == "entries" || (method == "values" && (anyOptional || literalValues))) && !keys.empty())
        {
            // `[string, T][]`, T of every value: a pair made on its own is an array of keys and values both (#1609). And `T[]`
            // of the values, some of which are there or not: an array of each one's own otherwise
            SmallVector<mlir::Type> valueTypes;
            for (auto [read, key] : llvm::zip(reads, keys))
            {
                auto valueType = evaluate(read, genContext);
                if (!valueType)
                {
                    return mlir::failure();
                }

                if (isOptionalField(objectValue.getType(), key))
                {
                    valueType = mth.stripOptionalType(valueType);
                }

                auto keptLiteral = false;
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(valueType))
                {
                    keptLiteral = isa<mlir_ts::StringType>(literalType.getElementType());
                }

                if (!keptLiteral)
                {
                    valueType = mth.wideStorageType(mth.stripLiteralType(valueType));
                }

                if (!llvm::is_contained(valueTypes, valueType))
                {
                    valueTypes.push_back(valueType);
                }
            }

            // (literal types only where every value has one)
            if (!llvm::all_of(valueTypes, [](mlir::Type type) { return isa<mlir_ts::LiteralType>(type); }))
            {
                SmallVector<mlir::Type> wideTypes;
                for (auto type : valueTypes)
                {
                    auto wideType = mth.wideStorageType(mth.stripLiteralType(type));
                    if (!llvm::is_contained(wideTypes, wideType))
                    {
                        wideTypes.push_back(wideType);
                    }
                }

                valueTypes = wideTypes;
            }

            auto valueType = valueTypes.size() == 1 ? valueTypes.front() : unionOfFieldTypes(location, valueTypes);
            SmallVector<mlir_ts::FieldInfo> pairFields{{mlir::Attribute(), getStringType(), false, mlir_ts::AccessLevel::Public}, {mlir::Attribute(), valueType, false, mlir_ts::AccessLevel::Public}};
            arrayGenContext.receiverType = getArrayType(method == "values" ? valueType : mlir::Type(getTupleType(pairFields)));
        }

        auto arrayResult = mlirGen(arrayLiteral.as<Expression>(), arrayGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(arrayResult)

        // a new array each call, as mutable as any (`Object.keys(o).push("b")`): not a constant literal's
        auto arrayValue = V(arrayResult);
        if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(arrayValue.getType()))
        {
            auto elementType = mth.wideStorageType(mth.stripLiteralType(constArrayType.getElementType()));
            return cast(location, mlir_ts::ArrayType::get(elementType), arrayValue, genContext);
        }

        return arrayValue;
    }

    // `Promise.allSettled([f(1), g()])`: a promise is its value, settled already, so one that is rejected threw while the
    // array was made, and allSettled never ran (#1555). Each element is made in a function that catches what it throws:
    //   [settle(() => f(1)), settle(() => g())]       xs.map(x => f(x)) -> xs.map(x => settle(() => f(x)))
    // Nothing for any other argument - an array made before has thrown already.
    Expression MLIRGenImpl::allSettledOfCalls(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = callExpression->expression;
        if (callee != SyntaxKind::PropertyAccessExpression || callExpression->arguments.size() != 1)
        {
            return undefined;
        }

        auto access = callee.as<PropertyAccessExpression>();
        if (access->expression != SyntaxKind::Identifier || MLIRHelper::getName(access->expression.as<Identifier>()) != "Promise"
            || !llvm::is_contained({"allSettled", "any"}, MLIRHelper::getName(access->name)) || symbolTable.lookup("Promise").first)
        {
            return undefined;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto made, auto source) {
            made->pos = source->pos;
            made->_end = source->_end;
            return made;
        };
        // (what runs in a function of its own can't await for the one around it)
        auto awaits = [&](Node node) {
            auto found = false;
            FilterVisitorSkipFuncsAST<Node> visitor(SyntaxKind::AwaitExpression, [&](auto) { found = true; });
            visitor.visit(node);
            return found;
        };
        auto settled = [&](ModifiersArray modifiers, Node body) -> Expression {
            auto thunk = placed(nf.createArrowFunction(modifiers, undefined, NodeArray<ParameterDeclaration>(), undefined,
                                                       nf.createToken(SyntaxKind::EqualsGreaterThanToken), body), body);
            NodeArray<Expression> arguments;
            arguments.push_back(thunk);
            // (one that moves its reason, or keeps none, for Promise.any under -mm=own: mlirGen(CallExpression), #2014, #2112)
            auto ownAny = MLIRHelper::getName(access->name) == "any" && compileOptions.memoryModel == MemoryModelOwn;
            auto settleName = !ownAny ? S(".settle") : settledReasonsDropped ? S(".settle_value") : S(".settle_moved");
            return placed(nf.createCallExpression(placed(nf.createIdentifier(settleName), body),
                                                  undefined, arguments),
                          body);
        };

        auto argument = stripParentheses(callExpression->arguments.front());
        if (argument == SyntaxKind::ArrayLiteralExpression)
        {
            // (values that call nothing can't throw: the library's own, whose result says each is fulfilled)
            auto calls = false;
            FilterVisitorSkipFuncsAST<CallExpression> callVisitor(SyntaxKind::CallExpression, [&](auto) { calls = true; });
            callVisitor.visit(argument);
            if (!calls)
            {
                return undefined;
            }

            NodeArray<Expression> elements;
            for (auto element : argument.as<ArrayLiteralExpression>()->elements)
            {
                if (element == SyntaxKind::SpreadElement || element == SyntaxKind::OmittedExpression || awaits(element))
                {
                    return undefined;
                }

                // (a call of a function that returns nothing - one that only throws, `async function bad() { throw e; }` -
                // gives `undefined`, as in JavaScript: its value, made an `any`, made Promise.any's of all of them one,
                // whose `then` was looked up at run time, #2014)
                // (a call of no value has no type to evaluate: its callee is a function of no result)
                auto calleeType = element == SyntaxKind::CallExpression
                                      ? evaluate(element.as<CallExpression>()->expression, genContext)
                                      : mlir::Type();
                auto returnsNothing = calleeType && mth.isAnyFunctionType(calleeType) && !mth.isGenericType(calleeType)
                                      && (!mth.hasReturnTypeFromFuncRef(calleeType)
                                          || isa<mlir_ts::VoidType>(mth.getReturnTypeFromFuncRef(calleeType)));
                if (returnsNothing)
                {
                    auto nothing = placed(nf.createIdentifier(S("undefined")), element);
                    element = placed(nf.createParenthesizedExpression(placed(
                                         nf.createBinaryExpression(element, nf.createToken(SyntaxKind::CommaToken), nothing), element)),
                                     element);
                }

                elements.push_back(settled(undefined, element));
            }

            return elements.empty() ? Expression() : placed(nf.createArrayLiteralExpression(elements, false), argument).as<Expression>();
        }

        if (argument == SyntaxKind::CallExpression)
        {
            auto mapCall = argument.as<CallExpression>();
            if (mapCall->expression != SyntaxKind::PropertyAccessExpression || mapCall->arguments.size() != 1
                || MLIRHelper::getName(mapCall->expression.as<PropertyAccessExpression>()->name) != "map")
            {
                return undefined;
            }

            auto callback = stripParentheses(mapCall->arguments.front());
            NodeArray<ParameterDeclaration> parameters;
            Expression body = undefined;
            if (callback == SyntaxKind::ArrowFunction)
            {
                auto arrow = callback.as<ArrowFunction>();
                parameters = arrow->parameters;
                body = settled(arrow->modifiers, arrow->body);
            }
            else if (callback == SyntaxKind::Identifier)
            {
                auto name = placed(nf.createIdentifier(S(".settled")), callback);
                parameters.push_back(placed(nf.createParameterDeclaration(undefined, undefined, name), callback));
                NodeArray<Expression> callArguments;
                callArguments.push_back(placed(nf.createIdentifier(S(".settled")), callback));
                body = settled(undefined, placed(nf.createCallExpression(callback, undefined, callArguments), callback));
            }
            else
            {
                return undefined;
            }

            NodeArray<Expression> mapArguments;
            mapArguments.push_back(placed(nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                                 nf.createToken(SyntaxKind::EqualsGreaterThanToken), body), callback));
            return placed(nf.createCallExpression(mapCall->expression, undefined, mapArguments), argument).as<Expression>();
        }

        return undefined;
    }

    // `{ next(v) { ... } }` for `{ next(v: number, w: string): void }`: a method that takes what it is called with, the rest
    // unused. Of fewer parameters it was another type, and the literal copied for it
    void MLIRGenImpl::takeAllParametersOfMethod(ObjectLiteralElementLike property, mlir_ts::TupleType receiverTuple,
                                                const GenContext &genContext)
    {
        FunctionLikeDeclarationBase function;
        PropertyName name;
        if (property == SyntaxKind::MethodDeclaration)
        {
            function = property.as<FunctionLikeDeclarationBase>();
            name = property.as<MethodDeclaration>()->name;
        }
        else if (property == SyntaxKind::PropertyAssignment)
        {
            auto initializer = property.as<PropertyAssignment>()->initializer;
            if (initializer == SyntaxKind::ArrowFunction || initializer == SyntaxKind::FunctionExpression)
            {
                function = initializer.as<FunctionLikeDeclarationBase>();
                name = property.as<PropertyAssignment>()->name;
            }
        }

        if (!function || !function->body || name == SyntaxKind::ComputedPropertyName || function->typeParameters.size() > 0
            || (function->parameters.size() > 0 && !!function->parameters.back()->dotDotDotToken))
        {
            return;
        }

        auto fieldIndex = receiverTuple.getIndex(TupleFieldName(name, genContext));
        if (fieldIndex < 0)
        {
            return;
        }

        auto fieldType = receiverTuple.getFieldInfo(fieldIndex).type;
        size_t slotParameters = 0;
        if (auto slotType = dyn_cast<mlir_ts::FunctionType>(fieldType))
        {
            if (slotType.isVarArg() || slotType.getNumInputs() == 0 || !isa<mlir_ts::OpaqueType>(slotType.getInput(0)))
            {
                return;
            }

            slotParameters = slotType.getNumInputs() - 1;
        }
        // (a field that holds a function, `{ next: (v: number, w: string) => void }`: a method with a `this` is held in it bound to
        // the object, holdMethodsAsValues. An arrow is adapted to the field's type)
        else if (auto heldType = dyn_cast<mlir_ts::HybridFunctionType>(mth.stripOptionalType(fieldType));
                 heldType && !heldType.isVarArg() && function != SyntaxKind::ArrowFunction
                 && compileOptions.memoryModel != MemoryModelOwn)
        {
            slotParameters = heldType.getNumInputs();
        }

        if (slotParameters <= function->parameters.size())
        {
            return;
        }

        auto saysArguments = false;
        FilterVisitorSkipOwnThisAST<Identifier> argumentsReads(SyntaxKind::Identifier, [&](auto identifier) {
            saysArguments |= MLIRHelper::getName(identifier) == "arguments";
        });
        argumentsReads.visit(function->body);
        if (saysArguments)
        {
            return;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        for (auto index = (unsigned)function->parameters.size(); index < slotParameters; index++)
        {
            auto parameterName = nf.createIdentifier(stows(".unused" + std::to_string(index)));
            auto parameter = nf.createParameterDeclaration(undefined, undefined, parameterName);
            parameterName->pos = parameter->pos = function->pos;
            parameterName->_end = parameter->_end = function->_end;
            parameterName->parent = parameter;
            parameter->parent = function;
            function->parameters.push_back(parameter);
        }
    }

    // `{ next, done() { ... } }` for `{ next(v: number): void; done?(): void }`, `{ f(x) { ... } }` for `{ f: (x: number) => void }`:
    // a field that holds a function, given a method that says no `this` - an arrow, which is what such a field holds
    void MLIRGenImpl::methodAsFunctionField(ObjectLiteralElementLike &property, mlir_ts::TupleType receiverTuple,
                                            const GenContext &genContext)
    {
        auto method = property.as<MethodDeclaration>();
        if (method->name == SyntaxKind::ComputedPropertyName || method->asteriskToken || method->typeParameters.size() > 0 || !method->body
            || compileOptions.memoryModel == MemoryModelOwn)
        {
            return;
        }

        auto fieldIndex = receiverTuple.getIndex(TupleFieldName(method->name, genContext));
        auto fieldType = fieldIndex < 0 ? mlir::Type() : mth.stripOptionalType(receiverTuple.getFieldInfo(fieldIndex).type);
        if (!isa_and_nonnull<mlir_ts::HybridFunctionType>(fieldType))
        {
            return;
        }

        auto saysObject = false;
        FilterVisitorSkipOwnThisAST<Node> thisReads(SyntaxKind::ThisKeyword, [&](auto) { saysObject = true; });
        thisReads.visit(method->body);
        FilterVisitorSkipOwnThisAST<Node> superReads(SyntaxKind::SuperKeyword, [&](auto) { saysObject = true; });
        superReads.visit(method->body);
        FilterVisitorSkipOwnThisAST<Identifier> argumentsReads(SyntaxKind::Identifier, [&](auto identifier) {
            saysObject |= MLIRHelper::getName(identifier) == "arguments";
        });
        argumentsReads.visit(method->body);
        if (saysObject)
        {
            return;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto arrow = nf.createArrowFunction(method->modifiers, undefined, method->parameters, method->type,
                                            nf.createToken(SyntaxKind::EqualsGreaterThanToken), method->body);
        auto assignment = nf.createPropertyAssignment(method->name, arrow);
        arrow->pos = method->pos;
        arrow->_end = method->_end;
        arrow->parent = assignment;
        assignment->pos = method->pos;
        assignment->_end = method->_end;
        assignment->parent = method->parent;
        property = assignment;
    }

    // `{ next }`, `{ next: o.f }` for `{ next(v: number): void }`: a method's slot holds a function called with the object
    // for its `this`, and a function value is called with its captures - put there as it is, it read its arguments one off
    // (#2209). A method that calls it: `next: (a) => next(a)`, of a value read once, when the object is made
    // One that may be undefined, `{ run: f }` of a `f?: (a: number) => void`, `{ run: c ? (a) => a : undefined }` for
    // `{ run?(a: number): void }`: its slot is emptied where it is (`mayBeEmpty`, its field and whether it has a value, #2902)
    mlir::LogicalResult MLIRGenImpl::functionValuesAsMethods(ObjectLiteralExpression objectLiteral, mlir::Type receiverType,
                                                             SmallVector<std::pair<mlir::Attribute, mlir::Value>> &mayBeEmpty,
                                                             const GenContext &genContext)
    {
        auto receiverTuple = dyn_cast_or_null<mlir_ts::TupleType>(MLIRTypeHelper::stripValueType(receiverType));
        auto isHelper = isInHelperSource(loc(objectLiteral), genContext);
        // an interface: its members that may be missing only, any other calls a function value through its table
        auto givenForInterface = false;
        SmallVector<mlir_ts::FieldInfo> interfaceFields;
        if (auto interfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(receiverType); interfaceType && !isHelper
            && mlir::succeeded(mth.getFields(interfaceType, interfaceFields)))
        {
            llvm::erase_if(interfaceFields, [](auto &field) { return !field.isConditional; });
            if (!interfaceFields.empty())
            {
                givenForInterface = true;
                receiverTuple = mlir::cast<mlir_ts::TupleType>(getTupleType(interfaceFields));
            }
        }

        if (isHelper || (!receiverTuple && !literalsOfFunctionValues.contains(objectLiteral.operator->())))
        {
            return mlir::success();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto index = 0;
        for (auto &property : objectLiteral->properties)
        {
            auto madeKey = std::make_pair((void *)objectLiteral.operator->(), index++);
            if (receiverTuple && !givenForInterface && !functionValueMethods.contains(madeKey))
            {
                takeAllParametersOfMethod(property, receiverTuple, genContext);
            }

            if (property == SyntaxKind::MethodDeclaration && receiverTuple && !givenForInterface && !functionValueMethods.contains(madeKey))
            {
                methodAsFunctionField(property, receiverTuple, genContext);
                continue;
            }

            auto variableName = ".function_value_" + std::to_string(objectLiteral->pos.pos) + "_" + std::to_string(madeKey.second);
            Expression value;
            PropertyName name;
            // (made before: the function was generated once already)
            auto made = functionValueMethods.find(madeKey);
            if (made != functionValueMethods.end())
            {
                value = made->second;
            }
            else if (property == SyntaxKind::ShorthandPropertyAssignment)
            {
                name = property.as<ShorthandPropertyAssignment>()->name.as<PropertyName>();
                value = property.as<ShorthandPropertyAssignment>()->name.as<Expression>();
            }
            else if (property == SyntaxKind::PropertyAssignment)
            {
                name = property.as<PropertyAssignment>()->name;
                value = property.as<PropertyAssignment>()->initializer;
            }

            if (!value || (name && !receiverTuple))
            {
                continue;
            }

            // (given a place of its own, where the program writes the member through an interface, #2954)
            if (givenForInterface && isPlaceOfOptionalField(value))
            {
                continue;
            }

            GenContext valueGenContext(genContext);
            valueGenContext.clearReceiverTypes();
            // a function written there takes the member's parameters
            auto isFunction = [](Expression yielded) {
                return yielded == SyntaxKind::ArrowFunction || yielded == SyntaxKind::FunctionExpression;
            };
            auto memberName = name ? name : property.as<PropertyAssignment>()->name;
            if (receiverTuple && memberName != SyntaxKind::ComputedPropertyName && yieldsExpression(value, isFunction))
            {
                auto fieldIndex = receiverTuple.getIndex(TupleFieldName(memberName, genContext));
                auto slotType = fieldIndex < 0 ? mlir_ts::FunctionType()
                    : dyn_cast<mlir_ts::FunctionType>(mth.stripOptionalType(receiverTuple.getFieldInfo(fieldIndex).type));
                if (slotType && slotType.getNumInputs() > 0 && isa<mlir_ts::OpaqueType>(slotType.getInput(0)) && !mth.isGenericType(slotType))
                {
                    valueGenContext.receiverFuncType = mlir_ts::HybridFunctionType::get(
                        builder.getContext(), slotType.getInputs().drop_front(), slotType.getResults(), slotType.isVarArg());
                }
            }

            if (name)
            {
                auto function = stripParentheses(value);
                if (name == SyntaxKind::ComputedPropertyName || function == SyntaxKind::ArrowFunction
                    || function == SyntaxKind::FunctionExpression)
                {
                    continue;
                }

                auto fieldIndex = receiverTuple.getIndex(TupleFieldName(name, genContext));
                auto slotType = fieldIndex < 0 ? mlir_ts::FunctionType()
                    : dyn_cast<mlir_ts::FunctionType>(mth.stripOptionalType(receiverTuple.getFieldInfo(fieldIndex).type));
                if (!slotType || slotType.getNumInputs() == 0 || slotType.isVarArg() || !isa<mlir_ts::OpaqueType>(slotType.getInput(0)))
                {
                    continue;
                }

                auto valueType = evaluate(value, valueGenContext);
                auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(valueType);
                if (optionalType)
                {
                    valueType = optionalType.getElementType();
                }

                if (!valueType || !mth.isAnyFunctionType(valueType) || mth.isGenericType(valueType) || (givenForInterface && !optionalType && !yieldsExpression(value, isFunction)))
                {
                    continue;
                }

                // (a method read off another object, `{ next: o.next }`, is one: its `this` is the object it is put in)
                auto valueInputs = mth.getParamsFromFuncRef(valueType);
                auto valueInputsCount = (unsigned)valueInputs.size();
                if (isa<mlir_ts::BoundFunctionType>(valueType) && valueInputsCount > 0)
                {
                    valueInputsCount--;
                }

                auto firstObject = valueInputs.empty() ? mlir_ts::ObjectType() : dyn_cast<mlir_ts::ObjectType>(valueInputs.front());
                if (!valueInputs.empty() && (isa<mlir_ts::OpaqueType>(valueInputs.front())
                                             || (firstObject && isa<mlir_ts::ObjectStorageType>(firstObject.getStorageType()))))
                {
                    continue;
                }

                auto placed = [&](auto node) {
                    node->pos = value->pos;
                    node->_end = value->_end;
                    return node;
                };

                auto given = slotType.getNumInputs() - 1;
                auto count = mth.getVarArgFromFuncRef(valueType) ? given : std::min<unsigned>(given, valueInputsCount);
                NodeArray<ParameterDeclaration> parameters;
                NodeArray<Expression> callArguments;
                for (auto parameterIndex = 0U; parameterIndex < given; parameterIndex++)
                {
                    auto parameterName = stows(".a" + std::to_string(parameterIndex));
                    parameters.push_back(placed(nf.createParameterDeclaration(undefined, undefined, placed(nf.createIdentifier(parameterName)))));
                    if (parameterIndex < count)
                    {
                        callArguments.push_back(placed(nf.createIdentifier(parameterName)));
                    }
                }

                Expression callee = placed(nf.createIdentifier(stows(variableName)));
                if (optionalType)
                {
                    callee = placed(nf.createNonNullExpression(callee));
                }

                auto call = placed(nf.createCallExpression(callee, undefined, callArguments));
                auto arrow = placed(nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                           nf.createToken(SyntaxKind::EqualsGreaterThanToken), call));
                auto assignment = nf.createPropertyAssignment(name, arrow);
                assignment->pos = property->pos;
                assignment->_end = property->_end;
                assignment->parent = objectLiteral;
                arrow->parent = assignment;
                property = assignment;
                functionValueMethods[madeKey] = value;
                literalsOfFunctionValues.insert(objectLiteral.operator->());
            }

            auto result = mlirGen(value, valueGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto functionValue = V(result);
            if (isa<mlir_ts::OptionalType>(functionValue.getType()))
            {
                mayBeEmpty.push_back({TupleFieldName(memberName, genContext),
                                      builder.create<mlir_ts::HasValueOp>(loc(value), getBooleanType(), functionValue)});
            }

            valueGenContext.clearReceiverTypes();
            valueGenContext.switchCasesScope = nullptr;
            valueGenContext.allocateVarsInContextThis = false;
            if (!registerVariable(loc(value), StringRef(variableName).copy(stringAllocator), false, VariableType::Const,
                    [&](mlir::Location, const GenContext &) -> TypeValueInitType { return {functionValue.getType(), functionValue, TypeProvided::Yes}; },
                    valueGenContext, false, true))
            {
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    bool MLIRGenImpl::isConverterName(Expression expression, const GenContext &genContext)
    {
        return expression == SyntaxKind::Identifier
            && llvm::is_contained({"String", "Number", "Boolean", "BigInt"}, MLIRHelper::getName(expression.as<Identifier>()))
            && isa_and_nonnull<mlir_ts::ClassType>(evaluate(expression, genContext));
    }

    // whether the parentheses closed at `closeIndex` of a regular expression's text are a group that is captured
    static bool isCapturing(StringRef text, size_t closeIndex)
    {
        SmallVector<size_t> opened;
        auto inClass = false;
        for (size_t index = 0; index < closeIndex; index++)
        {
            if (text[index] == '\\')
            {
                index++;
            }
            else if (text[index] == '[')
            {
                inClass = true;
            }
            else if (text[index] == ']')
            {
                inClass = false;
            }
            else if (text[index] == '(' && !inClass)
            {
                opened.push_back(index);
            }
            else if (text[index] == ')' && !inClass && !opened.empty())
            {
                opened.pop_back();
            }
        }

        auto rest = opened.empty() ? StringRef() : text.substr(opened.back() + 1);
        return !opened.empty()
            && (!rest.starts_with("?") || (rest.starts_with("?<") && !rest.starts_with("?<=") && !rest.starts_with("?<!")));
    }

    // A replacer's groups, offset and string come as texts from the library's `__replaceWith`: `(m, l: string, off: number) => ...`
    // was refused, and an untyped offset was a string (`off + 1` of 2 gave "21"). One with a number among its parameters is
    // given as `(m, ...r) => (replacer)(m, r[0], +r[1])` (#2261). Where the offset is, a regular expression or a text written
    // there says; else only the parameters' types do
    // A group that may take no part in a match is undefined then (#2372): a parameter with no type written that is given one, or
    // one said to take undefined, gets it, from the library's `__replaceWithGroups` (`takesGroups`)
    Expression MLIRGenImpl::replacerOfTexts(Expression pattern, Expression replacer, bool &takesGroups, const GenContext &genContext)
    {
        takesGroups = false;
        auto given = stripParentheses(replacer);
        if (given != SyntaxKind::ArrowFunction && given != SyntaxKind::FunctionExpression)
        {
            return replacer;
        }

        auto offsetIndex = -1;
        SmallVector<bool> mayBeMissing;
        auto patternGiven = stripParentheses(pattern);
        if (patternGiven == SyntaxKind::StringLiteral)
        {
            offsetIndex = 1;
        }
        else if (patternGiven == SyntaxKind::RegularExpressionLiteral)
        {
            auto text = convertWideToUTF8(patternGiven.as<RegularExpressionLiteral>()->text);
            auto groups = 0;
            auto inClass = false;
            // the parentheses open there: the groups before each, and whether it has an alternative
            struct OpenedParentheses { size_t groupsBefore; bool hasAlternative; bool isNegative; };
            SmallVector<OpenedParentheses> opened{{0, false, false}};
            auto groupsOf = [&](const OpenedParentheses &parentheses) {
                std::fill(mayBeMissing.begin() + parentheses.groupsBefore, mayBeMissing.end(), true);
            };
            for (size_t index = 0; index < text.size(); index++)
            {
                if (text[index] == '\\')
                {
                    index++;
                }
                else if (text[index] == '[')
                {
                    inClass = true;
                }
                else if (text[index] == ']')
                {
                    inClass = false;
                }
                else if (text[index] == '(' && !inClass)
                {
                    auto rest = StringRef(text).substr(index + 1);
                    opened.push_back({mayBeMissing.size(), false, rest.starts_with("?!") || rest.starts_with("?<!")});
                    if (!rest.starts_with("?") || (rest.starts_with("?<") && !rest.starts_with("?<=") && !rest.starts_with("?<!")))
                    {
                        groups++;
                        mayBeMissing.push_back(false);
                    }
                }
                else if (text[index] == '|' && !inClass)
                {
                    opened.back().hasAlternative = true;
                }
                else if (text[index] == ')' && !inClass && opened.size() > 1)
                {
                    // `(...)?`, `(...)*`, `(...){0,2}`
                    auto closed = opened.pop_back_val();
                    auto after = StringRef(text).substr(index + 1);
                    auto mayBeNone = after.starts_with("?") || after.starts_with("*") || after.starts_with("{0");
                    // (an alternative leaves out the groups in it, not the one it is in)
                    if (closed.hasAlternative && !mayBeNone && !closed.isNegative)
                    {
                        auto isGroup = closed.groupsBefore < mayBeMissing.size() && isCapturing(text, index);
                        closed.groupsBefore += isGroup;
                        groupsOf(closed);
                    }
                    else if (mayBeNone || closed.isNegative)
                    {
                        groupsOf(closed);
                    }
                }
            }

            if (opened.front().hasAlternative)
            {
                groupsOf(opened.front());
            }

            offsetIndex = groups + 1;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto parameters = given.as<FunctionLikeDeclarationBase>()->parameters;
        auto takesNumber = false;
        // (a RegExp kept in a variable has groups known to nobody here: only what is written says)
        auto isRegExp = [&]() {
            auto patternType = patternGiven == SyntaxKind::StringLiteral ? mlir::Type() : evaluate(pattern, genContext);
            auto classType = dyn_cast_or_null<mlir_ts::ClassType>(patternType);
            return classType && classType.getName().getValue() == "RegExp";
        };
        auto takesUndefined = [&](size_t index, ParameterDeclaration parameter) {
            if (index == 0 || (int)index == offsetIndex)
            {
                return false;
            }

            if (!parameter->type)
            {
                return !parameter->initializer && index - 1 < mayBeMissing.size() && mayBeMissing[index - 1];
            }

            return !!parameter->questionToken
                || (parameter->type == SyntaxKind::UnionType
                    && llvm::any_of(parameter->type.as<UnionTypeNode>()->types, [](auto member) { return member == SyntaxKind::UndefinedKeyword; }));
        };
        for (auto [index, parameter] : llvm::enumerate(parameters))
        {
            if (parameter->dotDotDotToken || parameter->name != SyntaxKind::Identifier)
            {
                // `(m, ...groups) => ...`: the groups as they are
                takesGroups = parameter->dotDotDotToken && !parameter->type && llvm::is_contained(mayBeMissing, true)
                    && llvm::none_of(parameters, [](auto other) { return !!other->type; }) && isRegExp();
                return replacer;
            }

            takesGroups |= takesUndefined(index, parameter);

            if (index > 0 && ((parameter->type && parameter->type == SyntaxKind::NumberKeyword) || (!parameter->type && (int)index == offsetIndex)))
            {
                takesNumber = true;
            }
        }

        takesGroups = takesGroups && isRegExp();
        if (!takesNumber && !takesGroups)
        {
            return replacer;
        }

        auto placed = [&](auto made) {
            made->pos = replacer->pos;
            made->_end = replacer->_end;
            return made;
        };
        auto textOrUndefined = [&]() {
            NodeArray<TypeNode> members;
            members.push_back(placed(nf.createToken(SyntaxKind::StringKeyword)).template as<TypeNode>());
            members.push_back(placed(nf.createToken(SyntaxKind::UndefinedKeyword)).template as<TypeNode>());
            return placed(nf.createUnionTypeNode(members)).template as<TypeNode>();
        };
        NodeArray<Expression> arguments;
        for (auto [index, parameter] : llvm::enumerate(parameters))
        {
            auto givenUndefined = takesGroups && takesUndefined(index, parameter);
            if (!parameter->type)
            {
                parameter->type = givenUndefined ? textOrUndefined()
                    : placed(nf.createToken((int)index == offsetIndex ? SyntaxKind::NumberKeyword : SyntaxKind::StringKeyword)).template as<TypeNode>();
            }

            if (index == 0)
            {
                arguments.push_back(placed(nf.createIdentifier(S(".matched"))));
                continue;
            }

            Expression text = placed(nf.createElementAccessExpression(placed(nf.createIdentifier(S(".groups"))),
                                                                      placed(nf.createNumericLiteral(stows(std::to_string(index - 1))))));
            if (takesGroups && !givenUndefined)
            {
                text = placed(nf.createParenthesizedExpression(placed(nf.createBinaryExpression(
                    text, nf.createToken(SyntaxKind::QuestionQuestionToken), placed(nf.createStringLiteral(S("")))))));
            }

            if (parameter->type == SyntaxKind::NumberKeyword)
            {
                text = placed(nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::PlusToken), text));
            }

            arguments.push_back(text);
        }

        auto stringType = [&]() { return placed(nf.createToken(SyntaxKind::StringKeyword)).template as<TypeNode>(); };
        NodeArray<ParameterDeclaration> wrapperParameters;
        wrapperParameters.push_back(placed(nf.createParameterDeclaration(undefined, undefined, placed(nf.createIdentifier(S(".matched"))),
                                                                         undefined, stringType())));
        wrapperParameters.push_back(placed(nf.createParameterDeclaration(undefined, nf.createToken(SyntaxKind::DotDotDotToken),
                                                                         placed(nf.createIdentifier(S(".groups"))), undefined,
                                                                         placed(nf.createArrayTypeNode(takesGroups
                                                                             ? placed(nf.createParenthesizedType(textOrUndefined())).template as<TypeNode>()
                                                                             : stringType())))));
        auto call = placed(nf.createCallExpression(placed(nf.createParenthesizedExpression(given)), undefined, arguments));
        return placed(nf.createArrowFunction(undefined, undefined, wrapperParameters, undefined,
                                             nf.createToken(SyntaxKind::EqualsGreaterThanToken), call)).template as<Expression>();
    }

    // `String` as a function: `(v) => String(v)`
    Expression MLIRGenImpl::converterAsArrow(Expression argument, TypeNode parameterType)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto made) {
            made->pos = argument->pos;
            made->_end = argument->_end;
            return made;
        };

        NodeArray<ParameterDeclaration> parameters;
        parameters.push_back(placed(nf.createParameterDeclaration(undefined, undefined, placed(nf.createIdentifier(S(".converted"))),
                                                                       undefined, parameterType)));
        NodeArray<Expression> converted;
        converted.push_back(placed(nf.createIdentifier(S(".converted"))));
        auto call = placed(nf.createCallExpression(argument, undefined, converted));
        return placed(nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                 nf.createToken(SyntaxKind::EqualsGreaterThanToken), call)).template as<Expression>();
    }

    // `const f: (x: number) => string = String`, and `[String, (x: number) => "n" + x]`: a converter beside a function (#2214)
    void MLIRGenImpl::convertersAsFunctions(NodeArray<Expression> &items, mlir::Type functionType, const GenContext &genContext)
    {
        auto typed = functionType && mth.isAnyFunctionType(mth.stripOptionalType(functionType));
        TypeNode parameterType;
        if (!typed)
        {
            for (auto &item : items)
            {
                auto function = stripParentheses(item);
                if (function != SyntaxKind::ArrowFunction && function != SyntaxKind::FunctionExpression)
                {
                    continue;
                }

                auto parameters = function.as<FunctionLikeDeclarationBase>()->parameters;
                parameterType = parameters.size() > 0 ? parameters.front()->type : TypeNode();
                typed = !!parameterType;
                break;
            }
        }

        if (!typed)
        {
            return;
        }

        for (auto &item : items)
        {
            if (isConverterName(item, genContext))
            {
                item = converterAsArrow(item, parameterType);
            }
        }
    }

    // `xs.map(String)`, `xs.map(Number)`, `xs.filter(Boolean)`: the library's class, which a call without `new` converts by,
    // given where a function is taken. It is no function here ("failed to legalize operation 'ts.ClassRef'"), so it is given
    // as `x => String(x)` (#1690). Only to the methods that take a callback of a value, and to a parameter typed as a function
    // (#2017): elsewhere it may be wanted as a class.
    void MLIRGenImpl::convertersAsCallbacks(CallExpression callExpression, const GenContext &genContext)
    {
        auto ofKnownMethod = false;
        if (callExpression->expression == SyntaxKind::PropertyAccessExpression)
        {
            auto method = MLIRHelper::getName(callExpression->expression.as<PropertyAccessExpression>()->name);
            ofKnownMethod = llvm::is_contained({"map", "filter", "flatMap", "some", "every", "find", "findIndex", "findLast",
                                                "findLastIndex", "from", "then"}, method);
        }

        // ...or of any function whose parameter there is a function (`useFmt(String, 4)` of `f: (n: number) => string`, #2017)
        mlir::Type calleeType;
        auto calleeTypeRead = false;
        auto index = -1;
        for (auto &argument : callExpression->arguments)
        {
            index++;
            if (argument != SyntaxKind::Identifier)
            {
                continue;
            }

            auto name = MLIRHelper::getName(argument.as<Identifier>());
            if (!llvm::is_contained({"String", "Number", "Boolean", "BigInt"}, name)
                || !isa_and_nonnull<mlir_ts::ClassType>(evaluate(argument, genContext)))
            {
                continue;
            }

            if (!ofKnownMethod)
            {
                if (!calleeTypeRead)
                {
                    calleeTypeRead = true;
                    calleeType = evaluate(callExpression->expression, genContext);
                }

                // (a method's inputs begin with its `this`)
                auto paramIndex = isa_and_nonnull<mlir_ts::BoundFunctionType>(calleeType) ? index + 1 : index;
                auto paramType = calleeType ? mth.getParamFromFuncRef(calleeType, paramIndex) : mlir::Type();
                // (one of `...fs: ((x: any) => string)[]`, #2257)
                if (calleeType && mth.isAnyFunctionType(calleeType) && mth.getVarArgFromFuncRef(calleeType))
                {
                    auto inputs = mth.getParamsFromFuncRef(calleeType);
                    if (!inputs.empty() && paramIndex >= (int)inputs.size() - 1)
                    {
                        auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(inputs.back());
                        paramType = arrayType ? arrayType.getElementType() : paramType;
                    }
                }

                if (!paramType || !mth.isAnyFunctionType(paramType))
                {
                    continue;
                }
            }

            argument = converterAsArrow(argument, undefined);
        }
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenMethodOfAny(CallExpression callExpression, const GenContext &genContext)
    {
        auto location = loc(callExpression);
        auto callee = callExpression->expression;
        if (callee != SyntaxKind::PropertyAccessExpression || callExpression->questionDotToken
            || (callExpression->internalFlags & InternalFlags::CallOfAnyAsIs) == InternalFlags::CallOfAnyAsIs
            // (which reads no `any` by key)
            || compileOptions.memoryModel == MemoryModelOwn || isInHelperSource(location, genContext))
        {
            return std::nullopt;
        }

        auto access = callee.as<PropertyAccessExpression>();
        auto name = MLIRHelper::getName(access->name);
        auto ofArray = isArrayReadMember(name);
        auto ofString = isStringMember(name);
        auto ofNumber = llvm::is_contained({"toFixed", "toPrecision", "toExponential"}, name);
        // the methods that change an array (#1773, USER RULING 2026-12-18): called on the array the `any` holds, told by
        // its elements' type at run time - a cast to an array of other elements is a copy, which they would change
        auto changesArray = llvm::is_contained({"push", "pop", "shift", "unshift", "splice", "sort", "reverse", "fill",
                                                "copyWithin"}, name);
        // what every value has in JavaScript: the text of one with no such method, and the value itself (#2798)
        auto noArguments = callExpression->arguments.size() == 0;
        auto ofEvery = noArguments && llvm::is_contained({"toString", "toLocaleString", "valueOf"}, name);
        ofNumber = ofNumber || llvm::is_contained({"toString", "toLocaleString"}, name);
        ofString = ofString || name == "normalize";
        ofArray = ofArray || (noArguments && llvm::is_contained({"keys", "values", "entries"}, name));
        if ((!ofArray && !ofString && !ofNumber && !changesArray && !ofEvery) || access->questionDotToken
            || access->expression == SyntaxKind::SuperKeyword)
        {
            return std::nullopt;
        }

        auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
        auto forgetErrors = [&]() {
            if (genContext.postponedMessages)
            {
                rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
            }
        };

        auto objectType = evaluate(access->expression, genContext);
        forgetErrors();
        if (!isa_and_nonnull<mlir_ts::AnyType>(objectType) || isAnyKnownToBeArray(access->expression))
        {
            return std::nullopt;
        }

        auto object = mlirGen(access->expression, genContext);
        if (object.failed_or_no_value())
        {
            return mlir::failure();
        }

        // what the method is called of is made once
        constexpr auto OBJECT_NAME = ".any_object";
        SymbolTableScopeT varScope(symbolTable);
        auto varDecl = std::make_shared<VariableDeclarationDOM>(OBJECT_NAME, V(object).getType(), location);
        if (mlir::failed(declare(location, varDecl, V(object), genContext)))
        {
            return mlir::failure();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto made) {
            made->pos = callExpression->pos;
            made->_end = callExpression->_end;
            return made;
        };
        auto objectName = [&]() { return placed(nf.createIdentifier(S(".any_object"))); };
        auto callOf = [&](Expression of) {
            return placed(nf.createCallExpression(placed(nf.createPropertyAccessExpression(of, access->name)), callExpression->typeArguments,
                                                  callExpression->arguments));
        };

        auto asIs = callOf(objectName());
        asIs->internalFlags |= InternalFlags::CallOfAnyAsIs;
        Expression result = asIs;

        auto asAny = [&](Expression value) {
            return placed(nf.createAsExpression(value, nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>()));
        };
        auto isOfKind = [&](Expression value, string kind) {
            return placed(nf.createBinaryExpression(placed(nf.createTypeOfExpression(value)),
                                                    nf.createToken(SyntaxKind::EqualsEqualsEqualsToken),
                                                    placed(nf.createStringLiteral(kind))));
        };
        if (ofEvery)
        {
            auto givenBack = [&]() -> Expression {
                if (name == "valueOf")
                {
                    return objectName();
                }

                return asAny(placed(nf.createBinaryExpression(placed(nf.createStringLiteral(S(""))), nf.createToken(SyntaxKind::PlusToken),
                                                              objectName())));
            };
            result = placed(nf.createConditionalExpression(
                isOfKind(placed(nf.createPropertyAccessExpression(objectName(), access->name)), S("function")),
                nf.createToken(SyntaxKind::QuestionToken), result, nf.createToken(SyntaxKind::ColonToken), givenBack()));
            for (auto kind : {S("array"), S("boolean"), S("string"), S("number")})
            {
                result = placed(nf.createConditionalExpression(isOfKind(objectName(), kind), nf.createToken(SyntaxKind::QuestionToken),
                                                               givenBack(), nf.createToken(SyntaxKind::ColonToken), result));
            }
        }

        // not where the method takes other arguments: `o.find("x")` of a class of the program
        mlir::Type firstType;
        if (callExpression->arguments.size() > 0 && callExpression->arguments.front() != SyntaxKind::SpreadElement)
        {
            firstType = evaluate(callExpression->arguments.front(), genContext);
            forgetErrors();
        }

        auto isOfAny = isa_and_nonnull<mlir_ts::AnyType, mlir_ts::UnknownType>(firstType);
        auto takesFunction = llvm::is_contained({"map", "filter", "forEach", "every", "some", "reduce", "reduceRight", "find", "findIndex",
                                                 "findLast", "findLastIndex", "flatMap"}, name);
        auto takesText = llvm::is_contained({"indexOf", "lastIndexOf", "includes", "concat", "split", "startsWith", "endsWith",
                                             "localeCompare"}, name);
        ofArray = ofArray && (!takesFunction || isOfAny || (firstType && mth.isAnyFunctionType(firstType))
                              || callExpression->arguments.front() == SyntaxKind::ArrowFunction
                              || callExpression->arguments.front() == SyntaxKind::FunctionExpression);
        // `m.forEach((v: number, k: string) => ...)`: a Map's, or a Set's; an array gives the index there (#2797)
        if (name == "forEach" && firstType && mth.isAnyFunctionType(firstType))
        {
            auto inputs = mth.getParamsFromFuncRef(firstType);
            ofArray = ofArray && (inputs.size() < 2 || !inputs[1] || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(inputs[1])
                                  || mth.isGenericType(inputs[1]) || mth.isNumericType(mth.stripOptionalType(inputs[1])));
        }

        ofString = ofString && (!takesText || !firstType || isOfAny || !mth.isNumericType(mth.stripLiteralType(firstType)));

        SmallVector<const void *> copies;
        auto forgetCopies = llvm::make_scope_exit([&]() {
            for (auto copy : copies)
            {
                callCopyNames.erase(copy);
            }
        });

        // an array whose elements are of no kind told apart below (objects), or whose method takes a function of `any`s: the
        // array is changed through its keys (mlirGenAnyArrayChange), as one tested by Array.isArray is (#2798)
        if (changesArray)
        {
            NodeArray<Expression> isArrayArguments;
            isArrayArguments.push_back(objectName());
            auto isArray = placed(nf.createCallExpression(
                placed(nf.createPropertyAccessExpression(placed(nf.createIdentifier(S("Array"))), placed(nf.createIdentifier(S("isArray"))))),
                undefined, isArrayArguments));
            auto call = callOf(objectName());
            copies.push_back(static_cast<const void *>(call.operator->()));
            callCopyNames[copies.back()] = ".array";
            result = placed(nf.createConditionalExpression(isArray, nf.createToken(SyntaxKind::QuestionToken), asAny(call),
                                                           nf.createToken(SyntaxKind::ColonToken), result));
        }

        // (an error in the function given is not the call's failure: it is said while the function's result is found)
        auto isMadeWithoutErrors = [&](Expression call, mlir::Type &valueType) {
            SmallVector<std::unique_ptr<mlir::Diagnostic>> messages;
            GenContext callGenContext(genContext);
            callGenContext.postponedMessages = &messages;
            auto hasErrors = false;
            // (that the type of an untyped parameter of an arrow is not known yet is said on the way, and is none)
            auto isError = [](mlir::Diagnostic &diag) {
                return diag.getSeverity() == mlir::DiagnosticSeverity::Error && diag.str().find("TGenParam_") == std::string::npos;
            };
            mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &diag) { hasErrors |= isError(diag); });
            auto isMade = evaluate(call, [&](mlir::Value value) { valueType = value.getType(); }, callGenContext);
            return isMade && !hasErrors && llvm::none_of(messages, [&](auto &message) { return isError(*message); });
        };

        auto addKind = [&](string kind, TypeNode type) {
            auto call = callOf(placed(nf.createParenthesizedExpression(placed(nf.createAsExpression(objectName(), type)))));
            copies.push_back(static_cast<const void *>(call.operator->()));
            callCopyNames[copies.back()] = "." + wstos(kind);
            // (a function that takes a Map's keys, `m.forEach((v, k) => k.length)`, can't be given an array's: no array's then)
            mlir::Type valueType;
            auto isMade = isMadeWithoutErrors(call, valueType);
            if (!valueType && (name != "forEach" || !isMade))
            {
                return;
            }

            auto isNothing = !valueType || isa<mlir_ts::VoidType, mlir::NoneType>(valueType);
            Expression value = isNothing ? Expression(call)
                                         : Expression(placed(nf.createAsExpression(call, nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>())));
            auto test = placed(nf.createBinaryExpression(placed(nf.createTypeOfExpression(objectName())),
                                                         nf.createToken(SyntaxKind::EqualsEqualsEqualsToken),
                                                         placed(nf.createStringLiteral(kind))));
            result = placed(nf.createConditionalExpression(test, nf.createToken(SyntaxKind::QuestionToken), value,
                                                           nf.createToken(SyntaxKind::ColonToken), result));
        };

        if (ofNumber)
        {
            addKind(S("number"), nf.createToken(SyntaxKind::NumberKeyword).as<TypeNode>());
        }

        if (ofString)
        {
            addKind(S("string"), nf.createToken(SyntaxKind::StringKeyword).as<TypeNode>());
        }

        if (ofArray)
        {
            addKind(S("array"), nf.createArrayTypeNode(nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>()).as<TypeNode>());
        }

        if (changesArray)
        {
            // an array of each kind of element an `any` most often holds, the one it holds told by its layout
            // (`.holds_layout<T[]>(o)`, an IsTupleOfLayoutOp); any other is the call as it is, which throws
            auto addLayout = [&](string kind, TypeNode elementType) {
                auto arrayTypeNode = nf.createArrayTypeNode(elementType).as<TypeNode>();
                auto call = callOf(placed(nf.createParenthesizedExpression(placed(nf.createAsExpression(objectName(), arrayTypeNode)))));
                copies.push_back(static_cast<const void *>(call.operator->()));
                callCopyNames[copies.back()] = "." + wstos(kind);
                mlir::Type valueType;
                auto isMade = isMadeWithoutErrors(call, valueType);
                if (!valueType && (!llvm::is_contained({"push", "unshift"}, name) || !isMade))
                {
                    return;
                }

                auto isNothing = !valueType || isa<mlir_ts::VoidType, mlir::NoneType>(valueType);
                Expression value = isNothing ? Expression(call)
                                             : Expression(placed(nf.createAsExpression(call, nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>())));
                NodeArray<TypeNode> layoutArguments;
                layoutArguments.push_back(arrayTypeNode);
                NodeArray<Expression> holdsArguments;
                holdsArguments.push_back(objectName());
                auto test = placed(nf.createCallExpression(placed(nf.createIdentifier(S(".holds_layout"))), layoutArguments, holdsArguments));
                result = placed(nf.createConditionalExpression(test, nf.createToken(SyntaxKind::QuestionToken), value,
                                                               nf.createToken(SyntaxKind::ColonToken), result));
            };

            addLayout(S("booleans"), nf.createToken(SyntaxKind::BooleanKeyword).as<TypeNode>());
            addLayout(S("strings"), nf.createToken(SyntaxKind::StringKeyword).as<TypeNode>());
            addLayout(S("numbers"), nf.createToken(SyntaxKind::NumberKeyword).as<TypeNode>());
            addLayout(S("ints"), nf.createTypeReferenceNode(nf.createIdentifier(S("int")).as<Node>()).as<TypeNode>());
            addLayout(S("anys"), nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>());
        }

        return mlirGen(result, genContext);
    }

    // The return type of the overload signature that a call of a top-level overloaded function matches: the first,
    // in the order written, whose parameters take the arguments' types (TypeScript's choice). None where the callee
    // is not such a function, a signature is generic, or none matches.
    mlir::Type MLIRGenImpl::overloadReturnTypeOfCall(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = stripParentheses(callExpression->expression);
        if (callee != SyntaxKind::Identifier || !sourceFile || callExpression->typeArguments.size() > 0)
        {
            return mlir::Type();
        }

        auto &byName = overloadSignatures[static_cast<const void *>(sourceFile.operator->())];
        if (byName.empty())
        {
            // (a name no function has, so that the file is not scanned again)
            byName[""];
            SmallVector<FunctionDeclaration, 2> pending;
            std::string pendingName;
            for (auto statement : sourceFile->statements)
            {
                if (statement != SyntaxKind::FunctionDeclaration)
                {
                    pending.clear();
                    continue;
                }

                auto function = statement.as<FunctionDeclaration>();
                auto name = function->name ? MLIRHelper::getName(function->name) : std::string();
                if (name != pendingName)
                {
                    pending.clear();
                    pendingName = name;
                }

                if (!function->body)
                {
                    pending.push_back(function);
                }
                else
                {
                    if (!pending.empty() && !name.empty())
                    {
                        byName[name] = pending;
                    }

                    pending.clear();
                }
            }
        }

        auto name = MLIRHelper::getName(callee.as<Identifier>());
        auto found = byName.find(name);
        if (name.empty() || found == byName.end() || found->second.empty() || symbolTable.lookup(name).first)
        {
            return mlir::Type();
        }

        auto location = loc(callExpression);
        SmallVector<mlir::Type> argumentTypes;
        // (as they are written: `mk("a")` of a `mk(tag: "a")`, #3039)
        SmallVector<mlir::Type> writtenTypes;
        for (auto argument : callExpression->arguments)
        {
            if (argument == SyntaxKind::SpreadElement)
            {
                return mlir::Type();
            }

            // (a function whose parameters the signature types has no type of its own yet)
            auto function = stripParentheses(argument);
            if ((function == SyntaxKind::ArrowFunction || function == SyntaxKind::FunctionExpression)
                && llvm::any_of(function.as<FunctionLikeDeclarationBase>()->parameters, [](auto parameter) { return !parameter->type; }))
            {
                argumentTypes.push_back(mlir::Type());
                writtenTypes.push_back(mlir::Type());
                continue;
            }

            auto argumentType = evaluate(argument, genContext);
            if (!argumentType)
            {
                return mlir::Type();
            }

            argumentTypes.push_back(mth.wideStorageType(mth.stripLiteralType(argumentType)));
            writtenTypes.push_back(argumentType);
        }

        // (a callback whose parameters are not typed keeps the types the call gave it, the implementation's: asked again, as
        // `pipe(5, String).padStart(4, "0")` asks, the call gave an `unknown`. What was said first is said again, #3052)
        // (types by their addresses: they are unique)
        std::string answerKey;
        if (llvm::is_contained(argumentTypes, mlir::Type()))
        {
            llvm::raw_string_ostream keyStream(answerKey);
            keyStream << static_cast<const void *>(callExpression.operator->()) << ":" << callExpression->pos.pos << ":" << name;
            for (auto argumentType : argumentTypes)
            {
                keyStream << "|" << argumentType.getAsOpaquePointer();
            }

            SmallVector<StringRef> typeParamNames(genContext.typeParamsWithArgs.keys());
            llvm::sort(typeParamNames);
            for (auto typeParamName : typeParamNames)
            {
                keyStream << "|" << typeParamName << "=" << genContext.typeParamsWithArgs.lookup(typeParamName).second.getAsOpaquePointer();
            }

            if (auto answered = overloadAnswers.find(answerKey); answered != overloadAnswers.end())
            {
                return answered->second;
            }
        }

        // (a literal parameter takes that literal first: `mk("b")` was one of `mk(tag: "a")`, a text like any other. A text not
        // known to be one of them is asked about again, loosely)
        auto takesLiterals = [&](mlir::Type type) {
            auto unionType = dyn_cast<mlir_ts::UnionType>(mth.stripOptionalType(type));
            return isa<mlir_ts::LiteralType>(mth.stripOptionalType(type))
                   || (unionType && llvm::any_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::LiteralType>));
        };
        auto count = found->second.size();
        for (size_t attempt = 0; attempt < count * 2; attempt++)
        {
            auto signatureIndex = attempt % count;
            auto isStrict = attempt < count;
            auto signature = found->second[signatureIndex];
            if (!signature->type)
            {
                return mlir::Type();
            }

            auto &parameters = signature->parameters;
            auto rest = parameters.size() > 0 && !!parameters.back()->dotDotDotToken;
            auto required = 0u;
            for (auto parameter : parameters)
            {
                if (!parameter->questionToken && !parameter->initializer && !parameter->dotDotDotToken)
                {
                    required++;
                }
            }

            if (argumentTypes.size() < required || (!rest && argumentTypes.size() > parameters.size()))
            {
                continue;
            }

            if (signature->typeParameters.size() > 0)
            {
                if (!isStrict)
                {
                    continue;
                }

                // what a call of it gives, the type parameters inferred as any generic's are. An error says it is another
                // signature's call
                mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
                NodeFactory nf(NodeFactoryFlags::None);
                auto asked = nf.createIdentifier(stows(genericOverloadName(name, signatureIndex)));
                asked->pos = callExpression->pos;
                asked->_end = callExpression->_end;
                auto call = nf.createCallExpression(asked, undefined, callExpression->arguments);
                call->pos = callExpression->pos;
                call->_end = callExpression->_end;
                call->parent = callExpression->parent;
                // (an arrow's types here are not those the call gives it: kept, the arrow made for an `any` was called as one of
                // an integer)
                GenContext askedGenContext(genContext);
                askedGenContext.evaluatingParameterDefault = true;
                auto type = evaluate(call, askedGenContext);
                if (!type)
                {
                    continue;
                }

                if (isa<mlir_ts::VoidType>(type) || mth.isGenericType(type))
                {
                    return mlir::Type();
                }

                type = mth.wideStorageType(mth.stripLiteralType(type));
                if (!answerKey.empty())
                {
                    overloadAnswers[answerKey] = type;
                }

                return type;
            }

            auto matches = true;
            for (auto index = 0u; matches && index < argumentTypes.size(); index++)
            {
                auto parameter = parameters[std::min<size_t>(index, parameters.size() - 1)];
                if (!parameter->type)
                {
                    continue;
                }

                auto parameterType = getType(parameter->type, genContext);
                if (parameter->dotDotDotToken)
                {
                    if (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(parameterType))
                    {
                        parameterType = arrayType.getElementType();
                    }
                }

                llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
                // (an integer literal, s32, is taken by a number)
                if (!argumentTypes[index])
                {
                    matches = parameterType && (mth.isAnyFunctionType(mth.stripOptionalType(parameterType))
                                                || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(parameterType));
                    continue;
                }

                if (isStrict && parameterType && takesLiterals(parameterType))
                {
                    matches = writtenTypes[index] == parameterType
                              || isTrue(mth.extendsType(location, writtenTypes[index], parameterType, typeParamsWithArgs));
                    continue;
                }

                matches = parameterType && (argumentTypes[index] == parameterType || writtenTypes[index] == parameterType ||
                                            isTrue(mth.extendsType(location, writtenTypes[index], parameterType, typeParamsWithArgs)) ||
                                            isa<mlir_ts::AnyType, mlir_ts::UnknownType>(parameterType) ||
                                            (mth.isNumericType(argumentTypes[index]) && mth.isNumericType(parameterType)) ||
                                            isTrue(mth.extendsType(location, argumentTypes[index], parameterType,
                                                                   typeParamsWithArgs)));
            }

            if (matches)
            {
                return getType(signature->type, genContext);
            }
        }

        return mlir::Type();
    }

    // Does `name`, as `callee` reads it, name a function that declares `this` (`function g(this: T, a)`)? A function
    // expression written there, or a function declaration of the name in a scope around it (#1970)
    bool MLIRGenImpl::declaresThisParameter(Expression callee, Node from)
    {
        auto hasThisFirst = [](NodeArray<ParameterDeclaration> parameters) {
            return !parameters.empty() && parameters[0]->name == SyntaxKind::Identifier
                   && MLIRHelper::getName(parameters[0]->name.as<Identifier>()) == "this";
        };

        auto expression = stripParentheses(callee);
        if (expression == SyntaxKind::FunctionExpression)
        {
            return hasThisFirst(expression.as<FunctionExpression>()->parameters);
        }

        if (expression != SyntaxKind::Identifier)
        {
            return false;
        }

        std::string calleeName = MLIRHelper::getName(expression.as<Identifier>());
        for (auto node = from; node; node = node->parent)
        {
            NodeArray<Statement> statements;
            if (node == SyntaxKind::Block)
            {
                statements = node.as<ts::Block>()->statements;
            }
            else if (node == SyntaxKind::SourceFile)
            {
                statements = node.as<SourceFile>()->statements;
            }
            else
            {
                continue;
            }

            for (auto statement : statements)
            {
                if (statement == SyntaxKind::FunctionDeclaration)
                {
                    auto declaration = statement.as<FunctionDeclaration>();
                    if (declaration->name && MLIRHelper::getName(declaration->name) == calleeName)
                    {
                        return hasThisFirst(declaration->parameters);
                    }
                }
            }
        }

        return false;
    }

    // `(this, C.prototype)` in a member of class C, or `(this, new.target.prototype)`
    bool MLIRGenImpl::isOwnPrototype(NodeArray<Expression> arguments, const GenContext &genContext)
    {
        if (arguments.size() != 2 || stripParentheses(arguments[0]) != SyntaxKind::ThisKeyword
            || stripParentheses(arguments[1]) != SyntaxKind::PropertyAccessExpression)
        {
            return false;
        }

        auto access = stripParentheses(arguments[1]).as<PropertyAccessExpression>();
        if (MLIRHelper::getName(access->name) != "prototype")
        {
            return false;
        }

        if (access->expression == SyntaxKind::MetaProperty)
        {
            return true;
        }

        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(genContext.thisType);
        auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        return classInfo && access->expression == SyntaxKind::Identifier
            && StringRef(MLIRHelper::getName(access->expression.as<Identifier>())) == classInfo->name;
    }

    // `f.bind(obj)` of a function value (#1970): a function that declares `this` is bound to `obj`, as a method value is
    // to its object - a call of it gives `obj` as its `this`; any other function ignores it, as JavaScript's does that
    // reads no `this`, and is the function itself. `bind` with arguments to give as well is refused: an arrow says it.
    // Not a `bind` of the value's own (an object or a class with one).
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenFunctionBind(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = stripParentheses(callExpression->expression);
        if (callee != SyntaxKind::PropertyAccessExpression || callExpression->questionDotToken)
        {
            return std::nullopt;
        }

        auto access = callee.as<PropertyAccessExpression>();
        if (MLIRHelper::getName(access->name) != "bind" || access->questionDotToken)
        {
            return std::nullopt;
        }

        auto calleeType = evaluate(access->expression, genContext);
        // `"abc".includes.bind("abc")`: a library's method of a text, given its text (#2263): `(p1, ...) => ("abc").includes(p1, ...)`
        if (auto methodType = dyn_cast_or_null<mlir_ts::ExtensionFunctionType>(calleeType);
            methodType && methodType.getNumInputs() > 0 && !methodType.isVarArg() && callExpression->arguments.size() == 1
            && callExpression->arguments[0] != SyntaxKind::SpreadElement
            && stripParentheses(access->expression) == SyntaxKind::PropertyAccessExpression
            && isa<mlir_ts::StringType>(mth.stripLiteralType(methodType.getInput(0))))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto made) {
                made->pos = callExpression->pos;
                made->_end = callExpression->_end;
                return made;
            };
            GenContext arrowGenContext(genContext);
            NodeArray<ParameterDeclaration> parameters;
            NodeArray<Expression> given;
            for (unsigned index = 1; index < methodType.getNumInputs(); index++)
            {
                auto type = methodType.getInput(index);
                auto optionalType = dyn_cast<mlir_ts::OptionalType>(type);
                auto name = stows(".p" + std::to_string(index));
                auto typeName = stows(".bound_p" + std::to_string(index) + "_" + std::to_string((int)callExpression->pos));
                arrowGenContext.typeAliasMap.insert({convertWideToUTF8(typeName), optionalType ? optionalType.getElementType() : type});
                parameters.push_back(placed(nf.createParameterDeclaration(
                    undefined, undefined, placed(nf.createIdentifier(name)),
                    optionalType ? nf.createToken(SyntaxKind::QuestionToken) : undefined,
                    placed(nf.createTypeReferenceNode(placed(nf.createIdentifier(typeName)))))));
                given.push_back(placed(nf.createIdentifier(name)));
            }

            auto method = stripParentheses(access->expression).as<PropertyAccessExpression>();
            auto call = placed(nf.createCallExpression(
                placed(nf.createPropertyAccessExpression(placed(nf.createParenthesizedExpression(callExpression->arguments[0])), method->name)),
                undefined, given));
            auto arrow = placed(nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                       nf.createToken(SyntaxKind::EqualsGreaterThanToken), call));
            return mlirGen(arrow.as<Expression>(), arrowGenContext);
        }

        auto functionType = dyn_cast_or_null<mlir_ts::FunctionType>(calleeType);
        auto boundType = dyn_cast_or_null<mlir_ts::BoundFunctionType>(calleeType);
        auto location = loc(callExpression);
        // a function a field or an element holds (`c.inc.bind(c)` of `inc = () => ++this.n`): an arrow has the `this` it was
        // written with and a method value its object's, so it is the function itself (#2366)
        if (isa_and_nonnull<mlir_ts::HybridFunctionType>(calleeType) && callExpression->arguments.size() <= 1)
        {
            auto function = mlirGen(access->expression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(function)
            if (!callExpression->arguments.empty())
            {
                auto ignored = mlirGen(callExpression->arguments[0], genContext);
                EXIT_IF_FAILED(ignored)
            }

            return ValueOrLogicalResult(V(function));
        }

        if (!functionType && !boundType)
        {
            return std::nullopt;
        }

        // `m.times.bind(o)` of a method (#2019): its function bound to `o` in place of `m` (`m.times.bind(m)`, the common
        // one, is the method value itself)
        if (boundType)
        {
            if (callExpression->arguments.size() > 1)
            {
                emitError(location) << TSLANG_CODE(20879) << "bind with arguments to give the function is not supported: write an arrow "
                                    << "that calls it with them";
                return ValueOrLogicalResult(mlir::failure());
            }

            auto method = mlirGen(access->expression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(method)
            auto methodValue = V(method);
            if (callExpression->arguments.empty())
            {
                return ValueOrLogicalResult(methodValue);
            }

            auto object = mlirGen(callExpression->arguments[0], genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(object)
            auto objectValue = V(object);
            // (the method's function, as a bound accessor's is read: LowerToAffineLoops)
            auto function = builder.create<mlir_ts::GetMethodOp>(
                location, mlir_ts::FunctionType::get(builder.getContext(), boundType.getInputs(), boundType.getResults()),
                methodValue);
            CAST_A(opaqueThisValue, location, getOpaqueType(), objectValue, genContext);
            auto rebound = builder.create<mlir_ts::CreateBoundFunctionOp>(location, boundType, opaqueThisValue, function);
            rebound->setAttr(BOUND_OBJECT_TYPE_ATTR_NAME, mlir::TypeAttr::get(objectValue.getType()));
            return ValueOrLogicalResult(V(rebound));
        }
        if (callExpression->arguments.size() > 1)
        {
            emitError(location) << TSLANG_CODE(20879) << "bind with arguments to give the function is not supported: write an arrow "
                                << "that calls it with them";
            return ValueOrLogicalResult(mlir::failure());
        }

        auto function = mlirGen(access->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(function)
        auto functionValue = V(function);

        auto symbolRefOp = functionValue.getDefiningOp<mlir_ts::SymbolRefOp>();
        auto bindsThis = (declaresThisParameter(access->expression, callExpression)
                          || (symbolRefOp && declaresThisFuncNames.contains(symbolRefOp.getIdentifier())))
                         && functionType.getNumInputs() > 0;
        if (!bindsThis || callExpression->arguments.empty())
        {
            // (the object is still evaluated, as JavaScript evaluates it)
            if (!callExpression->arguments.empty())
            {
                auto ignored = mlirGen(callExpression->arguments[0], genContext);
                EXIT_IF_FAILED(ignored)
            }

            return ValueOrLogicalResult(functionValue);
        }

        auto object = mlirGen(callExpression->arguments[0], genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(object)
        auto objectValue = V(object);
        // (of the type the function's `this` says, as a call of it would give it)
        CAST(objectValue, location, functionType.getInput(0), objectValue, genContext);
        CAST_A(opaqueThisValue, location, getOpaqueType(), objectValue, genContext);
        auto boundValue = builder.create<mlir_ts::CreateBoundFunctionOp>(location, getBoundFunctionType(functionType),
                                                                          opaqueThisValue, functionValue);
        // (under rc it counts the object, as a method bound to it does: the type to count it by)
        boundValue->setAttr(BOUND_OBJECT_TYPE_ATTR_NAME, mlir::TypeAttr::get(objectValue.getType()));
        return ValueOrLogicalResult(V(boundValue));
    }

    // `f.call(obj, a, b)` and `f.apply(obj, [a, b])` of a function value (#2047): the call `f(obj, a, b)` of a function that
    // declares `this` (its first parameter, as `bind` gives it), `f(a, b)` of any other - `obj` still evaluated, as
    // JavaScript evaluates it - and `f(obj, ...xs)` / `f(...xs)` for `apply`. Not a `call` or `apply` of the value's own (an
    // object or a class with one), nor of a method value (`o.m.call(p)`, whose `this` is its object).
    // `Array.prototype.slice.call(a, 1)`: `a.slice(1)`, and `Object.prototype.toString.call(x)`: "[object Array]" (#2191)
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenPrototypeCall(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = stripParentheses(callExpression->expression);
        if (callee != SyntaxKind::PropertyAccessExpression || callExpression->questionDotToken || callExpression->arguments.size() == 0
            || MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name) != "call"
            || llvm::any_of(callExpression->arguments, [](Expression argument) { return argument == SyntaxKind::SpreadElement; }))
        {
            return std::nullopt;
        }

        auto method = stripParentheses(callee.as<PropertyAccessExpression>()->expression);
        auto prototype = method == SyntaxKind::PropertyAccessExpression ? method.as<PropertyAccessExpression>()->expression.as<Expression>() : Expression();
        if (!prototype || prototype != SyntaxKind::PropertyAccessExpression
            || MLIRHelper::getName(prototype.as<PropertyAccessExpression>()->name) != "prototype"
            || prototype.as<PropertyAccessExpression>()->expression != SyntaxKind::Identifier)
        {
            return std::nullopt;
        }

        auto owner = MLIRHelper::getName(prototype.as<PropertyAccessExpression>()->expression.as<Identifier>());
        auto name = MLIRHelper::getName(method.as<PropertyAccessExpression>()->name);
        auto location = loc(callExpression);
        if (owner == "Array" || owner == "String" || owner == "Number")
        {
            NodeFactory nf(NodeFactoryFlags::None);
            NodeArray<Expression> arguments;
            for (size_t index = 1; index < callExpression->arguments.size(); index++)
            {
                arguments.push_back(callExpression->arguments[index]);
            }

            auto access = nf.createPropertyAccessExpression(callExpression->arguments[0], method.as<PropertyAccessExpression>()->name);
            access->pos = callee->pos;
            access->_end = callee->_end;
            auto call = nf.createCallExpression(access, undefined, arguments);
            call->pos = callExpression->pos;
            call->_end = callExpression->_end;
            call->parent = callExpression->parent;
            return mlirGen(call.as<CallExpression>(), genContext);
        }

        if (owner != "Object" || name != "toString" || callExpression->arguments.size() != 1)
        {
            return std::nullopt;
        }

        auto given = mlirGen(callExpression->arguments[0], genContext);
        if (given.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        auto value = V(given);
        if (auto classType = dyn_cast<mlir_ts::ClassType>(value.getType()))
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            mlir::Value tag;
            if (classInfo && classInfo->findMethod("get_" SYMBOL_TO_STRING_TAG))
            {
                auto tagText = mlirGenCallThisMethod(location, value, "get_" SYMBOL_TO_STRING_TAG, undefined, undefined, genContext);
                if (tagText.failed_or_no_value())
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                tag = V(tagText);
            }
            else
            {
                // (the library's classes JavaScript has a tag for: an error of any class is "Error")
                auto className = classType.getName().getValue().take_until([](char c) { return c == '<'; });
                std::function<bool(ClassInfo::TypePtr)> isError = [&](ClassInfo::TypePtr info) {
                    return info && (info->fullName == "Error" || llvm::any_of(info->baseClasses, isError));
                };
                auto known = isError(classInfo) ? StringRef("Error")
                    : className == "Date" || className == "RegExp" || className == "Map" || className == "Set" || className == "WeakMap"
                          || className == "WeakSet" || className == "WeakRef" || className == "ArrayBuffer" || className == "DataView"
                    ? className : StringRef("Object");
                tag = mlirGenStringValue(location, known.str(), true);
            }

            return concatStrings(location, {mlirGenStringValue(location, "[object ", true), tag, mlirGenStringValue(location, "]", true)});
        }

        auto anyValue = cast(location, getAnyType(), value, genContext);
        if (anyValue.failed_or_no_value())
        {
            return ValueOrLogicalResult(mlir::failure());
        }

        return callInspectHelper(location, "object_tag",
            "function __object_tag<TObjectTag>(__v: TObjectTag): string {\n"
            "    const __t = typeof __v;\n"
            "    if (__t == 'undefined') return \"[object Undefined]\";\n"
            "    if (__t == 'null') return \"[object Null]\";\n"
            "    if (__t == 'string' || __t == 'char') return \"[object String]\";\n"
            "    if (__t == 'boolean') return \"[object Boolean]\";\n"
            "    if (__t == 'array') return \"[object Array]\";\n"
            "    if (__t == 'function') return \"[object Function]\";\n"
            "    if (__t == 'bigint') return \"[object BigInt]\";\n"
            "    if (__t == 'symbol') return \"[object Symbol]\";\n"
            "    if (__t == 'object' || __t == 'tuple' || __t == 'class' || __t == 'interface') return \"[object Object]\";\n"
            "    return \"[object Number]\";\n"
            "}\n", V(anyValue), genContext);
    }

    // `setTimeout(f, 5, a, b)`: `setTimeout(() => f(a, b), 5)`, f, a and b read now (#2183). A program's own function of
    // the name is called as it is
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenTimerWithArguments(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = callExpression->expression.as<Expression>();
        if (callee != SyntaxKind::Identifier || callExpression->arguments.size() < 3)
        {
            return std::nullopt;
        }

        auto name = MLIRHelper::getName(callee.as<Identifier>());
        if ((name != "setTimeout" && name != "setInterval") || symbolTable.lookup(name).first
            || llvm::any_of(callExpression->arguments, [](Expression argument) { return argument == SyntaxKind::SpreadElement; }))
        {
            return std::nullopt;
        }

        auto calleeType = evaluate(callee, genContext);
        auto functionType = calleeType ? dyn_cast<mlir_ts::FunctionType>(calleeType) : mlir_ts::FunctionType();
        if (!functionType || functionType.getNumInputs() != 2)
        {
            return std::nullopt;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = callExpression->pos;
            node->_end = callExpression->_end;
            return node;
        };

        SymbolTableScopeT varScope(symbolTable);
        NodeArray<Expression> given;
        auto callback = stripParentheses(callExpression->arguments[0]);
        for (auto [index, argument] : enumerate(callExpression->arguments))
        {
            auto isWritten = stripParentheses(argument) == SyntaxKind::StringLiteral || stripParentheses(argument) == SyntaxKind::NumericLiteral;
            if (index == 1 || isWritten
                || (index == 0 && (callback == SyntaxKind::ArrowFunction || callback == SyntaxKind::FunctionExpression
                                   || callback == SyntaxKind::PropertyAccessExpression)))
            {
                if (index > 1)
                {
                    given.push_back(argument);
                }

                continue;
            }

            auto value = mlirGen(argument, genContext);
            if (value.failed_or_no_value())
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            auto variableName = StringRef(".timer_argument" + std::to_string(index)).copy(stringAllocator);
            auto variable = std::make_shared<VariableDeclarationDOM>(variableName, V(value).getType(), loc(argument));
            if (mlir::failed(declare(loc(argument), variable, V(value), genContext)))
            {
                return ValueOrLogicalResult(mlir::failure());
            }

            auto read = placed(nf.createIdentifier(stows(variableName.str()))).as<Expression>();
            if (index == 0)
            {
                callback = read;
            }
            else
            {
                given.push_back(read);
            }
        }

        auto call = placed(nf.createCallExpression(callback, undefined, given));
        NodeArray<Statement> statements;
        statements.push_back(placed(nf.createExpressionStatement(call)));
        auto arrow = placed(nf.createArrowFunction(undefined, undefined, NodeArray<ParameterDeclaration>(), undefined,
                                                   nf.createToken(SyntaxKind::EqualsGreaterThanToken),
                                                   placed(nf.createBlock(statements, false))));
        NodeArray<Expression> arguments;
        arguments.push_back(arrow);
        arguments.push_back(callExpression->arguments[1]);
        auto timer = placed(nf.createCallExpression(callee, undefined, arguments));
        timer->parent = callExpression->parent;
        return mlirGen(timer.as<CallExpression>(), genContext);
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenFunctionCallApply(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = stripParentheses(callExpression->expression);
        if (callee != SyntaxKind::PropertyAccessExpression || callExpression->questionDotToken)
        {
            return std::nullopt;
        }

        auto access = callee.as<PropertyAccessExpression>();
        auto name = MLIRHelper::getName(access->name);
        if ((name != "call" && name != "apply") || access->questionDotToken)
        {
            return std::nullopt;
        }

        auto isApply = name == "apply";
        auto &arguments = callExpression->arguments;
        if (llvm::any_of(arguments, [](Expression argument) { return argument == SyntaxKind::SpreadElement; })
            || (isApply && arguments.size() > 2))
        {
            return std::nullopt;
        }

        // (a closure's is a hybrid function: its captures go with it)
        auto calleeType = evaluate(access->expression, genContext);
        auto hybridType = dyn_cast_or_null<mlir_ts::HybridFunctionType>(calleeType);
        auto functionType = hybridType ? mlir_ts::FunctionType::get(builder.getContext(), hybridType.getInputs(), hybridType.getResults(),
                                                                    hybridType.isVarArg())
                                       : dyn_cast_or_null<mlir_ts::FunctionType>(calleeType);
        // ...and a closure that captures is a function bound to its captures, which takes the arguments it is given (not
        // a method value: its `this` is its object, which `call` would change)
        auto boundType = dyn_cast_or_null<mlir_ts::BoundFunctionType>(calleeType);
        if (boundType && stripParentheses(access->expression) != SyntaxKind::PropertyAccessExpression)
        {
            functionType = mlir_ts::FunctionType::get(builder.getContext(), boundType.getInputs(), boundType.getResults(),
                                                      boundType.isVarArg());
        }

        if (!functionType)
        {
            return std::nullopt;
        }

        auto bindsThis = !boundType && declaresThisParameter(access->expression, callExpression);
        // (a function declared where the walk up from the call does not reach - `print(greet.call(o))` - is known by its
        // name: its reference, which the call makes again, is a pure op left unused)
        if (!bindsThis && !boundType && stripParentheses(access->expression) == SyntaxKind::Identifier)
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            auto reference = mlirGen(access->expression, genContext);
            if (!reference.failed_or_no_value())
            {
                if (auto symbolRefOp = V(reference).getDefiningOp<mlir_ts::SymbolRefOp>())
                {
                    bindsThis = declaresThisFuncNames.contains(symbolRefOp.getIdentifier());
                }
            }
        }

        bindsThis = bindsThis && functionType.getNumInputs() > 0;
        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> callArguments;
        Expression thisArgument = arguments.empty() ? Expression() : arguments[0];
        if (bindsThis)
        {
            callArguments.push_back(thisArgument ? thisArgument : nf.createIdentifier(S(UNDEFINED_NAME)).as<Expression>());
        }

        if (isApply)
        {
            // (the elements of an array literal given as they are: a spread of it is not counted as the parameters it fills)
            auto list = arguments.size() == 2 ? stripParentheses(arguments[1]) : Expression();
            if (list == SyntaxKind::ArrayLiteralExpression)
            {
                for (auto element : list.as<ArrayLiteralExpression>()->elements)
                {
                    callArguments.push_back(element);
                }
            }
            else if (list)
            {
                callArguments.push_back(nf.createSpreadElement(arguments[1]));
            }
        }
        else
        {
            for (auto index = size_t(1); index < arguments.size(); index++)
            {
                callArguments.push_back(arguments[index]);
            }
        }

        Expression direct = nf.createCallExpression(access->expression, undefined, callArguments);
        // (the object a function without `this` ignores is still evaluated, first: `(obj, f(a, b))`)
        if (!bindsThis && thisArgument && thisArgument != SyntaxKind::NullKeyword
            && !(thisArgument == SyntaxKind::Identifier && MLIRHelper::getName(thisArgument.as<Identifier>()) == UNDEFINED_NAME))
        {
            direct = nf.createBinaryExpression(thisArgument, nf.createToken(SyntaxKind::CommaToken), direct);
        }

        direct->pos = callExpression->pos;
        direct->_end = callExpression->_end;
        direct->parent = callExpression->parent;
        return mlirGen(direct, genContext);
    }

    bool MLIRGenImpl::readsOnly(Node node, SmallVectorImpl<std::string> &names)
    {
        if (!node)
        {
            return false;
        }

        switch ((SyntaxKind)node)
        {
        case SyntaxKind::Identifier:
            names.push_back(MLIRHelper::getName(node.as<Identifier>()));
            return true;
        case SyntaxKind::NumericLiteral:
        case SyntaxKind::StringLiteral:
        case SyntaxKind::NoSubstitutionTemplateLiteral:
        case SyntaxKind::TrueKeyword:
        case SyntaxKind::FalseKeyword:
        case SyntaxKind::NullKeyword:
        case SyntaxKind::ThisKeyword:
            return true;
        case SyntaxKind::ParenthesizedExpression:
            return readsOnly(node.as<ParenthesizedExpression>()->expression, names);
        case SyntaxKind::NonNullExpression:
            return readsOnly(node.as<NonNullExpression>()->expression, names);
        case SyntaxKind::AsExpression:
            return readsOnly(node.as<AsExpression>()->expression, names);
        case SyntaxKind::TypeOfExpression:
            return readsOnly(node.as<TypeOfExpression>()->expression, names);
        case SyntaxKind::PrefixUnaryExpression:
        {
            auto unary = node.as<PrefixUnaryExpression>();
            return (SyntaxKind)unary->_operator != SyntaxKind::PlusPlusToken && (SyntaxKind)unary->_operator != SyntaxKind::MinusMinusToken &&
                   readsOnly(unary->operand, names);
        }
        case SyntaxKind::BinaryExpression:
        {
            auto binary = node.as<BinaryExpression>();
            auto op = (SyntaxKind)binary->operatorToken;
            return !(op >= SyntaxKind::FirstAssignment && op <= SyntaxKind::LastAssignment) && readsOnly(binary->left, names) &&
                   readsOnly(binary->right, names);
        }
        case SyntaxKind::ConditionalExpression:
        {
            auto conditional = node.as<ConditionalExpression>();
            return readsOnly(conditional->condition, names) && readsOnly(conditional->whenTrue, names) &&
                   readsOnly(conditional->whenFalse, names);
        }
        case SyntaxKind::PropertyAccessExpression:
            // (the name after the dot is no variable)
            return readsOnly(node.as<PropertyAccessExpression>()->expression, names);
        case SyntaxKind::ElementAccessExpression:
        {
            auto element = node.as<ElementAccessExpression>();
            return readsOnly(element->expression, names) && readsOnly(element->argumentExpression, names);
        }
        case SyntaxKind::CallExpression:
        {
            // Math.abs(x), Math.max(a, b): nothing else is called
            auto call = node.as<CallExpression>();
            if (call->expression != SyntaxKind::PropertyAccessExpression)
            {
                return false;
            }

            auto callee = call->expression.as<PropertyAccessExpression>();
            if (callee->expression != SyntaxKind::Identifier || MLIRHelper::getName(callee->expression.as<Identifier>()) != "Math")
            {
                return false;
            }

            names.push_back("Math");
            for (auto &argument : call->arguments)
            {
                if (!readsOnly(argument, names))
                {
                    return false;
                }
            }

            return true;
        }
        default:
            return false;
        }
    }

    // `a.filter(f).map(g).reduce(h, first)` (#2558), any number of filters and maps in front of the reduce. The
    // library made an array of what the filter kept and another of what the map gave, to add the second up: three
    // loops and two arrays for each time the line ran - and under -mm=none, where nothing is given back, fresh
    // memory each time (45 ms for a line that takes 14 under gc, Node 22).
    //
    // The line is one loop when the functions are written in place, as arrows of one expression (two parameters
    // for the reduce, one for the others) that only read: no call but of Math, no assignment. Then nothing can tell
    // whether all of the filter ran before the first of the map or each element went through the three in turn, and
    //
    //     let acc: V = first;
    //     for (const e of a) { const x = e; if (!(x > 0)) continue; const y = x * 2; acc = acc + y; }
    //
    // is the same value, the additions in the same order. Each value has the type the library's functions give it:
    // the element type of what `a.filter(f)`, `a.filter(f).map(g)` are, and what the whole line is for `acc`.
    // Only over an array (a typed array's map keeps its element type, a class has methods of its own), and only for
    // a number or a boolean as the result.
    bool MLIRGenImpl::fusedArrayChain(CallExpression callExpression, const GenContext &genContext, ValueOrLogicalResult &result)
    {
        struct Stage
        {
            bool filter;
            ArrowFunction arrow;
            CallExpression call;
        };

        auto methodCall = [](CallExpression call, std::string &name) -> Expression {
            if (call->expression != SyntaxKind::PropertyAccessExpression || call->questionDotToken || call->typeArguments.size() > 0)
            {
                return undefined;
            }

            auto access = call->expression.as<PropertyAccessExpression>();
            if (access->questionDotToken || access->name != SyntaxKind::Identifier)
            {
                return undefined;
            }

            name = MLIRHelper::getName(access->name.as<Identifier>());
            return access->expression.as<Expression>();
        };

        // an arrow of one expression over `count` plain parameters, that only reads
        auto plainArrow = [&](Expression argument, size_t count, SmallVectorImpl<std::string> &names) -> ArrowFunction {
            if (argument != SyntaxKind::ArrowFunction)
            {
                return undefined;
            }

            auto arrow = argument.as<ArrowFunction>();
            if (arrow->parameters.size() != count || arrow->typeParameters.size() > 0 || !arrow->body ||
                arrow->body == SyntaxKind::Block || hasModifier(arrow, SyntaxKind::AsyncKeyword) || arrow->asteriskToken)
            {
                return undefined;
            }

            for (auto &parameter : arrow->parameters)
            {
                if (parameter->name != SyntaxKind::Identifier || parameter->initializer || parameter->dotDotDotToken ||
                    parameter->questionToken)
                {
                    return undefined;
                }
            }

            return readsOnly(arrow->body, names) ? arrow : ArrowFunction(undefined);
        };

        if (fusingArrayChain || !genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp ||
            genContext.allocateVarsOutsideOfOperation || genContext.allocateVarsInContextThis)
        {
            return false;
        }

        std::string name;
        auto receiver = methodCall(callExpression, name);
        if (!receiver || name != "reduce" || callExpression->arguments.size() != 2)
        {
            return false;
        }

        SmallVector<std::string> firstNames;
        SmallVector<SmallVector<std::string>, 4> stageNames;
        stageNames.emplace_back();
        auto reduceArrow = plainArrow(callExpression->arguments[0], 2, stageNames.back());
        if (!reduceArrow || !readsOnly(callExpression->arguments[1], firstNames))
        {
            return false;
        }

        // the filters and maps in front, the first of them last
        SmallVector<Stage, 4> stages;
        while (receiver == SyntaxKind::CallExpression)
        {
            auto call = receiver.as<CallExpression>();
            std::string stageName;
            auto inner = methodCall(call, stageName);
            if (!inner || (stageName != "filter" && stageName != "map") || call->arguments.size() != 1)
            {
                break;
            }

            stageNames.emplace_back();
            auto arrow = plainArrow(call->arguments[0], 1, stageNames.back());
            if (!arrow)
            {
                stageNames.pop_back();
                break;
            }

            stages.push_back({stageName == "filter", arrow, call});
            receiver = inner;
        }

        if (stages.empty())
        {
            return false;
        }

        std::reverse(stages.begin(), stages.end());
        std::reverse(stageNames.begin() + 1, stageNames.end());
        // (now: stageNames[0] the reduce's, stageNames[k + 1] those of stages[k])

        // Each function is compiled inside the ones in front of it: a name it reads from outside must not be a
        // parameter of one of those (`a.filter(n => n > 0).map(v => v * n)`, with another n outside)
        auto parameterNames = [](ArrowFunction arrow) {
            SmallVector<std::string, 2> names;
            for (auto &parameter : arrow->parameters)
            {
                names.push_back(MLIRHelper::getName(parameter->name.as<Identifier>()));
            }

            return names;
        };

        SmallVector<std::string> inFront;
        auto hides = [&](ArrowFunction arrow, SmallVectorImpl<std::string> &read) {
            auto own = parameterNames(arrow);
            return llvm::any_of(read, [&](const std::string &name) {
                return !llvm::is_contained(own, name) && llvm::is_contained(inFront, name);
            });
        };

        for (size_t index = 0; index < stages.size(); index++)
        {
            if (hides(stages[index].arrow, stageNames[index + 1]))
            {
                return false;
            }

            for (auto &parameter : parameterNames(stages[index].arrow))
            {
                inFront.push_back(parameter);
            }
        }

        if (hides(reduceArrow, stageNames[0]))
        {
            return false;
        }

        // the types, as the library's functions give them
        auto elementOf = [&](Expression expression) -> mlir::Type {
            auto arrayType = dyn_cast_if_present<mlir_ts::ArrayType>(evaluate(expression, genContext));
            return arrayType ? arrayType.getElementType() : mlir::Type();
        };

        mlir::Type resultType;
        SmallVector<mlir::Type, 4> valueTypes;
        {
            MLIRValueGuard<bool> guard(fusingArrayChain);
            fusingArrayChain = true;
            valueTypes.push_back(elementOf(receiver));
            for (auto &stage : stages)
            {
                valueTypes.push_back(valueTypes.back() ? elementOf(stage.call.as<Expression>()) : mlir::Type());
            }

            if (llvm::any_of(valueTypes, [](mlir::Type type) { return !type; }))
            {
                return false;
            }

            resultType = evaluate(callExpression.as<Expression>(), genContext);
        }

        if (!resultType || !isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir::IntegerType, mlir::FloatType>(resultType))
        {
            return false;
        }

        for (size_t index = 0; index < stages.size(); index++)
        {
            // (a filter keeps the type it is given)
            if (stages[index].filter && valueTypes[index + 1] != valueTypes[index])
            {
                return false;
            }
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = callExpression->pos;
            node->_end = callExpression->_end;
            return node;
        };

        auto chain = std::to_string(fusedArrayChains++);
        GenContext chainGenContext(genContext);
        auto typeName = [&](mlir::Type type, StringRef kind) {
            auto alias = (".FUSED_" + kind + chain).str();
            chainGenContext.typeAliasMap.insert({alias, type});
            return placed(nf.createTypeReferenceNode(placed(nf.createIdentifier(stows(alias))))).template as<TypeNode>();
        };

        auto ident = [&](const std::string &identifier) { return placed(nf.createIdentifier(stows(identifier))); };
        auto declare = [&](Identifier variable, TypeNode type, Expression initializer, NodeFlags flags) {
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(placed(nf.createVariableDeclaration(variable, undefined, type, initializer)));
            return placed(nf.createVariableStatement(undefined, placed(nf.createVariableDeclarationList(declarations, flags))))
                .template as<Statement>();
        };

        // a parameter as the function declared it, or of the type the library would call it with
        auto parameter = [&](ArrowFunction arrow, size_t index, TypeNode type, Expression value) {
            auto declaration = arrow->parameters[index];
            return declare(declaration->name.as<Identifier>(), declaration->type ? declaration->type : type, value, NodeFlags::Const);
        };

        auto accName = ".fused_acc" + chain;
        auto valueName = [&](size_t index) { return ".fused_v" + chain + "_" + std::to_string(index); };

        // the innermost block: acc = h(acc, value)
        NodeArray<Statement> statements;
        statements.push_back(parameter(reduceArrow, 0, typeName(resultType, "V"), ident(accName)));
        statements.push_back(parameter(reduceArrow, 1, typeName(valueTypes.back(), "T" + std::to_string(stages.size())),
                                       ident(valueName(stages.size()))));
        statements.push_back(placed(nf.createExpressionStatement(placed(nf.createBinaryExpression(
            ident(accName), nf.createToken(SyntaxKind::EqualsToken), reduceArrow->body.as<Expression>())))));
        auto block = placed(nf.createBlock(statements, true));

        // around it the maps and filters, the last of them first
        for (auto index = stages.size(); index-- > 0;)
        {
            auto &stage = stages[index];
            NodeArray<Statement> outer;
            outer.push_back(parameter(stage.arrow, 0, typeName(valueTypes[index], "T" + std::to_string(index)), ident(valueName(index))));
            auto body = stage.arrow->body.as<Expression>();
            if (stage.filter)
            {
                auto dropped = placed(nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::ExclamationToken),
                                                                     placed(nf.createParenthesizedExpression(body))));
                outer.push_back(placed(nf.createIfStatement(dropped, placed(nf.createContinueStatement(Identifier(undefined))), undefined)));
                outer.push_back(declare(ident(valueName(index + 1)), typeName(valueTypes[index + 1], "F" + std::to_string(index)),
                                        ident(valueName(index)), NodeFlags::Const));
            }
            else
            {
                outer.push_back(declare(ident(valueName(index + 1)), typeName(valueTypes[index + 1], "M" + std::to_string(index)), body,
                                        NodeFlags::Const));
            }

            outer.push_back(block);
            block = placed(nf.createBlock(outer, true));
        }

        auto first = declare(ident(accName), typeName(resultType, "A"), callExpression->arguments[1], NodeFlags::Let);
        if (failed(mlirGen(first, chainGenContext)))
        {
            result = mlir::failure();
            return true;
        }

        NodeArray<VariableDeclaration> loopVariables;
        loopVariables.push_back(placed(nf.createVariableDeclaration(ident(valueName(0)))));
        auto loop = placed(nf.createForOfStatement(undefined, placed(nf.createVariableDeclarationList(loopVariables, NodeFlags::Const)),
                                                   receiver, block));
        loop->parent = callExpression->parent;
        if (failed(mlirGen(loop.template as<Statement>(), chainGenContext)))
        {
            result = mlir::failure();
            return true;
        }

        result = mlirGen(ident(accName).template as<Expression>(), chainGenContext);
        return true;
    }

    // `String.fromCharCode(code)` with one code is, as source:
    //
    //     const u = code & 0xFFFF;
    //     u < 128 ? <string><char>u : String.fromCharCode(u)
    //
    // The library's function takes any number of codes, so one code was put into an array made for the call, and the
    // function made a string of one character: three blocks and a call for `s += String.fromCharCode(c)` (#2566). A
    // character is a value, its text is one of a table's, and an append of it writes the byte into the text being
    // built (CharacterTextPass). A code of 128 and above takes more than one byte and is the library's still.
    bool MLIRGenImpl::characterOfCode(CallExpression callExpression, const GenContext &genContext, ValueOrLogicalResult &result)
    {
        constexpr auto hiddenPrefix = ".char_code";
        if (callExpression->arguments.size() != 1 || callExpression->questionDotToken || callExpression->typeArguments.size() > 0 ||
            callExpression->expression != SyntaxKind::PropertyAccessExpression)
        {
            return false;
        }

        auto access = callExpression->expression.as<PropertyAccessExpression>();
        if (access->questionDotToken || access->name != SyntaxKind::Identifier || access->expression != SyntaxKind::Identifier ||
            MLIRHelper::getName(access->name.as<Identifier>()) != "fromCharCode" ||
            MLIRHelper::getName(access->expression.as<Identifier>()) != "String")
        {
            return false;
        }

        auto argument = callExpression->arguments[0];
        // (the call this one makes for a code of more than one byte)
        if (argument == SyntaxKind::SpreadElement ||
            (argument == SyntaxKind::Identifier && StringRef(MLIRHelper::getName(argument.as<Identifier>())).starts_with(hiddenPrefix)))
        {
            return false;
        }

        // where a variable of the compiler's can be declared, as for a chain of array methods
        if (!genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp || genContext.allocateVarsOutsideOfOperation ||
            genContext.allocateVarsInContextThis)
        {
            return false;
        }

        // the library's String, not a class or a variable of the program's with that name
        auto ownerType = evaluate(access->expression.as<Expression>(), genContext);
        auto ownerClass = dyn_cast_or_null<mlir_ts::ClassType>(ownerType);
        if (!ownerClass || ownerClass.getName().getValue() != "String")
        {
            return false;
        }

        auto codeType = evaluate(argument, genContext);
        codeType = codeType ? mth.stripLiteralType(codeType) : codeType;
        if (!codeType || !(isa<mlir_ts::NumberType>(codeType) || isa<mlir::IntegerType>(codeType)))
        {
            return false;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = callExpression->pos;
            node->_end = callExpression->_end;
            return node;
        };

        auto suffix = std::to_string(charactersOfCodes++);
        GenContext codeGenContext(genContext);
        auto typeName = [&](mlir::Type type, StringRef kind) {
            auto alias = (".CHAR_CODE_" + kind + suffix).str();
            codeGenContext.typeAliasMap.insert({alias, type});
            return placed(nf.createTypeReferenceNode(placed(nf.createIdentifier(stows(alias))))).template as<TypeNode>();
        };

        auto name = hiddenPrefix + suffix;
        auto ident = [&]() { return placed(nf.createIdentifier(stows(name))); };
        auto number = [&](int value) { return placed(nf.createNumericLiteral(stows(std::to_string(value)))); };

        auto unit = placed(nf.createBinaryExpression(placed(nf.createParenthesizedExpression(argument)),
                                                     nf.createToken(SyntaxKind::AmpersandToken), number(0xFFFF)));
        NodeArray<VariableDeclaration> declarations;
        declarations.push_back(
            placed(nf.createVariableDeclaration(ident(), undefined, typeName(builder.getIntegerType(32, true), "INT"), unit)));
        auto declaration = placed(nf.createVariableStatement(undefined, placed(nf.createVariableDeclarationList(declarations, NodeFlags::Const))));
        if (failed(mlirGen(declaration.template as<Statement>(), codeGenContext)))
        {
            result = mlir::failure();
            return true;
        }

        auto character = placed(nf.createTypeAssertion(
            typeName(getStringType(), "TEXT"), placed(nf.createTypeAssertion(typeName(getCharType(), "CHAR"), ident()))));
        NodeArray<Expression> arguments;
        arguments.push_back(ident());
        auto library = placed(nf.createCallExpression(callExpression->expression, undefined, arguments));
        library->parent = callExpression->parent;
        auto either = placed(nf.createConditionalExpression(
            placed(nf.createBinaryExpression(ident(), nf.createToken(SyntaxKind::LessThanToken), number(128))),
            nf.createToken(SyntaxKind::QuestionToken), character, nf.createToken(SyntaxKind::ColonToken), library));
        result = mlirGen(either.template as<Expression>(), codeGenContext);
        return true;
    }

    // `a.concat(b, c)` of strings is `a + b + c`, as source. The library's function takes any number of texts, so an
    // array was made of them for each call, and the result by a clone, a resize and a loop of copies: 10 ns for
    // `w.concat("z")` where `w + "z"` takes half of one (#2573). The concatenation knows the count of its parts.
    // An argument that is no string is the library's to convert, and a spread is the library's too.
    bool MLIRGenImpl::concatOfTexts(CallExpression callExpression, const GenContext &genContext, ValueOrLogicalResult &result)
    {
        if (callExpression->arguments.size() == 0 || callExpression->questionDotToken || callExpression->typeArguments.size() > 0 ||
            (callExpression->flags & NodeFlags::OptionalChain) == NodeFlags::OptionalChain ||
            callExpression->expression != SyntaxKind::PropertyAccessExpression)
        {
            return false;
        }

        auto access = callExpression->expression.as<PropertyAccessExpression>();
        if (access->questionDotToken || access->name != SyntaxKind::Identifier ||
            MLIRHelper::getName(access->name.as<Identifier>()) != "concat")
        {
            return false;
        }

        auto isText = [&](Expression expression) {
            if (expression == SyntaxKind::SpreadElement)
            {
                return false;
            }

            auto type = evaluate(expression, genContext);
            type = type ? mth.stripLiteralType(type) : type;
            return type && isa<mlir_ts::StringType>(type);
        };

        if (!isText(access->expression.as<Expression>()) || !llvm::all_of(callExpression->arguments, isText))
        {
            return false;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = callExpression->pos;
            node->_end = callExpression->_end;
            return node;
        };

        auto sum = placed(nf.createParenthesizedExpression(access->expression.as<Expression>())).template as<Expression>();
        for (auto argument : callExpression->arguments)
        {
            sum = placed(nf.createBinaryExpression(sum, nf.createToken(SyntaxKind::PlusToken),
                                                   placed(nf.createParenthesizedExpression(argument))))
                      .template as<Expression>();
        }

        result = mlirGen(sum, genContext);
        return true;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(CallExpression callExpression, const GenContext &genContext)
    {
        // (`i.f(x)`, `i.f!(x)`, `(i.f)(x)`: an interface's function field is called, not kept)
        Node calleeNode = callExpression->expression;
        while (calleeNode == SyntaxKind::NonNullExpression || calleeNode == SyntaxKind::ParenthesizedExpression)
        {
            calleeNode = calleeNode == SyntaxKind::NonNullExpression ? Node(calleeNode.as<NonNullExpression>()->expression)
                                                                     : Node(calleeNode.as<ParenthesizedExpression>()->expression);
        }

        llvm::SaveAndRestore<const void *> callee(calleeAccess, calleeNode.operator->());
        llvm::SaveAndRestore<bool> notLiteralElements(castsLiteralElements, false);
        if (callExpression->questionDotToken)
        {
            markElementAsked(callExpression->expression);
        }

        if (auto givenClass = staticCallGivenClass(callExpression, genContext))
        {
            return mlirGen(givenClass, genContext);
        }

        if (auto called = mlirGenCallOfGenericInterfaceMethod(callExpression, genContext))
        {
            return *called;
        }

        if (mlir::failed(checkNextCallOfGenerator(callExpression, genContext)))
        {
            return mlir::failure();
        }

        ValueOrLogicalResult fused(mlir::failure());
        if (fusedArrayChain(callExpression, genContext, fused))
        {
            return fused;
        }

        ValueOrLogicalResult character(mlir::failure());
        if (characterOfCode(callExpression, genContext, character))
        {
            return character;
        }

        ValueOrLogicalResult texts(mlir::failure());
        if (concatOfTexts(callExpression, genContext, texts))
        {
            return texts;
        }

        auto callExpr = callExpression->expression.as<Expression>();

        // a generic function given by its name (`[1, 2].map(twice)`): `(a) => twice(a)`, made for what it is called with.
        // Given as it is, it was no instance, and nothing told the call what it gives back (#2076)
        // (not to a compiler builtin, `__read_held_object<string>(value, ofValue)`, which takes the function's name)
        auto calleeName = callExpr == SyntaxKind::Identifier ? MLIRHelper::getName(callExpr.as<Identifier>()) : std::string();
        if (!StringRef(calleeName).starts_with("__"))
        {
            for (auto &argument : callExpression->arguments)
            {
                if (auto wrapped = genericFunctionAsCallback(argument, genContext))
                {
                    argument = wrapped;
                }
            }
        }

        // `p.init()` of an optional method, no `?.` in it: JavaScript calls what is there and throws a TypeError where
        // nothing is (plainCallOfOptional). (Not `f(42)` of an optional function parameter or local: still called only
        // when it is there, which tests of the tsc suite rely on - logicalAssignment5_2)
        MLIRValueGuard<bool> plainCallGuard(plainCallOfOptional);
        plainCallOfOptional = !callExpression->questionDotToken &&
                              (callExpression->flags & NodeFlags::OptionalChain) != NodeFlags::OptionalChain &&
                              stripParentheses(callExpr) == SyntaxKind::PropertyAccessExpression;

        // `g.return()` of a generator: TypeScript's takes a value or none (#2324)
        MLIRValueGuard<bool> generatorReturnGuard(callsGeneratorReturn);
        callsGeneratorReturn = false;
        if (Node callee = stripParentheses(callExpr); callee == SyntaxKind::PropertyAccessExpression && callExpression->arguments.empty()
            && MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name) == "return")
        {
            auto objectType = evaluate(callee.as<PropertyAccessExpression>()->expression, genContext);
            auto interfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(objectType ? mth.stripOptionalType(objectType) : objectType);
            auto typeName = interfaceType ? interfaceType.getName().getValue() : StringRef();
            callsGeneratorReturn = typeName.starts_with("Generator<") || typeName.starts_with("AsyncGenerator<");
        }

        // `bytes.set([1, 2], 4)`, `bytes.set(others)` of a typed array: its elements from there on. `set` is the name of its
        // indexer (`bytes[i] = v`), which took the array for an index and wrote nothing (#2172)
        if (callExpr == SyntaxKind::PropertyAccessExpression && (callExpression->arguments.size() == 1 || callExpression->arguments.size() == 2)
            && callExpression->arguments.front() != SyntaxKind::SpreadElement
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "set")
        {
            auto access = callExpr.as<PropertyAccessExpression>();
            auto isTypedArray = [](mlir::Type type) {
                auto classType = dyn_cast_or_null<mlir_ts::ClassType>(type);
                auto name = classType ? classType.getName().getValue() : StringRef();
                return name.starts_with("TypedArray<") || name.starts_with("ConvertingTypedArray<");
            };
            if (isTypedArray(evaluate(access->expression, genContext)))
            {
                auto sourceType = evaluate(callExpression->arguments.front(), genContext);
                if (isTypedArray(sourceType) || (sourceType && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(sourceType)))
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto setFrom = nf.createPropertyAccessExpression(access->expression, nf.createIdentifier(S("__setFrom")));
                    setFrom->pos = access->pos;
                    setFrom->_end = access->_end;
                    auto call = nf.createCallExpression(setFrom, undefined, callExpression->arguments);
                    call->pos = callExpression->pos;
                    call->_end = callExpression->_end;
                    call->parent = callExpression->parent;
                    return mlirGen(call.as<CallExpression>(), genContext);
                }
            }
        }

        // `new Array(n).fill(v)`, `new Array<T>(n).fill(v)`: a plain array of v's type, or T (USER RULING #1980; it was the
        // default library's Array class,
        // whose fill hands back its inner array: under -mm=own a borrow, not to be returned)
        if (callExpr == SyntaxKind::PropertyAccessExpression && callExpression->arguments.size() >= 1
            && callExpression->arguments.front() != SyntaxKind::SpreadElement)
        {
            auto access = callExpr.as<PropertyAccessExpression>();
            auto object = stripParentheses(access->expression);
            if (MLIRHelper::getName(access->name) == "fill" && object == SyntaxKind::NewExpression)
            {
                auto newExpression = object.as<NewExpression>();
                if (newExpression->expression == SyntaxKind::Identifier
                    && MLIRHelper::getName(newExpression->expression.as<Identifier>()) == "Array"
                    && newExpression->typeArguments.size() <= 1 && newExpression->arguments.size() == 1
                    && newExpression->arguments.front() != SyntaxKind::SpreadElement && !symbolTable.lookup("Array").first)
                {
                    // (of the type written, `new Array<string>(n).fill(".")`)
                    auto typeWritten = newExpression->typeArguments.size() == 1;
                    auto argumentType = evaluate(callExpression->arguments.front(), genContext);
                    argumentType = argumentType ? mth.wideStorageType(mth.stripLiteralType(argumentType)) : argumentType;
                    auto valueType = typeWritten ? getType(newExpression->typeArguments.front(), genContext) : argumentType;
                    auto filled = callExpression;
                    if (valueType && isa<mlir::IntegerType>(valueType) && !typeWritten)
                    {
                        valueType = getNumberType();
                    }

                    if (valueType)
                    {
                        // (a number literal is an integer here; JavaScript's array of it is of numbers: the value is given
                        // as a number, `new Array(n).fill(<number>0)`, or fill's T is the integer's and the array cast to it)
                        if (argumentType && isa<mlir::IntegerType>(argumentType) && isa<mlir_ts::NumberType>(valueType))
                        {
                            NodeFactory nf(NodeFactoryFlags::None);
                            NodeArray<Expression> arguments;
                            for (auto argument : callExpression->arguments)
                            {
                                arguments.push_back(argument);
                            }

                            auto asNumber = nf.createTypeAssertion(nf.createToken(SyntaxKind::NumberKeyword).as<TypeNode>(), arguments.front());
                            asNumber->pos = arguments.front()->pos;
                            asNumber->_end = arguments.front()->_end;
                            arguments[0] = asNumber;
                            filled = nf.createCallExpression(callExpression->expression, callExpression->typeArguments, arguments);
                            filled->pos = callExpression->pos;
                            filled->_end = callExpression->_end;
                            filled->parent = callExpression->parent;
                        }
                    }

                    if (valueType && newExpression->pos >= 0 && !isa<mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::NullType, mlir_ts::UndefinedType,
                                          mlir_ts::NeverType, mlir_ts::VoidType>(valueType))
                    {
                        auto savedPlace = filledNewArrayPlace;
                        auto savedType = filledNewArrayType;
                        filledNewArrayPlace = {static_cast<int>(newExpression->pos), static_cast<int>(newExpression->_end)};
                        filledNewArrayType = getArrayType(valueType);
                        MLIRValueGuard<mlir::Value> filledGuard(filledNewArray, mlir::Value());
                        auto result = mlirGenCallExpressionBody(filled, genContext);
                        filledNewArrayPlace = savedPlace;
                        filledNewArrayType = savedType;
                        // -mm=own: the array made, which fill gives back, is the value: what the call gave back is a
                        // borrow of it, and a parameter's default kept as a field (`d: number[] = new Array(3).fill(0)`)
                        // was "a parameter, kept here" (#2028); the new array is the value's own, as `new Array(3)` is
                        // ...when it is the array this call fills: a call generated twice (an object literal given to the
                        // generic fill) left the first generation's array, whose op was erased, and returning it made a
                        // "null operand found" in place of the "second owner" error (#2057). Only compared, never read.
                        auto fillsIt = [&](mlir::Operation *call) {
                            return call && llvm::any_of(call->getOperands(), [&](mlir::Value operand) {
                                if (operand == filledNewArray)
                                {
                                    return true;
                                }

                                auto castOp = operand.getDefiningOp<mlir_ts::CastOp>();
                                return castOp && castOp.getIn() == filledNewArray;
                            });
                        };
                        if (compileOptions.memoryModel == MemoryModelOwn && !result.failed_or_no_value() && filledNewArray &&
                            filledNewArray.getType() == V(result).getType() && fillsIt(V(result).getDefiningOp()))
                        {
                            return filledNewArray;
                        }

                        return result;
                    }
                }
            }

            // `JSON.stringify(x)` of an `any` (or of an array of them, `a.flat(Infinity)`) under -mm=own, which reads no `any`
            // by key: said here, at the program's call, not in the library's body ("element access of a value of type
            // 'any'" in lib.generics.ts, #2042)
            if (compileOptions.memoryModel == MemoryModelOwn && callExpression->arguments.size() >= 1 &&
                access->expression == SyntaxKind::Identifier && MLIRHelper::getName(access->expression.as<Identifier>()) == "JSON" &&
                MLIRHelper::getName(access->name) == "stringify" && !isLocationInDefaultLib(loc(callExpression)))
            {
                // (a field's too, `{ v: o }`; a type met again is not walked twice)
                llvm::SmallPtrSet<mlir::Type, 8> seen;
                std::function<bool(mlir::Type)> holdsAny = [&](mlir::Type type) -> bool {
                    if (!type || !seen.insert(type).second)
                    {
                        return false;
                    }

                    auto anyField = [&](ArrayRef<mlir_ts::FieldInfo> fields) {
                        return llvm::any_of(fields, [&](const mlir_ts::FieldInfo &field) {
                            return !isa<mlir_ts::FunctionType, mlir_ts::BoundFunctionType>(field.type) && holdsAny(field.type);
                        });
                    };

                    if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
                    {
                        return anyField(tupleType.getFields());
                    }

                    if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
                    {
                        return anyField(constTupleType.getFields());
                    }

                    if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
                    {
                        if (auto storageType = dyn_cast<mlir_ts::ObjectStorageType>(objectType.getStorageType()))
                        {
                            return anyField(storageType.getFields());
                        }

                        return holdsAny(objectType.getStorageType());
                    }

                    if (isa<mlir_ts::AnyType>(type))
                    {
                        return true;
                    }

                    if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
                    {
                        return holdsAny(arrayType.getElementType());
                    }

                    if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
                    {
                        return holdsAny(optionalType.getElementType());
                    }

                    if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
                    {
                        return llvm::any_of(unionType.getTypes(), holdsAny);
                    }

                    return false;
                };

                auto givenType = evaluate(callExpression->arguments.front(), genContext);
                if (holdsAny(givenType))
                {
                    emitError(loc(callExpression)) << TSLANG_CODE(20883)
                        << "-mm=own: 'JSON.stringify' of a value of type '" << to_print(givenType)
                        << "' is not supported: it would read an 'any' by its keys, which -mm=own does not";
                    return mlir::failure();
                }
            }

            // `vs.reduce(f)` of objects, no initial value, under -mm=own: the accumulator starts as the first element, which
            // the array owns and the library does not copy (it copies values, strings and arrays of values): said here,
            // at the program's call, not in the library's body (#2022). With an initial value it is the program's own
            auto reduceName = MLIRHelper::getName(access->name);
            if (compileOptions.memoryModel == MemoryModelOwn && callExpression->arguments.size() == 1 &&
                (reduceName == "reduce" || reduceName == "reduceRight") && !isLocationInDefaultLib(loc(callExpression)))
            {
                auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(evaluate(object, genContext));
                auto elementType = arrayType ? arrayType.getElementType() : mlir::Type();
                if (elementType && isa<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(elementType))
                {
                    emitError(loc(callExpression)) << TSLANG_CODE(20882)
                        << "-mm=own: '" << reduceName << "' with no initial value starts from an element of '"
                        << to_print(arrayType) << "', which the array owns and does not give up; give an initial value "
                           "the accumulator owns ('" << reduceName << "(f, init)')";
                    return mlir::failure();
                }
            }

            // `xs.reduce((acc, x) => { ...; return acc; }, init)` under -mm=own: a callback that returns its accumulator
            // parameter gives back a borrow of what the library gave it, which the library cannot keep ("'result' borrows a
            // call's result" in lib.generics.ts). Said here, at the callback's `return`, as the same loop in the program
            // says it (#2059); a callback that makes a new accumulator works
            if (compileOptions.memoryModel == MemoryModelOwn && callExpression->arguments.size() == 2 &&
                (reduceName == "reduce" || reduceName == "reduceRight") && !isLocationInDefaultLib(loc(callExpression)))
            {
                auto callback = callExpression->arguments.front();
                while (callback == SyntaxKind::ParenthesizedExpression)
                {
                    callback = callback.as<ParenthesizedExpression>()->expression;
                }

                if (callback == SyntaxKind::ArrowFunction || callback == SyntaxKind::FunctionExpression)
                {
                    auto function = callback.as<FunctionLikeDeclarationBase>();
                    auto accName = function->parameters.size() > 0 && function->parameters.front()->name == SyntaxKind::Identifier
                                       ? MLIRHelper::getName(function->parameters.front()->name)
                                       : std::string();
                    auto namesAcc = [&](Node expression) {
                        while (expression == SyntaxKind::ParenthesizedExpression)
                        {
                            expression = expression.as<ParenthesizedExpression>()->expression;
                        }

                        // (`(acc[k] = v, acc)`: the comma's last)
                        while (expression == SyntaxKind::BinaryExpression
                               && expression.as<BinaryExpression>()->operatorToken == SyntaxKind::CommaToken)
                        {
                            expression = expression.as<BinaryExpression>()->right;
                            while (expression == SyntaxKind::ParenthesizedExpression)
                            {
                                expression = expression.as<ParenthesizedExpression>()->expression;
                            }
                        }

                        return expression == SyntaxKind::Identifier && MLIRHelper::getName(expression) == accName;
                    };

                    Node returnedAcc;
                    if (!accName.empty() && function->body)
                    {
                        if (function->body == SyntaxKind::Block)
                        {
                            ts::FilterVisitorSkipFuncsAST<ReturnStatement> visitor(SyntaxKind::ReturnStatement, [&](ReturnStatement returnStatement) {
                                if (!returnedAcc && returnStatement->expression && namesAcc(returnStatement->expression))
                                {
                                    returnedAcc = returnStatement;
                                }
                            });
                            visitor.visit(function->body);
                        }
                        else if (namesAcc(function->body))
                        {
                            returnedAcc = function->body;
                        }
                    }

                    // (an accumulator of values - a number, a string - is copied, and works)
                    auto initType = returnedAcc ? evaluate(callExpression->arguments[1], genContext) : mlir::Type();
                    auto valueAcc = initType && isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::StringType, mlir::IntegerType,
                                                    mlir::FloatType>(mth.stripLiteralType(initType));
                    if (returnedAcc && initType && !valueAcc)
                    {
                        emitError(loc(returnedAcc)) << TSLANG_CODE(20884)
                            << "-mm=own: this '" << reduceName << "' callback returns its accumulator '" << accName
                            << "', a borrow of what '" << reduceName << "' gave it, which -mm=own cannot give back; return a new "
                               "accumulator ('{ ...acc, k: v }', '[...acc, x]'), or write the loop with 'for...of'";
                        return mlir::failure();
                    }
                }
            }

            // `xs.map(x => x)` under -mm=own of elements that have an owner: the callback gives back what the array owns, and
            // the new array would own it too - said here, not in the library's body. `flatMap(x => x)` takes only the
            // elements of what it is given: it is given a copy (#2089)
            if (compileOptions.memoryModel == MemoryModelOwn && callExpression->arguments.size() == 1 &&
                (reduceName == "map" || reduceName == "flatMap") && !isLocationInDefaultLib(loc(callExpression)))
            {
                auto callback = stripParentheses(callExpression->arguments.front());
                if (callback == SyntaxKind::ArrowFunction)
                {
                    auto function = callback.as<ArrowFunction>();
                    auto parameter = function->parameters.size() > 0 ? function->parameters.front() : ParameterDeclaration();
                    auto body = function->body && function->body != SyntaxKind::Block ? stripParentheses(function->body.as<Expression>())
                                                                                     : Expression();
                    if (parameter && parameter->name == SyntaxKind::Identifier && body && body == SyntaxKind::Identifier
                        && MLIRHelper::getName(parameter->name) == MLIRHelper::getName(body.as<Identifier>()))
                    {
                        auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(evaluate(object, genContext));
                        auto elementType = arrayType ? arrayType.getElementType() : mlir::Type();
                        if (reduceName == "flatMap" && isa_and_nonnull<mlir_ts::ArrayType>(elementType))
                        {
                            NodeFactory nf(NodeFactoryFlags::None);
                            NodeArray<Expression> elements;
                            auto spread = nf.createSpreadElement(body);
                            spread->pos = body->pos;
                            spread->_end = body->_end;
                            elements.push_back(spread);
                            auto copy = nf.createArrayLiteralExpression(elements);
                            copy->pos = body->pos;
                            copy->_end = body->_end;
                            function->body = copy;
                        }
                        else if (reduceName == "map"
                                 && isa_and_nonnull<mlir_ts::ArrayType, mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(
                                     elementType))
                        {
                            emitError(loc(body)) << TSLANG_CODE(20885)
                                << "-mm=own: this 'map' callback returns its element '" << MLIRHelper::getName(body.as<Identifier>())
                                << "', which the array owns and the new array would own too; return a copy ('[..." << MLIRHelper::getName(body.as<Identifier>())
                                << "]', '{ ..." << MLIRHelper::getName(body.as<Identifier>()) << " }'), or hold 'Shared<T>' elements";
                            return mlir::failure();
                        }
                    }
                }
            }

            // `[1, 2, 3].fill(n)`, `[3, 1, 2].sort()`: what the method gives back is its receiver, a borrow of the array
            // literal made for the call; under -mm=own the array itself is the value, the call's own, as the literal is
            // (a parameter's default kept as a field was "a parameter, kept here", #2034)
            auto methodName = MLIRHelper::getName(access->name);
            if (compileOptions.memoryModel == MemoryModelOwn && object == SyntaxKind::ArrayLiteralExpression &&
                (methodName == "fill" || methodName == "sort" || methodName == "reverse" || methodName == "copyWithin"))
            {
                MLIRValueGuard<const void *> literalGuard(freshReceiverLiteral, static_cast<const void *>(object.operator->()));
                MLIRValueGuard<mlir::Value> receiverGuard(freshReceiver, mlir::Value());
                auto result = mlirGenCallExpressionBody(callExpression, genContext);
                if (result.failed_or_no_value() || !freshReceiver)
                {
                    return result;
                }

                // (the array given as the receiver: the literal, or the array it is cast to, `[1, 2, 3]` made as numbers)
                auto receiver = freshReceiver;
                if (auto callOp = V(result).getDefiningOp<mlir_ts::CallIndirectOp>(); callOp && callOp.getArgOperands().size() >= 1)
                {
                    auto given = callOp.getArgOperands().front();
                    auto *givenOp = given.getDefiningOp();
                    auto castOp = mlir::dyn_cast_or_null<mlir_ts::CastOp>(givenOp);
                    if (mlir::isa_and_nonnull<mlir_ts::CreateArrayOp>(givenOp) || (castOp && castOp.getIn() == freshReceiver))
                    {
                        receiver = given;
                    }
                }

                {
                    return receiver;
                }

                return result;
            }
        }

        return mlirGenCallExpressionBody(callExpression, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenCallExpressionBody(CallExpression callExpression, const GenContext &genContext)
    {
        auto location = loc(callExpression);

        // `Array.from(t)`, `xs.concat(t)` of a tuple: `Array.from([...t])`, and so `f(t)` of a `readonly T[]` parameter below.
        // For this call only
        auto writtenArguments = callExpression->arguments;
        NodeArray<Expression> givenArguments;
        auto restoreArguments = llvm::make_scope_exit([&]() {
            putBackWritten(callExpression->arguments, writtenArguments, givenArguments); });
        if (writtenArguments.size() > 0 && onlyReadsArrays(callExpression->expression, false, genContext))
        {
            NodeArray<Expression> arrays;
            for (auto argument : writtenArguments)
            {
                arrays.push_back(tupleAsReadonlyArray(argument, genContext));
            }

            arrays.pos = writtenArguments.pos;
            arrays._end = writtenArguments._end;
            givenArguments = arrays;
            callExpression->arguments = arrays;
        }

        // `.holds_layout<T>(o)` (made by mlirGenMethodOfAny): whether the `any` o holds a value of the layout of T
        if (callExpression->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpression->expression.as<Identifier>()) == ".holds_layout"
            && callExpression->typeArguments.size() == 1 && callExpression->arguments.size() == 1)
        {
            auto layoutType = getType(callExpression->typeArguments.front(), genContext);
            auto held = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(held)
            if (!layoutType || !isa<mlir_ts::AnyType>(V(held).getType()))
            {
                return mlir::failure();
            }

            return V(builder.create<mlir_ts::IsTupleOfLayoutOp>(location, getBooleanType(), V(held), mlir::TypeAttr::get(layoutType)));
        }

        if (auto ofAny = mlirGenMethodOfAny(callExpression, genContext))
        {
            return *ofAny;
        }

        // `o.m(...)` of a method the class implements more than once: the overload the arguments pick (resolveMethodOverload)
        {
            auto failed = false;
            if (auto resolved = resolveMethodOverload(callExpression, failed, genContext))
            {
                return mlirGen(resolved, genContext);
            }

            if (failed)
            {
                return mlir::failure();
            }
        }

        // `a.flat(2)` of an array: `a.flat().flat()`, each taking one level away, which is the type TypeScript gives it
        // (`flat()` takes no depth, #1783); a depth written as a number literal only
        if (auto callee = stripParentheses(callExpression->expression); callee == SyntaxKind::PropertyAccessExpression
            && !callExpression->questionDotToken && callExpression->arguments.size() == 1
            && callExpression->arguments[0] == SyntaxKind::NumericLiteral
            && MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name) == "flat"
            && !callee.as<PropertyAccessExpression>()->questionDotToken)
        {
            auto object = callee.as<PropertyAccessExpression>()->expression;
            auto objectType = evaluate(object, genContext);
            auto depthText = convertWideToUTF8(callExpression->arguments[0].as<NumericLiteral>()->text);
            int depth = 0;
            if (objectType && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(objectType)
                && !StringRef(depthText).getAsInteger(10, depth) && depth >= 1 && depth <= 32)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                Expression flattened = object;
                for (auto level = 0; level < depth; level++)
                {
                    auto access = nf.createPropertyAccessExpression(flattened, nf.createIdentifier(S("flat")));
                    access->pos = callee->pos;
                    access->_end = callee->_end;
                    auto call = nf.createCallExpression(access, undefined, NodeArray<Expression>());
                    call->pos = callExpression->pos;
                    call->_end = callExpression->_end;
                    call->parent = callExpression->parent;
                    flattened = call;
                }

                return mlirGen(flattened, genContext);
            }
        }

        std::optional<SourceCopyScope> copyScope;
        if (auto copyName = callCopyNames.find(static_cast<const void *>(callExpression.operator->())); copyName != callCopyNames.end())
        {
            copyScope.emplace(*this, copyName->second, callExpression);
        }

        if (auto settled = allSettledOfCalls(callExpression, genContext))
        {
            auto method = MLIRHelper::getName(callExpression->expression.as<PropertyAccessExpression>()->name);
            auto ownAny = method == "any" && compileOptions.memoryModel == MemoryModelOwn;
            auto dropsReasons = false;
            if (ownAny)
            {
                // -mm=own can't copy an `any` that holds an object: what was caught is moved into the settled value, and from
                // there into the errors below (#2112)
                removeGenericFunctionMap(".settle_moved");
                if (mlir::failed(parsePartialStatements(
                        S("function __settle_moved<T>(f: () => T): { status: string, value?: T, reason: any } {\n"
                          "try { return { status: 'fulfilled', value: f(), reason: 0 }; }\n"
                        // (its value said to be undefined: of a function that returns nothing the object was made again, the reason copied)
                          "catch (e) { let r: any = 0; [r, e] = [e, r]; return { status: 'rejected', value: undefined, reason: r }; }\n}\n"))))
                {
                    return mlir::failure();
                }

                // (settled shapes of values of two types, a union or one made of both, copy the reason: none is kept, #2014)
                auto settledType = dyn_cast_or_null<mlir_ts::ArrayType>(mth.convertConstArrayTypeToArrayType(evaluate(settled, genContext)));
                auto severalShapes = settledType && isa<mlir_ts::UnionType>(settledType.getElementType());
                if (settled == SyntaxKind::ArrayLiteralExpression)
                {
                    mlir::Type firstShape;
                    for (auto element : settled.as<ArrayLiteralExpression>()->elements)
                    {
                        auto shape = evaluate(element, genContext);
                        severalShapes |= firstShape && shape != firstShape;
                        firstShape = shape;
                    }
                }

                if (severalShapes)
                {
                    MLIRValueGuard<bool> droppedGuard(settledReasonsDropped);
                    settledReasonsDropped = true;
                    settled = allSettledOfCalls(callExpression, genContext);
                    dropsReasons = true;
                }
            }

            removeGenericFunctionMap(dropsReasons ? ".settle_value" : ".settle");
            if ((!ownAny || dropsReasons) && mlir::failed(parsePartialStatements(
                    !dropsReasons ? S("function __settle<T>(f: () => T): { status: string, value?: T, reason?: any } {\n"
                                   "try { return { status: 'fulfilled', value: f() }; }\n"
                                   "catch (e) { return { status: 'rejected', reason: e }; }\n}\n")
                               : S("function __settle_value<T>(f: () => T): { status: string, value?: T } {\n"
                                   "try { return { status: 'fulfilled', value: f() }; }\n"
                                   "catch (e) { return { status: 'rejected' }; }\n}\n"))))
            {
                return mlir::failure();
            }

            // `Promise.any([...])`: the first fulfilled value of them, each settled as for allSettled (#1813); all
            // rejected, an AggregateError of their reasons, in order (#1942: an Error, with no `errors`)
            if (method == "any")
            {
                removeGenericFunctionMap(".promise_any");
                // (-mm=own can't copy an `any` holding an object into the errors: it is moved there, or an Error is thrown
                // where the reasons were dropped). Of the settled array's own element: of values of two types (`[bad(), v(3)]` of a function that only throws,
                // whose value is an `any`) it is a union of two settled shapes, and an array of one of them it was not
                // (#2014)
                if (mlir::failed(parsePartialStatements(
                        ownAny && !dropsReasons
                            ? S("function __promise_any<S>(settled: S[]) {\n"
                                "for (const s of settled) if (s.status == 'fulfilled') return s.value!;\n"
                                "const failed = new AggregateError([], 'All promises were rejected');\n"
                                "for (let i = 0; i < settled.length; i++) {\n"
                                "failed.errors.push(0);\n"
                                "[failed.errors[i], settled[i].reason] = [settled[i].reason, failed.errors[i]];\n}\n"
                                "throw failed;\n}\n")
                        : ownAny
                            ? S("function __promise_any<S>(settled: S[]) {\n"
                                "for (const s of settled) if (s.status == 'fulfilled') return s.value!;\n"
                                "throw new Error('All promises were rejected');\n}\n")
                            : S("function __promise_any<S>(settled: S[]) {\n"
                                "const errors: any[] = [];\n"
                                "for (const s of settled) { if (s.status == 'fulfilled') return s.value!; errors.push(s.reason); }\n"
                                "throw new AggregateError(errors, 'All promises were rejected');\n}\n"))))
                {
                    return mlir::failure();
                }

                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> arguments;
                arguments.push_back(settled);
                auto callee = nf.createIdentifier(S(".promise_any"));
                callee->pos = callExpression->pos;
                callee->_end = callExpression->_end;
                auto anyCall = nf.createCallExpression(callee, undefined, arguments);
                anyCall->pos = callExpression->pos;
                anyCall->_end = callExpression->_end;
                return mlirGen(anyCall, genContext);
            }

            return mlirGen(settled, genContext);
        }

        // `f().catch(g)`, `f().finally(g)`
        if (auto settled = settledCallAsTry(callExpression, genContext))
        {
            return mlirGen(settled, genContext);
        }

        // `Array.isArray(x)`: `typeof x === "array"` (arrayIsArrayAsTypeOf)
        if (auto asTypeOf = arrayIsArrayAsTypeOf(callExpression, genContext))
        {
            return mlirGen(asTypeOf, genContext);
        }

        // `o.hasOwnProperty(k)`, `Object.prototype.hasOwnProperty.call(o, k)`: `k in o` (#1803). Object's method, which
        // an index signature's type (`Record<string, number>`) would read as an element; an object here has no
        // prototype to inherit a key from. A class or an interface keeps its own member of the name.
        {
            auto callee = stripParentheses(callExpression->expression);
            Expression object = undefined;
            Expression key = undefined;
            if (callee == SyntaxKind::PropertyAccessExpression && !callExpression->questionDotToken)
            {
                auto access = callee.as<PropertyAccessExpression>();
                auto name = MLIRHelper::getName(access->name);
                if (name == "hasOwnProperty" && callExpression->arguments.size() == 1 && !access->questionDotToken)
                {
                    object = access->expression;
                    key = callExpression->arguments[0];
                }
                else if (name == "call" && callExpression->arguments.size() == 2
                         && access->expression == SyntaxKind::PropertyAccessExpression)
                {
                    auto method = access->expression.as<PropertyAccessExpression>();
                    auto prototype = method->expression;
                    if (MLIRHelper::getName(method->name) == "hasOwnProperty" && prototype == SyntaxKind::PropertyAccessExpression
                        && MLIRHelper::getName(prototype.as<PropertyAccessExpression>()->name) == "prototype"
                        && prototype.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
                        && MLIRHelper::getName(prototype.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "Object")
                    {
                        object = callExpression->arguments[0];
                        key = callExpression->arguments[1];
                    }
                }
            }

            if (object && key)
            {
                auto objectType = evaluate(object, genContext);
                // (`Record<string, number>` is the library's class ObjectDictionary, which has none)
                auto ownMember = false;
                if (auto classType = dyn_cast_or_null<mlir_ts::ClassType>(objectType))
                {
                    auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                    ownMember = !classInfo || classInfo->findMethod("hasOwnProperty");
                }
                else if (auto interfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(objectType))
                {
                    auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                    ownMember = !interfaceInfo || interfaceInfo->findMethod("hasOwnProperty")
                        || interfaceInfo->findField(MLIRHelper::TupleFieldName("hasOwnProperty", builder.getContext()));
                }

                if (objectType && !ownMember)
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto inExpression = nf.createBinaryExpression(key, nf.createToken(SyntaxKind::InKeyword), object);
                    inExpression->pos = callExpression->pos;
                    inExpression->_end = callExpression->_end;
                    inExpression->parent = callExpression->parent;
                    return mlirGen(inExpression.as<Expression>(), genContext);
                }
            }
        }

        if (auto made = mlirGenPrototypeCall(callExpression, genContext))
        {
            return *made;
        }

        if (auto made = mlirGenTimerWithArguments(callExpression, genContext))
        {
            return *made;
        }

        // `f.bind(obj)` of a function value (#1970)
        if (auto bound = mlirGenFunctionBind(callExpression, genContext))
        {
            return *bound;
        }

        // `f.call(obj, a, b)`, `f.apply(obj, [a, b])` of a function value (#2047)
        if (auto called = mlirGenFunctionCallApply(callExpression, genContext))
        {
            return *called;
        }

        convertersAsCallbacks(callExpression, genContext);

        auto callExpr = callExpression->expression.as<Expression>();


        // `Array(3)`, `Array<number>(3)`, `Array(1, 2)`: `new Array(...)`, as in JavaScript (it was the default
        // library's static class Array, of no length and no elements: "can't resolve property '.index' of class
        // 'Array'"). A program's own Array function is called as it is.
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == "Array" &&
            !symbolTable.lookup("Array").first && [&]() {
                auto calleeType = evaluate(callExpr, genContext);
                return !calleeType || !mth.isAnyFunctionType(calleeType, true);
            }())
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto newArray = nf.createNewExpression(callExpr, callExpression->typeArguments, callExpression->arguments);
            newArray->pos = callExpression->pos;
            newArray->_end = callExpression->_end;
            return mlirGen(newArray, genContext);
        }

        // A call of an overloaded function: the implementation's result, of the type of the overload signature the
        // arguments match (`pick("abc")` of `pick(x: string): string; pick(x: number): number; pick(x: string |
        // number): string | number {...}` is a string, #1811)
        if (overloadResultCall != static_cast<const void *>(callExpression.operator->()))
        {
            if (auto overloadType = overloadReturnTypeOfCall(callExpression, genContext))
            {
                MLIRValueGuard<const void *> overloadGuard(overloadResultCall);
                overloadResultCall = static_cast<const void *>(callExpression.operator->());
                auto result = mlirGen(callExpression, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                if (V(result).getType() == overloadType)
                {
                    return result;
                }

                return cast(location, overloadType, V(result), genContext);
            }
        }

        // of the default library, and of the function it calls (makeHeldObjectCalls)
        if (callExpr == SyntaxKind::Identifier)
        {
            auto calleeName = MLIRHelper::getName(callExpr.as<Identifier>());
            if (calleeName == "__read_held_object")
            {
                return mlirGenReadHeldObject(location, callExpression, genContext);
            }

            if (calleeName == ".is_held" || calleeName == ".held_as")
            {
                return mlirGenHeldObjectAs(location, callExpression, calleeName == ".is_held", genContext);
            }

            if (calleeName == ".held_vtable")
            {
                return mlirGenHeldVTable(location, callExpression, genContext);
            }

            if (calleeName == ".seen_as")
            {
                return mlirGenSeenAs(location, callExpression, genContext);
            }
        }

        // gpuMap, gpuFilter, gpuFold, and gpuSort with a compare or values: snippets of arrow kernels that have the
        // callbacks as their own (mlirGenGpuCallbackBuiltin)
        if (callExpr == SyntaxKind::Identifier)
        {
            auto calleeName = MLIRHelper::getName(callExpr.as<Identifier>());
            if (calleeName == "gpuMap" || calleeName == "gpuFilter" || calleeName == "gpuFold" ||
                (calleeName == "gpuSort" && callExpression->arguments.size() >= 2))
            {
                return mlirGenGpuCallbackBuiltin(location, callExpression, calleeName, genContext);
            }

            // inline_asm(asm, constraints, ...operands, { volatile, intel, alignStack }): its last argument, an object
            // literal written in the call, is the flags of the asm (mlirGenInlineAsmWithFlags)
            if (calleeName == "inline_asm" && callExpression->arguments.size() >= 3 &&
                callExpression->arguments.back() == SyntaxKind::ObjectLiteralExpression)
            {
                return mlirGenInlineAsmWithFlags(location, callExpression, genContext);
            }

            // gpuMatMul(c, a, b, m, n, k, options?): a snippet launching a kernel of its own per element type and
            // form, which calls the generated ones (mlirGenGpuMatMul)
            if (calleeName == "gpuMatMul")
            {
                return mlirGenGpuMatMul(location, callExpression, genContext);
            }

            // npuMatMul(c, a, b, m, n, k, options?): a snippet calling the NPU's runtime (mlirGenNpuMatMul)
            if (calleeName == "npuMatMul")
            {
                return mlirGenNpuMatMul(location, callExpression, genContext);
            }

            // npuRun(result, arrow, [x, ...sizes], ...): the arrow made one NPU graph (mlirGenNpuRun)
            if (calleeName == "npuRun")
            {
                return mlirGenNpuRun(location, callExpression, genContext);
            }

            // npuLaunch(kernel, n, ...arguments): an element-wise @kernel made one NPU graph (mlirGenNpuLaunch)
            if (calleeName == "npuLaunch")
            {
                return mlirGenNpuLaunch(location, callExpression, genContext);
            }

            // a @kernel function given a callback for a parameter of a function type: a kernel of its own for the
            // call (mlirGenGpuKernelWithCallbacks)
            if (llvm::is_contained({"gpuLaunch", "gpuReduce", "gpuMin", "gpuMax"}, calleeName) &&
                callExpression->arguments.size() >= 3 && callExpression->arguments[0] == SyntaxKind::Identifier)
            {
                auto found = gpuKernelFunctions.find(MLIRHelper::getName(callExpression->arguments[0].as<Identifier>()));
                if (found != gpuKernelFunctions.end() && found->second->body &&
                    llvm::any_of(found->second->parameters,
                                 [](ParameterDeclaration parameter) { return parameter->type == SyntaxKind::FunctionType; }))
                {
                    return mlirGenGpuKernelWithCallbacks(location, callExpression, found->second, genContext);
                }
            }
        }

        // `gpuLaunch((i: int) => { ... }, n)` (gpuReduce, gpuMin, gpuMax too): the arrow is a kernel of its own, its
        // captured variables passed to it (mlirGenGpuArrowLaunch)
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() >= 1 &&
            (callExpression->arguments[0] == SyntaxKind::ArrowFunction ||
             callExpression->arguments[0] == SyntaxKind::FunctionExpression) &&
            llvm::is_contained({"gpuLaunch", "gpuReduce", "gpuMin", "gpuMax"},
                               MLIRHelper::getName(callExpr.as<Identifier>())))
        {
            return mlirGenGpuArrowLaunch(location, callExpression, genContext);
        }

        // `structuredClone(x)`, where the program declares none (#1718), and `.structured_clone(x)`, in the helpers it makes
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && callExpression->arguments.front() != SyntaxKind::SpreadElement)
        {
            auto name = MLIRHelper::getName(callExpr.as<Identifier>());
            if (name == ".structured_clone"
                || (name == "structuredClone" && !resolveIdentifier(location, "structuredClone", genContext)))
            {
                auto result = mlirGen(callExpression->arguments.front(), genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                return mlirGenStructuredClone(location, V(result), genContext);
            }
        }

        // `.inspect(x)`, in the helpers mlirGenInspectString makes (`__inspect` there): x as console.log prints
        // it inside an array or an object
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            return mlirGenInspectString(location, V(result), true, genContext);
        }

        // `.inspect_argument(x)`: ...as it prints an argument of its own, a string without quotes
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect_argument")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            return mlirGenInspectString(location, V(result), false, genContext);
        }

        // `.inspect_own(x)`: x of a type that holds itself, with its fields inline (callInspectOwnHelper)
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect_own")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            llvm::SmallVector<mlir::Type> outerTypes;
            std::swap(outerTypes, typesBeingPrinted);
            auto restoreTypes = llvm::make_scope_exit([&]() { std::swap(outerTypes, typesBeingPrinted); });
            return mlirGenInspectString(location, V(result), true, genContext);
        }

        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect_enter")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            CAST_A(by, location, getNumberType(), V(result), genContext);
            return mlirGenInspectEnter(location, by, genContext);
        }

        // `.table(rows)`: console.table's text; `.inspect_whole(x)`: x as it is in a cell of it, laid out by itself
        if (callExpr == SyntaxKind::Identifier && (callExpression->arguments.size() == 1 || callExpression->arguments.size() == 2)
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".table")
        {
            GenContext rowsGenContext(genContext);
            rowsGenContext.inspectArguments = false;
            auto result = mlirGen(callExpression->arguments.front(), rowsGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            mlir::Value columns;
            if (callExpression->arguments.size() == 2)
            {
                auto columnsResult = mlirGen(callExpression->arguments.back(), rowsGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(columnsResult)
                columns = V(columnsResult);
            }

            return mlirGenTableText(location, V(result), columns, rowsGenContext);
        }

        // `.inspect_deep(x, depth)`: console.dir's text
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 2
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect_deep")
        {
            GenContext deepGenContext(genContext);
            deepGenContext.inspectArguments = false;
            auto result = mlirGen(callExpression->arguments.front(), deepGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto depthResult = mlirGen(callExpression->arguments.back(), deepGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(depthResult)
            CAST_A(depth, location, getNumberType(), V(depthResult), deepGenContext);
            return mlirGenInspectDeep(location, V(result), depth, deepGenContext);
        }

        // `.table_row(x)`: the cells of a row of it
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".table_row")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            return mlirGenTableRow(location, V(result), genContext);
        }

        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect_whole")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            return mlirGenTableCell(location, V(result), genContext);
        }

        // `.inspect_key(k)`: a key as console.log prints it: a name as it is, any other in quotes
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect_key")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            return callInspectHelper(location, "inspected_key",
                "function __inspected_key<TKey>(__k: TKey): string {\n"
                "    let __plain = __k.length > 0 && !(__k[0] >= \"0\" && __k[0] <= \"9\");\n"
                "    for (let __i = 0; __i < __k.length; __i++) {\n"
                "        const __c = __k[__i];\n"
                "        if (!((__c >= \"a\" && __c <= \"z\") || (__c >= \"A\" && __c <= \"Z\") || (__c >= \"0\" && __c <= \"9\") || __c == \"_\")) __plain = false;\n"
                "    }\n"
                "    return __plain ? __k : __inspect(__k);\n"
                "}\n", V(result), genContext);
        }

        // `.inspect_top(x)`: x as print gives it, a string as it is (`__print_spread` below)
        if (callExpr == SyntaxKind::Identifier && callExpression->arguments.size() == 1
            && MLIRHelper::getName(callExpr.as<Identifier>()) == ".inspect_top")
        {
            auto result = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            if (isa<mlir_ts::StringType>(V(result).getType()))
            {
                return result;
            }

            return mlirGenInspectString(location, V(result), false, genContext);
        }

        // what is printed, or made a text, may be of any type: a place narrowed before a call that changed it is what it holds
        // now (readsAsDeclared)
        if ((callExpr == SyntaxKind::Identifier
             && (llvm::is_contained({"String", "Boolean"}, MLIRHelper::getName(callExpr.as<Identifier>()))
                 || (MLIRHelper::getName(callExpr.as<Identifier>()) == "print" && !resolveIdentifier(location, "print", genContext))))
            || (callExpr == SyntaxKind::PropertyAccessExpression
                && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
                && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "console"))
        {
            for (auto argument : callExpression->arguments)
            {
                markTested(argument);
            }
        }

        // `print(a, ...xs, b)`: what is spread is printed too, each value as an argument of its own (#2030; it added
        // nothing). The text is made, piece by piece, by functions of its own, and printed:
        //   print(.print_piece(.print_spread(.inspect_top(a), true, xs), false, .inspect_top(b)))
        // (`started`: a piece is known to be in the text before, else it has one where it is not empty. Each generic, so
        // made again for each print of a spread, as `.settle` is)
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == "print"
            && !resolveIdentifier(location, "print", genContext)
            && llvm::any_of(callExpression->arguments, [](auto argument) { return argument == SyntaxKind::SpreadElement; }))
        {
            removeGenericFunctionMap(".print_spread");
            removeGenericFunctionMap(".print_piece");
            if (mlir::failed(parsePartialStatements(
                    S("function __print_spread<T>(s: string, started: boolean, xs: T): string {\n"
                      "let r = \"\" + s; let first = !started && r.length == 0;\n"
                      "for (const e of xs) { if (!first) r += \" \"; first = false; r += __inspect_top(e); }\n"
                      "return r;\n}\n"
                      "function __print_piece<P>(s: string, started: boolean, p: P): string {\n"
                      "if (started || s.length > 0) return s + \" \" + p; return \"\" + p;\n}\n"))))
            {
                return mlir::failure();
            }

            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto made, Node source) {
                made->pos = source->pos;
                made->_end = source->_end;
                return made;
            };
            auto call = [&](const char *name, NodeArray<Expression> arguments, Node source) -> Expression {
                return placed(nf.createCallExpression(placed(nf.createIdentifier(stows(std::string(name))), source), undefined,
                                                      arguments),
                              source);
            };

            Expression text = undefined;
            auto started = false;
            for (auto argument : callExpression->arguments)
            {
                auto flag = placed(nf.createToken(started ? SyntaxKind::TrueKeyword : SyntaxKind::FalseKeyword), argument)
                                .as<Expression>();
                auto soFar = text ? text : placed(nf.createStringLiteral(S("")), argument).as<Expression>();
                if (argument == SyntaxKind::SpreadElement)
                {
                    NodeArray<Expression> arguments;
                    arguments.push_back(soFar);
                    arguments.push_back(flag);
                    arguments.push_back(argument.as<SpreadElement>()->expression);
                    text = call(".print_spread", arguments, argument);
                    continue;
                }

                NodeArray<Expression> pieceArguments;
                pieceArguments.push_back(argument);
                auto piece = call(".inspect_top", pieceArguments, argument);
                if (!text)
                {
                    text = piece;
                }
                else
                {
                    NodeArray<Expression> arguments;
                    arguments.push_back(soFar);
                    arguments.push_back(flag);
                    arguments.push_back(piece);
                    text = call(".print_piece", arguments, argument);
                }

                started = true;
            }

            NodeArray<Expression> printArguments;
            printArguments.push_back(text);
            auto printCall = placed(nf.createCallExpression(callExpr, undefined, printArguments), callExpression);
            return mlirGen(printCall.as<CallExpression>(), genContext);
        }

        // `console.table(rows)`: `console.log(.table(rows))`, its text made for the type of the rows (#2148)
        if (callExpr == SyntaxKind::PropertyAccessExpression && (callExpression->arguments.size() == 1 || callExpression->arguments.size() == 2)
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "console"
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "table")
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto made, Node source) {
                made->pos = source->pos;
                made->_end = source->_end;
                return made;
            };
            NodeArray<Expression> tableArguments;
            for (auto argument : callExpression->arguments)
            {
                tableArguments.push_back(argument);
            }

            auto text = placed(nf.createCallExpression(nf.createIdentifier(S(".table")), undefined, tableArguments), callExpression);
            NodeArray<Expression> logArguments;
            logArguments.push_back(text);
            auto log = placed(nf.createPropertyAccessExpression(callExpr.as<PropertyAccessExpression>()->expression, nf.createIdentifier(S("log"))), callExpression);
            auto logCall = placed(nf.createCallExpression(log, undefined, logArguments), callExpression);
            return mlirGen(logCall.as<CallExpression>(), genContext);
        }

        // `console.dir(x, { depth: 4 })`: `console.log(.inspect_deep(x, 4))`, a string in quotes too (#2296)
        if (callExpr == SyntaxKind::PropertyAccessExpression && (callExpression->arguments.size() == 1 || callExpression->arguments.size() == 2)
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "console"
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "dir"
            && callExpression->arguments.front() != SyntaxKind::SpreadElement)
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto made, Node source) {
                made->pos = source->pos;
                made->_end = source->_end;
                return made;
            };

            // (the options written there: `depth`, null or Infinity for no end of it; colours and the others are not printed here)
            Expression depth = placed(nf.createNumericLiteral(S("2"), TokenFlags::None), callExpression);
            if (callExpression->arguments.size() == 2 && callExpression->arguments.back() == SyntaxKind::ObjectLiteralExpression)
            {
                for (auto property : callExpression->arguments.back().as<ObjectLiteralExpression>()->properties)
                {
                    if (property == SyntaxKind::PropertyAssignment && property.as<PropertyAssignment>()->name == SyntaxKind::Identifier
                        && MLIRHelper::getName(property.as<PropertyAssignment>()->name) == "depth")
                    {
                        depth = property.as<PropertyAssignment>()->initializer;
                        if (depth == SyntaxKind::NullKeyword)
                        {
                            depth = placed(nf.createNumericLiteral(S("1000000"), TokenFlags::None), callExpression);
                        }
                    }
                }
            }

            NodeArray<Expression> textArguments;
            textArguments.push_back(callExpression->arguments.front());
            textArguments.push_back(depth);
            auto text = placed(nf.createCallExpression(nf.createIdentifier(S(".inspect_deep")), undefined, textArguments), callExpression);
            NodeArray<Expression> logArguments;
            logArguments.push_back(text);
            auto log = placed(nf.createPropertyAccessExpression(callExpr.as<PropertyAccessExpression>()->expression, nf.createIdentifier(S("log"))), callExpression);
            auto logCall = placed(nf.createCallExpression(log, undefined, logArguments), callExpression);
            return mlirGen(logCall.as<CallExpression>(), genContext);
        }

        // `console.log(x)`: its arguments are printed as Node prints them (`[ 1, 'a' ]`), not as String() makes them
        auto isConsoleOutput = callExpr == SyntaxKind::PropertyAccessExpression
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "console"
            && llvm::is_contained({"log", "info", "warn", "error", "debug", "trace", "group", "groupCollapsed"},
                                  MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name));

        // `console.log("%j", o)`: `%j` prints its argument as JSON (#2167): `console.log("%s", JSON.stringify(o))`
        if (isConsoleOutput && callExpression->arguments.size() > 1 && callExpression->arguments.front() == SyntaxKind::StringLiteral)
        {
            auto format = callExpression->arguments.front().as<ts::StringLiteral>()->text;
            llvm::SmallDenseSet<size_t> asJson;
            auto next = size_t(1);
            for (auto index = size_t(0); index + 1 < format.size() && next < callExpression->arguments.size(); index++)
            {
                if (format[index] != S('%'))
                {
                    continue;
                }

                auto letter = format[++index];
                if (letter == S('j'))
                {
                    format[index] = S('s');
                    asJson.insert(next);
                }

                if (string(S("sdifjoOc")).find(letter) != string::npos)
                {
                    next++;
                }
            }

            if (!asJson.empty())
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto placed = [&](auto made, Node source) {
                    made->pos = source->pos;
                    made->_end = source->_end;
                    return made;
                };
                NodeArray<Expression> formatArguments;
                for (auto [index, argument] : llvm::enumerate(callExpression->arguments))
                {
                    if (index == 0)
                    {
                        formatArguments.push_back(placed(nf.createStringLiteral(format), argument));
                        continue;
                    }

                    if (!asJson.contains(index))
                    {
                        formatArguments.push_back(argument);
                        continue;
                    }

                    NodeArray<Expression> jsonArguments;
                    jsonArguments.push_back(argument);
                    auto stringify = placed(nf.createPropertyAccessExpression(nf.createIdentifier(S("JSON")), nf.createIdentifier(S("stringify"))), argument);
                    formatArguments.push_back(placed(nf.createCallExpression(stringify, undefined, jsonArguments), argument));
                }

                auto formatCall = placed(nf.createCallExpression(callExpr, undefined, formatArguments), callExpression);
                return mlirGen(formatCall.as<CallExpression>(), genContext);
            }
        }

        // `String.raw(strings, ...values)`: a tag's own arguments given on, or `{ raw: [...] }` (#2251)
        if (callExpr == SyntaxKind::PropertyAccessExpression && callExpression->arguments.size() > 0
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "String"
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "raw")
        {
            if (!ensureSourceHelper(location, "string_raw",
                    "function __string_raw<T>(raw: T[], values: string[]): string {\n"
                    "let r = \"\";\n"
                    "for (let i = 0; i < raw.length; i++) { r += raw[i]; if (i + 1 < raw.length && i < values.length) r += values[i]; }\n"
                    "return r;\n"
                    "}\n", genContext))
            {
                return mlir::failure();
            }

            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto made) {
                made->pos = callExpression->pos;
                made->_end = callExpression->_end;
                return made;
            };
            auto textOf = [&](Expression value) {
                NodeArray<Expression> stringArguments;
                stringArguments.push_back(value);
                return placed(nf.createCallExpression(placed(nf.createIdentifier(S("String"))), undefined, stringArguments)).template as<Expression>();
            };
            NodeArray<Expression> values;
            for (auto index = 1; index < (int)callExpression->arguments.size(); index++)
            {
                auto argument = callExpression->arguments[index];
                if (argument != SyntaxKind::SpreadElement)
                {
                    values.push_back(textOf(argument));
                    continue;
                }

                auto itemName = [&]() { return placed(nf.createIdentifier(S(".raw_value"))); };
                NodeArray<ParameterDeclaration> parameters;
                parameters.push_back(placed(nf.createParameterDeclaration(undefined, undefined, itemName(), undefined, undefined)));
                NodeArray<Expression> mapArguments;
                mapArguments.push_back(placed(nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                                     nf.createToken(SyntaxKind::EqualsGreaterThanToken), textOf(itemName()))));
                auto mapped = placed(nf.createCallExpression(
                    placed(nf.createPropertyAccessExpression(argument.as<SpreadElement>()->expression, placed(nf.createIdentifier(S("map"))))),
                    undefined, mapArguments));
                values.push_back(placed(nf.createSpreadElement(mapped)));
            }

            NodeArray<TypeNode> stringType;
            auto valuesType = placed(nf.createArrayTypeNode(nf.createToken(SyntaxKind::StringKeyword).as<TypeNode>()));
            auto valuesArray = placed(nf.createAsExpression(placed(nf.createArrayLiteralExpression(values, false)), valuesType));
            NodeArray<Expression> rawArguments;
            rawArguments.push_back(placed(nf.createPropertyAccessExpression(callExpression->arguments[0], placed(nf.createIdentifier(S("raw"))))));
            rawArguments.push_back(valuesArray);
            auto rawCall = placed(nf.createCallExpression(placed(nf.createIdentifier(S(".string_raw"))), undefined, rawArguments));
            return mlirGen(rawCall.as<Expression>(), genContext);
        }

        // `s.replace(/a/g, m => m + m)`: a function in place of the text (#1635), the default library's `__replaceWith`
        if (callExpr == SyntaxKind::PropertyAccessExpression && callExpression->arguments.size() == 2)
        {
            auto access = callExpr.as<PropertyAccessExpression>();
            auto name = MLIRHelper::getName(access->name);
            auto given = stripParentheses(callExpression->arguments[1]);
            auto isText = [&](mlir::Type type) { return type && isa<mlir_ts::StringType>(mth.stripLiteralType(type)); };
            auto isReplace = (name == "replace" || name == "replaceAll") && isText(evaluate(access->expression, genContext));
            auto isFunction = isReplace && (given == SyntaxKind::ArrowFunction || given == SyntaxKind::FunctionExpression);
            if (isReplace && !isFunction)
            {
                auto givenType = evaluate(given, genContext);
                isFunction = givenType && mth.isAnyFunctionType(givenType);
            }

            if (isFunction)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> arguments;
                arguments.push_back(callExpression->arguments[0]);
                arguments.push_back(nf.createToken(name == "replaceAll" ? SyntaxKind::TrueKeyword : SyntaxKind::FalseKeyword).as<Expression>());
                auto takesGroups = false;
                arguments.push_back(replacerOfTexts(callExpression->arguments[0], callExpression->arguments[1], takesGroups, genContext));
                auto replaceWith = nf.createPropertyAccessExpression(
                    access->expression, nf.createIdentifier(takesGroups ? S("__replaceWithGroups") : S("__replaceWith")));
                replaceWith->pos = access->pos;
                replaceWith->_end = access->_end;
                auto call = nf.createCallExpression(replaceWith, undefined, arguments);
                call->pos = callExpression->pos;
                call->_end = callExpression->_end;
                return mlirGen(call.as<Expression>(), genContext);
            }
        }

        // `if (Array.isArray(x)) x.push(v)` of an `any` or an `unknown`
        if (auto changed = mlirGenAnyArrayChange(location, callExpression, genContext))
        {
            return *changed;
        }

        // `new Array(2).fill("z")`, `Array(2).fill("z")`: an array of what it is filled with
        if (callExpr == SyntaxKind::PropertyAccessExpression && callExpression->arguments.size() > 0
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "fill")
        {
            auto made = stripParentheses(callExpr.as<PropertyAccessExpression>()->expression);
            auto isArray = [&](Expression callee, auto typeArguments, auto arguments) {
                return callee == SyntaxKind::Identifier && MLIRHelper::getName(callee.as<Identifier>()) == "Array"
                       && typeArguments.size() == 0 && arguments.size() == 1 && !symbolTable.lookup("Array").first;
            };
            auto isNewArray = made == SyntaxKind::NewExpression
                && isArray(made.as<NewExpression>()->expression, made.as<NewExpression>()->typeArguments, made.as<NewExpression>()->arguments);
            auto isCalledArray = made == SyntaxKind::CallExpression
                && isArray(made.as<CallExpression>()->expression, made.as<CallExpression>()->typeArguments, made.as<CallExpression>()->arguments);
            auto filledWith = isNewArray || isCalledArray ? evaluate(callExpression->arguments[0], genContext) : mlir::Type();
            if (filledWith && !mth.isNoneType(filledWith) && !mth.isGenericType(filledWith))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto placed = [&](auto node, auto source) {
                    node->pos = source->pos;
                    node->_end = source->_end;
                    return node;
                };
                GenContext filledGenContext(genContext);
                // (`fill(null)`, to be mapped or written later: of anything)
                auto elementType = isa<mlir_ts::NullType, mlir_ts::UndefinedType>(filledWith)
                    ? mlir::Type(getAnyType()) : mth.wideStorageType(mth.stripLiteralType(filledWith));
                // given to an array of a type the value is of (`const b: Cell[] = Array(9).fill(" ")` of a Cell
                // `"X" | "O" | " "`): the array made is said to be of that type, as `Array(9)` is `any[]` in
                // TypeScript (#1797)
                mlir_ts::ArrayType assertedArrayType;
                if (auto receiverArray = dyn_cast_or_null<mlir_ts::ArrayType>(
                        genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type()))
                {
                    llvm::StringMap<std::pair<ts::TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
                    auto receiverElement = receiverArray.getElementType();
                    if (receiverElement != elementType && !mth.isGenericType(receiverElement)
                        && isTrue(mth.extendsType(location, filledWith, receiverElement, typeParamsWithArgs)))
                    {
                        assertedArrayType = receiverArray;
                    }
                }

                filledGenContext.typeAliasMap.insert_or_assign(".FILL_T", elementType);
                NodeArray<TypeNode> typeArguments;
                typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(S(".FILL_T")).as<Node>()));
                auto arguments = isNewArray ? made.as<NewExpression>()->arguments : made.as<CallExpression>()->arguments;
                auto newArray = placed(nf.createNewExpression(placed(nf.createIdentifier(S("Array")), made), typeArguments, arguments), made);
                auto access = placed(nf.createPropertyAccessExpression(newArray, nf.createIdentifier(S("fill"))), callExpr);
                auto call = placed(nf.createCallExpression(access, callExpression->typeArguments, callExpression->arguments), callExpression);
                if (assertedArrayType)
                {
                    filledGenContext.clearReceiverTypes();
                    auto filled = mlirGen(call.as<Expression>(), filledGenContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(filled)
                    if (V(filled).getType() == assertedArrayType)
                    {
                        return filled;
                    }

                    MLIRValueGuard<bool> assertionGuard(castIsAssertion);
                    castIsAssertion = true;
                    return cast(location, assertedArrayType, V(filled), genContext);
                }

                return mlirGen(call.as<Expression>(), filledGenContext);
            }
        }

        // `xs[Symbol.iterator]()` of an `Iterable<T>`: an object with `next` here, its own iterator (#1632)
        if (callExpr == SyntaxKind::ElementAccessExpression && callExpression->arguments.size() == 0)
        {
            auto access = callExpr.as<ElementAccessExpression>();
            auto key = access->argumentExpression;
            if (key == SyntaxKind::PropertyAccessExpression && key.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
                && MLIRHelper::getName(key.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "Symbol"
                && MLIRHelper::getName(key.as<PropertyAccessExpression>()->name) == SYMBOL_ITERATOR)
            {
                auto interfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(evaluate(access->expression, genContext));
                if (interfaceType && iteratorElementType(interfaceType) && !withScopeHasProperty(interfaceType, SYMBOL_ITERATOR))
                {
                    return mlirGen(access->expression, genContext);
                }
            }
        }

        // `Array(3)` is `new Array(3)`, as in JavaScript (#1624)
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == "Array"
            && !symbolTable.lookup("Array").first && !getFunctionMap().count("Array"))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto newExpression = nf.createNewExpression(callExpr, callExpression->typeArguments, callExpression->arguments);
            newExpression->pos = callExpression->pos;
            newExpression->_end = callExpression->_end;
            return mlirGen(newExpression.as<Expression>(), genContext);
        }

        // `const shapes: Shape[] = xs.map((x) => ({ kind: "circle", r: x }))`: the callback gives shapes (#2996)
        if (auto typed = mlirGenCallGivingExpected(callExpression, genContext))
        {
            return *typed;
        }

        // `xs.filter(isString)`: strings
        if (auto narrowed = mlirGenFilterByPredicate(callExpression, genContext))
        {
            return *narrowed;
        }

        // `f!(x)`: f read out checked, a TypeError where it is missing (CalleeNonNull, TSLANG 187)
        if (callExpr == SyntaxKind::NonNullExpression)
        {
            callExpr->internalFlags |= InternalFlags::CalleeNonNull;
        }
        // -mm=own: `p.init()` of an optional method, no `?.` in it, is called as `p.init!()` is: the method read out
        // unchecked, its presence checked. Read as one bound to `p` or undefined, merged, the method called was not one
        // the own passes could follow (#2023); the other models call it so too (plainCallOfOptional)
        else if (plainCallOfOptional && compileOptions.memoryModel == MemoryModelOwn &&
                 callExpr == SyntaxKind::PropertyAccessExpression && !callExpr.as<PropertyAccessExpression>()->questionDotToken)
        {
            auto calleeType = dyn_cast_if_present<mlir_ts::OptionalType>(evaluate(callExpr, genContext));
            if (calleeType && mth.isAnyFunctionType(calleeType.getElementType()))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto checked = nf.createNonNullExpression(callExpr);
                checked->pos = callExpr->pos;
                checked->_end = callExpr->_end;
                checked->internalFlags |= InternalFlags::CalleeNonNull;
                callExpression->expression = checked;
                callExpr = checked.as<Expression>();
            }
        }

        // `(() => { ... })()`: an arrow called where it is written (GenContext::immediatelyCalledIn)
        {
            auto callee = callExpr;
            while (callee == SyntaxKind::ParenthesizedExpression)
            {
                callee = callee.as<ParenthesizedExpression>()->expression;
            }

            if (callee == SyntaxKind::ArrowFunction)
            {
                immediatelyCalledArrows.insert(static_cast<const void *>(callee.operator->()));
            }
        }

        // `g[Symbol.iterator]()` of a generator (`[Symbol.asyncIterator]` of an async one): the generator itself,
        // as JavaScript's generators are their own iterators. Its object has a step and no member of that name;
        // a method returning `this` on it was resolved through an outer generator's alias when one generator is
        // made inside another's machinery, and under -mm=own is refused - the expression itself is not.
        if (callExpression->arguments.size() == 0 && callExpr == SyntaxKind::ElementAccessExpression)
        {
            auto elementAccess = callExpr.as<ElementAccessExpression>();
            auto wellKnown = wellKnownSymbolName(elementAccess->argumentExpression);
            if ((wellKnown == SYMBOL_ITERATOR || wellKnown == SYMBOL_ASYNC_ITERATOR) &&
                evaluateProperty(elementAccess->expression, GENERATOR_STEP, genContext) &&
                !evaluateProperty(elementAccess->expression, wellKnown.str(), genContext))
            {
                return mlirGen(elementAccess->expression.as<Expression>(), genContext);
            }
        }

        // `a.concat(x, [y, z])`: an argument that is not an array is one element, as `[x]` - the array's
        // concat (lib.generics), and the default library's `Array<T>` class's, take arrays only
        if (callExpr == SyntaxKind::PropertyAccessExpression
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "concat"
            && llvm::any_of(callExpression->arguments, [](auto arg) { return arg != SyntaxKind::SpreadElement; }))
        {
            auto isArrayObject = [](mlir::Type type) {
                if (isa<mlir_ts::ArrayType>(type))
                {
                    return true;
                }

                auto classType = dyn_cast<mlir_ts::ClassType>(type);
                return classType && classType.getName().getValue().starts_with("Array<");
            };

            auto objectType = evaluate(callExpr.as<PropertyAccessExpression>()->expression, genContext);
            if (objectType && isArrayObject(mth.wideStorageType(objectType)))
            {
                auto isArrayLike = [&](mlir::Type type) {
                    type = mth.wideStorageType(mth.stripLiteralType(type));
                    return isa<mlir_ts::ArrayType>(type) || isa<mlir_ts::ConstArrayType>(type)
                        || isa<mlir_ts::TupleType>(type) || isa<mlir_ts::ConstTupleType>(type);
                };

                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> arguments;
                auto changed = false;
                GenContext concatGenContext(genContext);
                auto receiverElementType = mlir::Type();
                if (auto receiverArrayType = dyn_cast<mlir_ts::ArrayType>(mth.wideStorageType(objectType)))
                {
                    receiverElementType = receiverArrayType.getElementType();
                }

                for (auto [argIndex, arg] : llvm::enumerate(callExpression->arguments))
                {
                    auto argType = arg == SyntaxKind::SpreadElement ? mlir::Type() : evaluate(arg, genContext);
                    // an array or one element, known at run time (`acc.concat(x)` of an `x: number | number[]`): its elements
                    // or itself (#1840; it was always one element)
                    auto unionArgType = argType ? dyn_cast<mlir_ts::UnionType>(mth.wideStorageType(mth.stripLiteralType(argType)))
                                                : mlir_ts::UnionType();
                    // (`r[k]` of a `Record<string, T | T[]>`, whose key may be missing: it was one element, #3001)
                    if (auto optionalType = argType ? dyn_cast<mlir_ts::OptionalType>(argType) : mlir_ts::OptionalType();
                        optionalType && receiverElementType && !isa<mlir_ts::OptionalType>(receiverElementType))
                    {
                        if (auto presentType = dyn_cast<mlir_ts::UnionType>(optionalType.getElementType()))
                        {
                            unionArgType = presentType;
                            argType = presentType;
                            auto present = nf.createNonNullExpression(arg);
                            present->pos = arg->pos;
                            present->_end = arg->_end;
                            arg = present;
                        }
                    }

                    // (or an `any`, an array or not: `acc.concat(Array.isArray(x) ? flat(x) : x)` of an `x: any`)
                    auto anyArg = isa_and_nonnull<mlir_ts::AnyType>(argType);
                    if (receiverElementType
                        && (anyArg
                            || (unionArgType
                                && llvm::any_of(unionArgType.getTypes(), [](mlir::Type member) { return isa<mlir_ts::ArrayType>(member); })))
                        // (an `any` is walked as itself: narrowed by its typeof, a number[]'s elements were read as `any`s)
                        && (anyArg ? ensureSourceHelper(location, "concat_any_part",
                                                        "function __concat_any_part<TConcatE, TConcatV>(__v: any): TConcatE[] {\n"
                                                        "    const __r: TConcatE[] = [];\n"
                                                        "    if (!Array.isArray(__v)) {\n"
                                                        "        __r.push(<TConcatE>__v);\n"
                                                        "        return __r;\n"
                                                        "    }\n"
                                                        "    const __whole: any = __v;\n"
                                                        "    for (const __x of __whole) __r.push(<TConcatE>__x);\n"
                                                        "    return __r;\n"
                                                        "}\n",
                                                        genContext)
                                   : ensureSourceHelper(location, "concat_part",
                                              "function __concat_part<TConcatE, TConcatV>(__v: TConcatV): TConcatE[] {\n"
                                              "    if (typeof __v == 'array') {\n"
                                              "        const __r: TConcatE[] = [];\n"
                                              "        for (const __x of __v) __r.push(<TConcatE>__x);\n"
                                              "        return __r;\n"
                                              "    }\n"
                                              "    return [<TConcatE>__v];\n"
                                              "}\n",
                                              genContext)))
                    {
                        auto elementAlias = ".CONCAT_PART_E" + std::to_string(argIndex);
                        auto valueAlias = ".CONCAT_PART_V" + std::to_string(argIndex);
                        concatGenContext.typeAliasMap.insert_or_assign(elementAlias, receiverElementType);
                        concatGenContext.typeAliasMap.insert_or_assign(valueAlias, argType);
                        NodeArray<TypeNode> partTypeArguments;
                        partTypeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(elementAlias)).as<Node>()));
                        partTypeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(valueAlias)).as<Node>()));
                        NodeArray<Expression> partArguments;
                        partArguments.push_back(arg);
                        arguments.push_back(nf.createCallExpression(nf.createIdentifier(anyArg ? S(".concat_any_part") : S(".concat_part")), partTypeArguments, partArguments));
                        changed = true;
                        continue;
                    }

                    if (argType && !isArrayLike(argType))
                    {
                        NodeArray<Expression> elements;
                        elements.push_back(arg);
                        arguments.push_back(nf.createArrayLiteralExpression(elements, false));
                        changed = true;
                        continue;
                    }

                    arguments.push_back(arg);
                }

                if (changed)
                {
                    auto newCall = nf.createCallExpression(callExpr, callExpression->typeArguments, arguments);
                    newCall->pos = callExpression->pos;
                    newCall->_end = callExpression->_end;
                    return mlirGen(newCall, concatGenContext);
                }
            }
        }

        // a call of a @gpu function launches it (docs/gpu.md): `f(n, ...args)` is `gpuLaunch(f, n, ...args)`, and
        // `f([w, h], ...args)` a grid. One of an @npu function is `npuLaunch(f, n, ...args)` (docs/npu.md). Inside a
        // kernel (on the GPU already) it is a plain call.
        if ((!gpuLaunchedFunctions.empty() || !npuLaunchedFunctions.empty()) &&
            callExpr == SyntaxKind::Identifier && callExpression->arguments.size() >= 1 &&
            !(genContext.funcOp && genContext.funcOp->hasAttr("tslang.gpu_kernel")))
        {
            auto calleeName = MLIRHelper::getName(callExpr.as<Identifier>());
            {
                auto onGpu = gpuLaunchedFunctions.count(calleeName) != 0;
                auto onNpu = npuLaunchedFunctions.count(calleeName) != 0;
                if (onGpu && onNpu)
                {
                    emitError(location) << TSLANG_CODE(20901) << "'" << calleeName
                                        << "' is marked @gpu and @npu, so a call does not say which runs it: mark it "
                                           "@kernel, and call gpuLaunch or npuLaunch";
                    return mlir::failure();
                }

                if (onGpu || onNpu)
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    NodeArray<Expression> launchArguments;
                    launchArguments.push_back(callExpr);
                    for (auto argument : callExpression->arguments)
                    {
                        launchArguments.push_back(argument);
                    }

                    auto launch = nf.createCallExpression(nf.createIdentifier(onNpu ? S("npuLaunch") : S("gpuLaunch")),
                                                          undefined, launchArguments);
                    launch->pos = callExpression->pos;
                    launch->_end = callExpression->_end;
                    return mlirGen(launch.as<CallExpression>(), genContext);
                }
            }
        }

        // a @kernel called on the CPU takes a typed array (Float32Array, ...) as a kernel does, as a T[]: its view
        // (mlirGenTypedArrayView), a local the call is given instead (docs/gpu.md)
        if (!gpuKernelFunctions.empty() && callExpr == SyntaxKind::Identifier &&
            gpuKernelFunctions.count(MLIRHelper::getName(callExpr.as<Identifier>())) &&
            !(genContext.funcOp && genContext.funcOp->hasAttr("tslang.gpu_kernel")))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            NodeArray<Expression> arguments;
            auto changed = false;
            // the kernel's parameter, as its declaration says (it may come after this call): the T[] the view is seen
            // as (a Float64Array for a number[])
            auto kernelDeclaration = gpuKernelFunctions[MLIRHelper::getName(callExpr.as<Identifier>())];
            for (auto [index, argument] : llvm::enumerate(callExpression->arguments))
            {
                if (argument != SyntaxKind::SpreadElement && typedArrayElementType(evaluate(argument, genContext)))
                {
                    auto value = mlirGen(argument, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(value)
                    mlir::Type asElementType;
                    if (kernelDeclaration && index < kernelDeclaration->parameters.size() &&
                        kernelDeclaration->parameters[index]->type)
                    {
                        auto paramType = getType(kernelDeclaration->parameters[index]->type, genContext);
                        if (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(paramType);
                            arrayType && isa<mlir_ts::NumberType>(arrayType.getElementType()) &&
                            typedArrayElementType(V(value).getType()).isF64())
                        {
                            asElementType = arrayType.getElementType();
                        }
                    }

                    auto view = mlirGenTypedArrayView(location, V(value), genContext, asElementType);
                    EXIT_IF_FAILED_OR_NO_VALUE(view)
                    auto name = ".gpu_view" + std::to_string(gpuViewCount++);
                    auto viewDecl = std::make_shared<VariableDeclarationDOM>(name, V(view).getType(), location);
                    DECLARE(viewDecl, V(view));
                    arguments.push_back(nf.createIdentifier(stows(name)));
                    changed = true;
                    continue;
                }

                arguments.push_back(argument);
            }

            if (changed)
            {
                auto newCall = nf.createCallExpression(callExpr, callExpression->typeArguments, arguments);
                newCall->pos = callExpression->pos;
                newCall->_end = callExpression->_end;
                return mlirGen(newCall, genContext);
            }
        }

        // `gpuLaunch(kernel, [w, h], ...args)` and `[w, h, d]`: the kernel runs on a grid, taking its x and y (and z)
        // first (docs/gpu.md). The extents are written out, as an array literal, so that how many there are is
        // known here: they go to mlirGenGpuLaunch as operands of their own.
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == "gpuLaunch"
            && callExpression->arguments.size() >= 2 && callExpression->arguments[1] == SyntaxKind::ArrayLiteralExpression)
        {
            auto extents = callExpression->arguments[1].as<ArrayLiteralExpression>()->elements;
            if (extents.size() < 2 || extents.size() > 3
                || llvm::any_of(extents, [](auto element) { return element == SyntaxKind::SpreadElement; }))
            {
                emitError(location) << TSLANG_CODE(20477) << "gpuLaunch(kernel, [w, h], ...args) or [w, h, d]: a grid has 2 or 3 extents";
                return mlir::failure();
            }

            SmallVector<mlir::Value, 4> operands;
            auto pushOperand = [&](Expression expression) -> mlir::LogicalResult {
                auto value = mlirGen(expression, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(value)
                operands.push_back(V(value));
                return mlir::success();
            };

            if (mlir::failed(pushOperand(callExpression->arguments[0])))
                return mlir::failure();
            for (auto extent : extents)
                if (mlir::failed(pushOperand(extent)))
                    return mlir::failure();
            for (size_t argument = 2; argument < callExpression->arguments.size(); argument++)
            {
                if (callExpression->arguments[argument] == SyntaxKind::SpreadElement)
                {
                    emitError(location) << TSLANG_CODE(20478) << "gpuLaunch's arguments are written out, not spread";
                    return mlir::failure();
                }

                if (mlir::failed(pushOperand(callExpression->arguments[argument])))
                    return mlir::failure();
            }

            return mlirGenGpuLaunch(location, operands, false, genContext, (unsigned)extents.size());
        }

        // `Math.min(a, b)`, `Math.max(a, b, c)`, `Math.hypot(x, y)` of numbers: compiled as they are, not as a call with
        // an array of the arguments (mlirGenMathMinMaxHypot)
        if (callExpr == SyntaxKind::PropertyAccessExpression
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "Math")
        {
            auto name = MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name);
            if (name == "min" || name == "max" || name == "hypot")
            {
                auto result = mlirGenMathMinMaxHypot(location, callExpression, name, genContext);
                if (result.failed() || result.value)
                {
                    return result;
                }
            }
        }

        // `Atomics.add(a, i, v)` and the rest on a plain array (`number[]`, `float[]`, `int[]`, ...), not a TypedArray:
        // one atomic instruction on the element (docs/gpu.md), so that a @kernel can combine what its threads find. It is
        // the compiler's, not the default library's (whose Atomics takes TypedArrays), so that it is there without one, and
        // the element's type picks the instruction: `fadd` for floats, `add` for integers. min and max are not JavaScript's.
        if (callExpr == SyntaxKind::PropertyAccessExpression
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "Atomics"
            && callExpression->arguments.size() >= 1
            && llvm::none_of(callExpression->arguments, [](auto arg) { return arg == SyntaxKind::SpreadElement; }))
        {
            auto result = mlirGenAtomicsOnArray(location, callExpression,
                MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name), genContext);
            if (result.failed() || result.value)
            {
                return result;
            }
        }

        // `Float64Array.from({ length: n }, (_, i) => i / n)`, `Uint8Array.from(new Set(bytes))`: the default library's `from`
        // of a typed array takes an array ("can't find type by name: U"): it is given `Array.from` of any other source, and
        // of the same function
        if (callExpr == SyntaxKind::PropertyAccessExpression
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "from"
            && StringRef(MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>())).ends_with("Array")
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) != "Array"
            && (callExpression->arguments.size() == 1 || callExpression->arguments.size() == 2)
            && llvm::none_of(callExpression->arguments, [](auto arg) { return arg == SyntaxKind::SpreadElement; }))
        {
            auto classType = dyn_cast_or_null<mlir_ts::ClassType>(evaluate(callExpr.as<PropertyAccessExpression>()->expression, genContext));
            auto className = classType ? classType.getName().getValue() : StringRef();
            if (className.starts_with("TypedArray<") || className.starts_with("ConvertingTypedArray<"))
            {
                auto sourceType = evaluate(callExpression->arguments.front(), genContext);
                if (sourceType && !isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(sourceType))
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto placed = [&](Expression call) {
                        call->pos = callExpression->pos;
                        call->_end = callExpression->_end;
                        return call;
                    };
                    NodeArray<Expression> items;
                    items.push_back(placed(nf.createCallExpression(
                        nf.createPropertyAccessExpression(nf.createIdentifier(S("Array")), nf.createIdentifier(S("from"))), undefined,
                        callExpression->arguments)));
                    return mlirGen(placed(nf.createCallExpression(callExpr, callExpression->typeArguments, items)).as<CallExpression>(),
                                   genContext);
                }
            }
        }

        // `Array.from(x, f)` is `Array.from(x).map(f)`: map's parameters give f's their types (the default library's
        // from takes one argument, and an arrow given to it untyped was "can't find type by name: TGenParam_x").
        // `Array.from({ length: n })` is n elements, each undefined: an object of a length and no iterator is no
        // iterable to spread (it gave `[ 3 ]`, the values of its fields), so `Array.from({ length: 3 }, (_, i) => i)`
        // is [0, 1, 2]. An array-like object with elements of its own (`{ length: 2, 0: "a" }`) is refused.
        if (callExpr == SyntaxKind::PropertyAccessExpression
            && callExpr.as<PropertyAccessExpression>()->expression == SyntaxKind::Identifier
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->expression.as<Identifier>()) == "Array"
            && MLIRHelper::getName(callExpr.as<PropertyAccessExpression>()->name) == "from"
            && (callExpression->arguments.size() == 1 || callExpression->arguments.size() == 2)
            && callExpression->arguments.front() != SyntaxKind::SpreadElement
            && (callExpression->arguments.size() == 1 || callExpression->arguments.back() != SyntaxKind::SpreadElement))
        {
            Expression source = callExpression->arguments.front();
            auto sourceType = evaluate(source, genContext);
            auto lengthOnly = false;
            if (sourceType)
            {
                auto storageType = mth.wideStorageType(mth.stripLiteralType(sourceType));
                if (auto objectType = dyn_cast<mlir_ts::ObjectType>(storageType))
                {
                    storageType = objectType.getStorageType();
                }

                auto isObject = isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::InterfaceType>(storageType);
                if (isObject && evaluateProperty(source, LENGTH_FIELD_NAME, genContext)
                    && !evaluateProperty(source, SYMBOL_ITERATOR, genContext))
                {
                    auto fieldCount = isa<mlir_ts::TupleType>(storageType)
                        ? mlir::cast<mlir_ts::TupleType>(storageType).getFields().size()
                        : isa<mlir_ts::ConstTupleType>(storageType)
                            ? mlir::cast<mlir_ts::ConstTupleType>(storageType).getFields().size()
                            : (size_t)2;
                    if (fieldCount != 1)
                    {
                        emitError(location) << TSLANG_CODE(20479) << "Array.from of an array-like object is supported for { length: n } only "
                                               "(its elements, each undefined): give it an array or another iterable";
                        return mlir::failure();
                    }

                    lengthOnly = true;
                }
            }

            // `Array.from(a)` of an `any`: `[...a]`, of whatever it holds (#2389)
            if (!lengthOnly && isa_and_nonnull<mlir_ts::AnyType>(sourceType) && canIterateAny(location, genContext))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> spreadItems;
                spreadItems.push_back(nf.createSpreadElement(source));
                auto arrayLiteral = nf.createArrayLiteralExpression(spreadItems, false);
                arrayLiteral->pos = source->pos;
                arrayLiteral->_end = source->_end;
                if (callExpression->arguments.size() == 1 && callExpression->typeArguments.size() == 0)
                {
                    return mlirGen(arrayLiteral.as<Expression>(), genContext);
                }

                source = arrayLiteral;
            }

            if (lengthOnly || callExpression->arguments.size() == 2)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                Expression fromCall;
                if (lengthOnly)
                {
                    if (!ensureSourceHelper(location, "array_of_length",
                            "function __array_of_length<TArrayOfLength>(__n: TArrayOfLength): any[] {\n"
                            "    const __items: any[] = [];\n"
                            "    for (let __i = 0; __i < __n; __i++) __items.push(undefined);\n"
                            "    return __items;\n"
                            "}\n",
                            genContext))
                    {
                        return mlir::failure();
                    }

                    NodeArray<Expression> lengthArguments;
                    lengthArguments.push_back(nf.createPropertyAccessExpression(source, nf.createIdentifier(S(LENGTH_FIELD_NAME))));
                    fromCall = nf.createCallExpression(nf.createIdentifier(S(".array_of_length")), undefined, lengthArguments);
                }
                else
                {
                    NodeArray<Expression> fromArguments;
                    fromArguments.push_back(source);
                    fromCall = nf.createCallExpression(callExpr, callExpression->typeArguments, fromArguments);
                }

                if (callExpression->arguments.size() == 2)
                {
                    NodeArray<Expression> mapArguments;
                    mapArguments.push_back(callExpression->arguments.back());
                    fromCall = nf.createCallExpression(
                        nf.createPropertyAccessExpression(fromCall, nf.createIdentifier(S("map"))), undefined, mapArguments);
                }

                fromCall->pos = callExpression->pos;
                fromCall->_end = callExpression->_end;
                return mlirGen(fromCall.as<CallExpression>(), genContext);
            }
        }

        // the language's own `Symbol`, not one the program or a library declares (TSLANG_ISSUES 38)
        // A `const` given it (`const S = Symbol; S("x")`) is it too (TSLANG 233): a symbol is still made at compile time.
        auto isBuiltinSymbol = [&](Expression expression) {
            if (expression != SyntaxKind::Identifier)
            {
                return false;
            }

            auto calleeName = MLIRHelper::getName(expression.as<Identifier>());
            auto isSymbolName = calleeName == "Symbol";
            if (StringRef(calleeName).starts_with("."))
            {
                // a name of the compiler's own helpers, some of them known below only: looked up, each was an error in
                // front of the program's own (#2795)
                return false;
            }

            if (!isSymbolName)
            {
                // only a callee of the type `symbol` (not a symbol's literal), told by its type before any code is made
                auto calleeType = evaluate(expression, genContext);
                if (!calleeType || !isa<mlir_ts::SymbolType>(calleeType))
                {
                    return false;
                }
            }

            auto resolved = resolveIdentifier(location, calleeName, genContext);
            if (!resolved)
            {
                return isSymbolName;
            }

            auto symbolRefOp = resolved.getDefiningOp<mlir_ts::SymbolRefOp>();
            if (!symbolRefOp || !isa<mlir_ts::SymbolType>(resolved.getType())
                || (!isSymbolName && symbolRefOp.getIdentifier() != "Symbol"))
            {
                return false;
            }

            // the reference the lookup made: the call is made of a constant instead (a `const`'s is the one its
            // initializer made, which the `const` still holds)
            if (isSymbolName && symbolRefOp->use_empty())
            {
                symbolRefOp->erase();
            }

            return true;
        };

        // `Symbol("d")`
        if (isBuiltinSymbol(callExpr))
        {
            return mlirGenSymbolCall(location, callExpression, false, genContext);
        }

        // `__any_call_adapter(box)` of `__any_invoke` (mlirGenAnyCall): the adapter of the function the box holds
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == ".any_call_adapter"
            && callExpression->arguments.size() == 1)
        {
            auto box = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(box)
            CAST_A(boxValue, location, getAnyType(), V(box), genContext);
            return V(builder.create<mlir_ts::AnyCallAdapterOp>(location, getOpaqueType(), boxValue));
        }

        // `__any_keys_adapter(box)` of `__any_key` (mlirGenAnyKey): the keys adapter of the type of the value the box holds
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == ".any_keys_adapter"
            && callExpression->arguments.size() == 1)
        {
            auto box = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(box)
            CAST_A(boxValue, location, getAnyType(), V(box), genContext);
            return V(builder.create<mlir_ts::AnyKeysAdapterOp>(location, getOpaqueType(), boxValue));
        }

        // `__actual_class_keys(o)` of a class's keys adapter (makeAnyKeysAdapter): the keys adapter of the
        // class `o` actually is, or null when that is the adapter asking
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == ".actual_class_keys"
            && callExpression->arguments.size() == 1)
        {
            auto object = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(object)
            return V(builder.create<mlir_ts::ActualClassKeysOp>(location, getOpaqueType(), V(object)));
        }

        // `__class_number(o)` of the `any` to number helper (castPrimitiveTypeFromAny): the function that gives the number
        // of an object of the class `o` actually is, or null
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == ".class_number"
            && callExpression->arguments.size() == 1)
        {
            auto object = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(object)
            return V(builder.create<mlir_ts::ActualClassNumberOp>(location, getOpaqueType(), V(object)));
        }

        // `__is_number_tag(t)` of a helper, t a `typeof`: whether it is of a number of any kind. (`typeof x == "number"` is
        // that in a program; in a helper it is the name "number" alone: typeOfCompareByKind)
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == ".is_number_tag"
            && callExpression->arguments.size() == 1)
        {
            auto tag = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(tag)
            CAST_A(tagValue, location, getStringType(), V(tag), genContext);
            return isTagOfName(location, tagValue, "number");
        }

        // `__interface_object_box(o)` of an interface's keys adapter (makeAnyKeysAdapter): the object it holds, as `any`
        if (callExpr == SyntaxKind::Identifier && MLIRHelper::getName(callExpr.as<Identifier>()) == ".interface_object_box"
            && callExpression->arguments.size() == 1)
        {
            auto object = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(object)
            return V(builder.create<mlir_ts::InterfaceObjectBoxOp>(location, getAnyType(), V(object)));
        }

        // `Shared.count(s)` (own spec 23.1), unless the program declares its own `Shared`, which
        // wins as it does in type position and in `new`.
        if (callExpr == SyntaxKind::PropertyAccessExpression)
        {
            auto access = callExpr.as<PropertyAccessExpression>();

            // `Symbol.for("d")`
            if (MLIRHelper::getName(access->name) == "for" && isBuiltinSymbol(access->expression.as<Expression>()))
            {
                return mlirGenSymbolCall(location, callExpression, true, genContext);
            }

            if (access->expression == SyntaxKind::Identifier
                && MLIRHelper::getName(access->expression.as<Identifier>()) == "Shared"
                && MLIRHelper::getName(access->name) == "count"
                && !resolveIdentifier(location, "Shared", genContext))
            {
                return mlirGenSharedCount(location, callExpression, genContext);
            }

            // `w.deref()`, `w?.deref()` of a WeakRef (own spec 84)
            if (MLIRHelper::getName(access->name) == "deref" && callExpression->arguments.size() == 0)
            {
                auto objectType = evaluate(access->expression.as<Expression>(), genContext);
                if (objectType && mth.isWeakRefType(objectType))
                {
                    return mlirGenWeakRefDeref(location, access, genContext);
                }
            }

            // `s.toString()` of a symbol: a member of a symbol value was read as the well-known symbol of that name
            if (MLIRHelper::getName(access->name) == "toString" && callExpression->arguments.size() == 0)
            {
                auto objectType = evaluate(access->expression.as<Expression>(), genContext);
                if (objectType && isa<mlir_ts::SymbolType>(mth.stripLiteralType(objectType)))
                {
                    auto symbolValue = mlirGen(access->expression.as<Expression>(), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(symbolValue)
                    return mlirGenSymbolMember(location, V(symbolValue), "toString", genContext);
                }

                // `n.toString()` of a number or an integer, in base 10: the text `"" + n` makes, by the same code. It
                // was a call of the library's `__Number.toString(radix?)`, for an integer after a conversion to a
                // number, and twice the time (#2563)
                auto numericType = objectType ? mth.stripLiteralType(objectType) : objectType;
                if (numericType && (isa<mlir_ts::NumberType>(numericType) || isa<mlir::IntegerType>(numericType)))
                {
                    auto numericValue = mlirGen(access->expression.as<Expression>(), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(numericValue)
                    return cast(location, getStringType(), V(numericValue), genContext);
                }
            }

            // `Number.isNaN(x)` / `Number.isFinite(x)` of an `any` or `unknown`: false for what is not a number, as in
            // JavaScript; it was converted to one first (`Number.isNaN("x")` was true, #1822)
            if (access->expression == SyntaxKind::Identifier
                && MLIRHelper::getName(access->expression.as<Identifier>()) == "Number"
                && callExpression->arguments.size() == 1)
            {
                auto method = MLIRHelper::getName(access->name);
                auto argument = callExpression->arguments[0];
                auto argumentType = (method == "isNaN" || method == "isFinite") ? evaluate(argument, genContext) : mlir::Type();
                // made here: whether the value is a number of any type (#1553's `typeof x === "number"`), then `n != n` for
                // isNaN, `n - n == 0` for isFinite. A helper's generic box is no value -mm=own passes on (it was converted,
                // `Number.isNaN("x")` true, #2082), and a helper's `typeof` is the box's own: an `any` holding 5 was no number
                if (argumentType && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(argumentType))
                {
                    auto argumentResult = mlirGen(argument, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(argumentResult)
                    // (an `unknown` as it is: cast to an `any`, it took a second reference)
                    auto box = V(argumentResult);

                    TypeOfOpHelper toh(builder);
                    auto typeOfValue = toh.typeOfLogic(location, box, box.getType(), compileOptions, /*asksNull*/ false);
                    auto isNumber = isTagOfName(location, typeOfValue, "number");
                    CAST_A(condition, location, getBooleanType(), isNumber, genContext);

                    auto ifOp = builder.create<mlir_ts::IfOp>(location, getBooleanType(), condition, true);
                    builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                    CAST_A(number, location, getNumberType(), box, genContext);
                    mlir::Value answer;
                    if (method == "isNaN")
                    {
                        auto notSelf = mlirGenBinaryValues(location, SyntaxKind::ExclamationEqualsToken, number, number, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(notSelf)
                        answer = V(notSelf);
                    }
                    else
                    {
                        auto difference = mlirGenBinaryValues(location, SyntaxKind::MinusToken, number, number, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(difference)
                        auto zero = builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(0.0));
                        auto isZero = mlirGenBinaryValues(location, SyntaxKind::EqualsEqualsToken, V(difference), zero, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(isZero)
                        answer = V(isZero);
                    }

                    CAST_A(answerBoolean, location, getBooleanType(), answer, genContext);
                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{answerBoolean});

                    builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                    auto falseValue = builder.create<mlir_ts::ConstantOp>(location, getBooleanType(), builder.getBoolAttr(false));
                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{falseValue});

                    builder.setInsertionPointAfter(ifOp);
                    return V(ifOp.getResult(0));
                }
            }

            // `Object.keys(o)`, `Object.freeze(o)`, ... unless the program declares its own `Object` value
            if (access->expression == SyntaxKind::Identifier
                && MLIRHelper::getName(access->expression.as<Identifier>()) == "Object")
            {
                auto method = MLIRHelper::getName(access->name);
                auto count = callExpression->arguments.size();
                if (((method == "keys" || method == "values" || method == "entries" || method == "getOwnPropertyNames"
                      || method == "freeze" || method == "seal" || method == "preventExtensions" || method == "isExtensible"
                      || method == "isSealed" || method == "isFrozen" || method == "fromEntries")
                     && count == 1)
                    || (method == "hasOwn" && count == 2) || (method == "assign" && count >= 1)
                    || (method == "is" && count == 2) || (method == "create" && count >= 1)
                    || (method == "groupBy" && count == 2)
                    || (method == "defineProperty" && count == 3))
                {
                    auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
                    auto declared = resolveIdentifier(location, "Object", genContext);
                    if (genContext.postponedMessages)
                    {
                        rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
                    }

                    if (!declared)
                    {
                        return mlirGenObjectBuiltin(location, method, callExpression->arguments, genContext);
                    }
                }

                // what needs a prototype, or property descriptors and symbol keys kept apart, which an object here
                // has not got (TSLANG 233, user ruling: a clear error) - it was "'Object' is a type here, not a value"
                auto isPrototypeMethod = method == "setPrototypeOf" || method == "getPrototypeOf";
                auto isDescriptorMethod = method == "getOwnPropertyDescriptors" || method == "getOwnPropertyDescriptor"
                                          || method == "getOwnPropertySymbols";
                if (isPrototypeMethod || isDescriptorMethod)
                {
                    auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
                    auto declared = resolveIdentifier(location, "Object", genContext);
                    if (genContext.postponedMessages)
                    {
                        rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
                    }

                    // `Object.setPrototypeOf(this, E.prototype)` in E's constructor, `new.target.prototype`: what older
                    // JavaScript needs of a subclass of Error. The object is one of its class here: nothing to do (#2369)
                    if (!declared && method == "setPrototypeOf" && isOwnPrototype(callExpression->arguments, genContext))
                    {
                        return mlirGen(callExpression->arguments[0], genContext);
                    }

                    if (!declared)
                    {
                        if (isPrototypeMethod)
                        {
                            emitError(location) << TSLANG_CODE(20480) << "'Object." << method << "' is not supported: an object has no prototype "
                                                << "here. Its class or its literal decides what it has";
                        }
                        else
                        {
                            emitError(location) << TSLANG_CODE(20481) << "'Object." << method << "' is not supported: an object here keeps no "
                                                << "property descriptors, and its symbol keys are fields as its other keys "
                                                << "are. Read the fields (Object.keys, Object.entries)";
                        }

                        return mlir::failure();
                    }
                }
            }

            // `Shared.share(v)`: v, and every block it reaches, may be used by other threads
            if (access->expression == SyntaxKind::Identifier
                && MLIRHelper::getName(access->expression.as<Identifier>()) == "Shared"
                && MLIRHelper::getName(access->name) == "share"
                && !resolveIdentifier(location, "Shared", genContext))
            {
                return mlirGenSharedShare(location, callExpression, genContext);
            }
        }

        // a function called where it is made (`(function () { return f; })()`): the type the call's value is given
        // (`const g: (v: any) => string = ...`) is not the function's - it typed the function as one returning a
        // string ("invalid cast from (p0: string) => string to string")
        auto immediateCallee = callExpr;
        while (immediateCallee == SyntaxKind::ParenthesizedExpression)
        {
            immediateCallee = immediateCallee.as<ParenthesizedExpression>()->expression;
        }

        GenContext calleeGenContext(genContext);
        if (immediateCallee == SyntaxKind::FunctionExpression || immediateCallee == SyntaxKind::ArrowFunction)
        {
            calleeGenContext.clearReceiverTypes();
            if (auto givenType = functionTypeOfGivenArguments(immediateCallee, callExpression->arguments, genContext))
            {
                calleeGenContext.receiverFuncType = givenType;
                calleeGenContext.receiverType = givenType;
            }
        }

        // ...nor is it print's, called (`p.then(v => print("a", v))`): the callback's type the arrow's body was made
        // with made `print` a function of its one parameter (printFunctionAsCallback): "Expected 1 arguments" (#2074)
        if (printFunctionAsCallback(immediateCallee, mlir::Type(getAnyType()), genContext))
        {
            calleeGenContext.clearReceiverTypes();
        }

        auto result = mlirGen(callExpr, calleeGenContext);
        // in case of detecting value for recursive calls we need to ignore failed calls
        // last condition we need to reduce posobilities to ignore legitimate failure
        // TODO: register dummy function declaration at the begginnning of detecting function output
        if (result.failed_or_no_value() && genContext.allowPartialResolve &&
            (callExpr == SyntaxKind::Identifier || callExpr == SyntaxKind::PropertyAccessExpression))
        {
            // The callee is not resolvable yet, but the arguments still have to be walked - this
            // is the same gap section 9.55 closed on `new`, in the other place a discovery pass
            // gives up early. Discovery is where a lambda's captures are found, so an expression
            // it never visits contributes none: `this.testRay({ start: pos, dir: livec }, scene)`
            // inside a closure, with `scene` read nowhere else in it, left `scene` uncaptured and
            // the real pass then read the enclosing function's own value from inside the lambda -
            // "'ts.Load' op using value defined outside the region".
            //
            // Errors are ignored for the same reason they are ignored there: the callee failing is
            // this branch's own premise, so its arguments can fail with it, and discovery is
            // best-effort by construction.
            for (auto argument : callExpression->arguments)
            {
                mlirGen(argument, genContext);
            }

            if (genContext.passResult && callExpr == SyntaxKind::Identifier)
            {
                genContext.passResult->hasUnresolvedCall = true;
            }

            // we need to return success to continue code traversing
            return V(builder.create<mlir_ts::UndefOp>(location, builder.getNoneType()));
        }

        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto funcResult = V(result);

        LLVM_DEBUG(llvm::dbgs() << "\n!! evaluate function: " << funcResult << "\n";);

        // `o.name(args)` of `A | B`: the method of the class `o` holds
        if (auto found = unionMethodAccesses.find(funcResult); found != unionMethodAccesses.end())
        {
            auto [unionValue, name] = found->second;
            unionMethodAccesses.erase(found);

            // the value recorded, not another one made since where an erased one was: it reads the
            // method through the union's first member
            std::function<bool(mlir::Value, int)> readsThrough = [&](mlir::Value value, int depth) {
                auto *op = value.getDefiningOp();
                if (!op || depth > 4)
                {
                    return false;
                }

                if (isa<mlir_ts::GetValueFromUnionOp, mlir_ts::CastOp>(op) && op->getOperand(0) == unionValue)
                {
                    return true;
                }

                return llvm::any_of(op->getOperands(), [&](mlir::Value operand) { return readsThrough(operand, depth + 1); });
            };

            if (readsThrough(funcResult, 0))
            {
                return mlirGenUnionMethodCall(location, funcResult, unionValue, name, callExpression, genContext);
            }
        }

        // ...of `{ name: () => string } | { name: () => number }`: the function of the shape `o` holds, called as itself
        // instead of through an adapter made for the call
        if (auto found = unionFunctionReads.find(funcResult); found != unionFunctionReads.end())
        {
            auto [unionValue, name] = found->second;
            unionFunctionReads.erase(found);
            auto readOf = unionValue;
            // (the value recorded, not another one made since where an erased one was)
            if (auto ifOp = funcResult.getDefiningOp<mlir_ts::IfOp>(); ifOp && ifOp->use_empty()
                && ifOp->walk([&](mlir_ts::GetValueFromUnionOp member) {
                       return member.getOperand() == readOf ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
                   }).wasInterrupted()
                && llvm::none_of(callExpression->arguments, [](auto argument) { return argument == SyntaxKind::SpreadElement; }))
            {
                ifOp->erase();
                return mlirGenUnionFieldRead(location, unionValue, name, genContext, callExpression);
            }
        }

        // `(() => void) | null` has no tag: it is the function's own value (isUnionTypeNeedsTag), as
        // `C | null` is the class's pointer, and is called as that function - a field `this.f` read
        // again after `if (this.f)` is the union still
        if (auto funcUnionType = dyn_cast<mlir_ts::UnionType>(funcResult.getType()))
        {
            mlir::Type baseType;
            if (!mth.isUnionTypeNeedsTag(location, funcUnionType, baseType) && baseType && mth.isAnyFunctionType(baseType))
            {
                funcResult = builder.create<mlir_ts::GetValueFromUnionOp>(location, baseType, funcResult);
            }
        }

        // a value of an interface or object type with a call signature (`interface I { (n: number): string;
        // x: number }`) is called through it: the signature is its member `.call`
        if (isa<mlir_ts::InterfaceType, mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(funcResult.getType()))
        {
            auto callName = MLIRHelper::TupleFieldName(CALL_FIELD_NAME, builder.getContext());
            if (mth.getFieldTypeByFieldName(funcResult.getType(), callName))
            {
                auto callMember = mlirGenPropertyAccessExpression(location, funcResult, callName, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(callMember)
                funcResult = V(callMember);
            }
        }

        auto funcType = funcResult.getType();
        if (!mth.isAnyFunctionType(funcType)
            && !mth.isBuiltinFunctionType(funcResult)
            // TODO: do I need to use ConstructFunction instead?
            // to support constructor calls
            && !isa<mlir_ts::ClassType>(funcType)
            // to support super.constructor calls
            && !isa<mlir_ts::ClassStorageType>(funcType))
        {      
            LLVM_DEBUG(llvm::dbgs() << "\n!! function type: " << funcType << "\n";);
            if (isa<mlir_ts::AnyType>(funcType))
            {
                // through the adapter its function was boxed with (user ruling 11-18); not under -mm=own yet
                if (compileOptions.memoryModel == MemoryModelOwn)
                {
                    emitError(location) << TSLANG_CODE(20482) << "a value of type 'any' can't be called under -mm=own: give it a function type";
                    return mlir::failure();
                }

                // `o.f?.(x)` of an `o: any`: undefined where there is no f (#2798)
                if (callExpression->questionDotToken)
                {
                    auto isMissing = mlirGenBinaryValues(location, SyntaxKind::EqualsEqualsToken, funcResult,
                                                         builder.create<mlir_ts::NullOp>(location, getNullType()), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(isMissing)
                    return conditionalValue(location, V(isMissing),
                        [&]() -> ValueOrLogicalResult {
                            return cast(location, getAnyType(), builder.create<mlir_ts::UndefOp>(location, getUndefinedType()), genContext);
                        },
                        [&](mlir::Type) -> ValueOrLogicalResult { return mlirGenAnyCall(location, funcResult, callExpression, genContext); });
                }

                return mlirGenAnyCall(location, funcResult, callExpression, genContext);
            }

            if (auto byKey = mlirGenCallByLiteralKey(location, callExpression, funcType, genContext))
            {
                return *byKey;
            }

            emitError(location) << TSLANG_CODE(20483) << "not a function to call: a value of type '" << to_print(funcType) << "'";
            return mlir::failure();
        }

        // `f<number>(() => undefined)`: with every type argument given, specialise first, so that an
        // argument meets the parameter types it is passed as (`() => number`), not `() => T` - an
        // arrow takes its return type from the parameter it is given to
        // (a method too: `p.once<string>({ f: g }, "a")` made the literal with no types and was refused, #2728)
        // (every type of it is looked at: isGenericType ends at one met before, as a method of `Box<number>` has with a
        // `number` in front of its V)
        auto hasTypeParameters = false;
        if (callExpression->typeArguments.size() > 0)
        {
            mth.forEachTypesAll(funcType, [&](mlir::Type type) {
                hasTypeParameters |= type && isa<mlir_ts::NamedGenericType>(type);
                return !hasTypeParameters;
            });
        }

        if (hasTypeParameters)
        {
            StringRef genericName;
            if (auto genericOp = funcResult.getDefiningOp(); genericOp && genericOp->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME))
            {
                if (auto symbolOp = dyn_cast<mlir_ts::SymbolRefOp>(genericOp))
                {
                    genericName = symbolOp.getIdentifier();
                }
                else if (auto thisSymbolOp = dyn_cast<mlir_ts::ThisSymbolRefOp>(genericOp))
                {
                    genericName = thisSymbolOp.getIdentifier();
                }
            }

            if (!genericName.empty())
            {
                auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(genericName);
                // a type argument that is itself not known yet (`__is<V, T>(...)` in a generic body
                // being discovered) leaves it to the call, as before
                auto allTypeArgumentsKnown = llvm::all_of(callExpression->typeArguments, [&](TypeNode typeArgument) {
                    auto type = getType(typeArgument, genContext);
                    return type && !mth.isGenericType(type);
                });
                if (functionGenericTypeInfo
                    && functionGenericTypeInfo->typeParams.size() == callExpression->typeArguments.size()
                    && allTypeArgumentsKnown
                    && genContext.postponedMessages)
                {
                    // it is only a head start: what fails here fails the same way in the call below,
                    // which reports it
                    auto savedErrorMessagesCount = genContext.postponedMessages->size();
                    // the operands of a call this one is an argument of are not this call's
                    GenContext specGenContext(genContext);
                    specGenContext.callOperands = {};
                    SmallVector<mlir::Value, 4> emptyOperands;
                    auto specialized = mlirGenSpecialized(location, funcResult, callExpression->typeArguments, emptyOperands, specGenContext);
                    if (mlir::succeeded(specialized.result) && V(specialized))
                    {
                        funcResult = V(specialized);
                        funcType = funcResult.getType();
                    }
                    else
                    {
                        rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
                    }
                }
            }
        }

        // `f(t)` of a tuple and a `readonly T[]` parameter: `f([...t])`
        if (writtenArguments.size() > 0)
        {
            if (auto parameters = readonlyArrayParametersOfCallee(funcResult, callExpression->expression))
            {
                if (auto arrays = tuplesAsReadonlyArrays(*parameters, callExpression->arguments, genContext))
                {
                    givenArguments = *arrays;
                    callExpression->arguments = *arrays;
                }
            }
        }

        // so if method is generic and you need to infer types you can cast to generic types
        auto noReceiverTypesForGenericCall =
            mth.isGenericType(funcResult.getType()) 
            && callExpression->typeArguments.size() == 0;

        if (auto spreadResult = mlirGenArrayInsertWithSpread(location, funcResult, callExpression->arguments, genContext))
        {
            return *spreadResult;
        }

        SmallVector<mlir::Value, 4> operands;
        auto offsetArgs = isa<mlir_ts::BoundFunctionType>(funcType) || isa<mlir_ts::ExtensionFunctionType>(funcType) ? 1 : 0;
        // a @cpp method returning a record: the arguments follow its hidden result pointer
        if (cppVTableHiddenReturnType(funcResult))
        {
            offsetArgs = 2;
        }

        // `super(...)`: the callee is the base class, and the arguments are its constructor's. Without
        // the constructor's parameters a spread had no count to fill and passed nothing: `super(a, ...r)`
        // gave the base an empty rest parameter.
        auto operandsFuncType = funcResult.getType();
        if (auto classStorageType = dyn_cast<mlir_ts::ClassStorageType>(funcType))
        {
            for (auto classInfo = getClassInfoByFullName(classStorageType.getName().getValue()); classInfo;
                 classInfo = classInfo->baseClasses.empty() ? ClassInfo::TypePtr() : classInfo->baseClasses.front())
            {
                auto index = classInfo->getMethodIndex(CONSTRUCTOR_NAME);
                if (index >= 0)
                {
                    operandsFuncType = classInfo->methods[index].funcType;
                    // after `this`
                    offsetArgs = 1;
                    break;
                }
            }
        }

        SmallVector<mlir::Type> argumentReceivers;
        SmallVector<mlir::Type> constraintReceivers;
        SmallVector<size_t> mappedArguments;
        if (noReceiverTypesForGenericCall)
        {
            // (an object literal finds the call it is given to from it: collectFieldsNumberAtUse)
            for (auto argument : callExpression->arguments)
            {
                if (argument == SyntaxKind::ObjectLiteralExpression)
                {
                    argument->parent = callExpression;
                    // (and the literals in it)
                    std::function<void(ObjectLiteralExpression)> setParents = [&](ObjectLiteralExpression literal) {
                        for (auto property : literal->properties)
                        {
                            property->parent = literal;
                            if (property == SyntaxKind::PropertyAssignment
                                && property.as<PropertyAssignment>()->initializer == SyntaxKind::ObjectLiteralExpression)
                            {
                                auto inner = property.as<PropertyAssignment>()->initializer;
                                inner->parent = property;
                                setParents(inner.as<ObjectLiteralExpression>());
                            }
                        }
                    };
                    setParents(argument.as<ObjectLiteralExpression>());
                }
            }

            if (auto info = genericFunctionOf(funcResult); info && info->functionDeclaration)
            {
                noteTupleLiteralsGiven(info->functionDeclaration->parameters, callExpression->arguments);
            }

            constraintArgumentReceivers(funcResult, callExpression->arguments, constraintReceivers, genContext);
            inferObjectLiteralArgumentReceivers(location, funcResult, callExpression->arguments, argumentReceivers,
                                                constraintReceivers, genContext);
            functionArgumentsTypeLiterals(funcResult, callExpression->arguments, argumentReceivers, genContext);
            plainParameterReceivers(funcResult, callExpression->arguments, argumentReceivers, genContext);
            // (a parameter whose type a type parameter is inferred from takes any field)
            for (auto [index, argument] : enumerate(callExpression->arguments))
            {
                mlir::Type plainType;
                auto isMapped = false;
                constraintOfGenericParameter(funcResult, index, genContext, callExpression->arguments, &plainType, &isMapped);
                EXIT_IF_FAILED(checkKnownFields(argument, plainType, genContext))
                if (isMapped)
                {
                    mappedArguments.push_back(index);
                }
            }
        }

        // `fs.push(() => i)`, `fs.unshift(...)` of a `(() => number)[]`: a function written as the item takes its
        // types from the array's element, as one assigned to an element does. Made on its own, it returned the
        // `s32` of its integer, and was refused as `() => s32` (TSLANG 174)
        if (auto thisSymbolRefOp = funcResult.getDefiningOp<mlir_ts::ThisSymbolRefOp>();
            thisSymbolRefOp && mth.isBuiltinFunctionType(funcResult) && argumentReceivers.empty())
        {
            auto calleeName = thisSymbolRefOp->getAttrOfType<mlir::FlatSymbolRefAttr>(StringRef(IDENTIFIER_ATTR_NAME));
            auto arrayType = dyn_cast<mlir_ts::ArrayType>(thisSymbolRefOp.getThisVal().getType());
            // ...and an array literal pushed into an array of tuples (`r.push([k, d[k]])` of a `[string, number][]`) is
            // that tuple, as tsc types it: made on its own, elements of different types are an array of their union
            // (an object type as its tuple: object-literal references)
            // (so is one pushed into the J[] of `type J = string | number | J[]`, #1616: on its own it is an array of what is
            // written in it, which is no J)
            auto elementIsTuple = arrayType
                && (isa<mlir_ts::TupleType>(objectTypesAsTuples(mth.stripOptionalType(arrayType.getElementType())))
                    || isa<mlir_ts::RecursiveAliasType>(arrayType.getStoredElement()));
            // ...and an object literal pushed into an array of an interface (`todos.push({ id: 1, title: "a" })` of a
            // `Todo[]`) is made as one given to the interface: with a place for each optional field it leaves out, which
            // `t.done ??= false` writes later (#1799), and its fields of the interface's types
            auto elementIsInterface = arrayType
                && isa<mlir_ts::InterfaceType>(mth.stripOptionalType(arrayType.getElementType()));
            // ...and one pushed into an array of a union of shapes (`out.push({ t: "a", v: s! })` of a `({ t: "a"; v: string } | ...)[]`):
            // the member its literal fields name ("can't be stored in")
            auto elementIsShapes = arrayType && isUnionOfShapes(arrayType.getElementType());
            if (calleeName && arrayType
                && (mth.isAnyFunctionType(arrayType.getElementType()) || elementIsTuple || elementIsInterface || elementIsShapes)
                && (calleeName.getValue() == "__array_push" || calleeName.getValue() == "__array_unshift" ||
                    ((elementIsTuple || elementIsInterface || elementIsShapes) && calleeName.getValue() == "__array_splice")))
            {
                // (`splice(start, deleteCount, ...items)`: the items after its two numbers)
                auto skip = calleeName.getValue() == "__array_splice" ? 2 : 0;
                for (auto argument : callExpression->arguments)
                {
                    if (skip > 0)
                    {
                        skip--;
                        argumentReceivers.push_back(mlir::Type());
                        continue;
                    }

                    // ...and an object literal pushed into an array of its shape (`ps.push({ x: i, bump() {...} })` of a
                    // `{ x: number, bump(): void }[]`) is made as that shape: made on its own, its `x` was the s32 of
                    // `i`, and its method went on reading and writing an s32 in the element's number (TSLANG 268)
                    // (so is one chosen: `ps.push(c ? { x: i, n: 1 } : { x: i })`. Each made on its own, the two were of
                    // different layouts, and one was read as the other, #2900)
                    auto takesElementType = yieldsExpression(argument, [&](Expression yielded) {
                        return elementIsInterface ? yielded == SyntaxKind::ObjectLiteralExpression
                            : elementIsTuple || elementIsShapes
                            ? yielded == SyntaxKind::ArrayLiteralExpression || yielded == SyntaxKind::ObjectLiteralExpression
                            : yielded == SyntaxKind::ArrowFunction || yielded == SyntaxKind::FunctionExpression;
                    });
                    argumentReceivers.push_back(takesElementType ? arrayType.getElementType() : mlir::Type());
                }
            }
        }

        // `xs.reduce<[number[], number[]]>(f, [[], []])`: the written result type is the accumulator's, so the initial
        // value is made as it and the callback as `(acc: R, x: T) => R`. Made on its own, `[[], []]` was an `any[][]`, the
        // reduce made for that, and the result read as the tuple - a crash (#1832)
        if (auto thisSymbolRefOp = funcResult.getDefiningOp<mlir_ts::ThisSymbolRefOp>();
            thisSymbolRefOp && mth.isBuiltinFunctionType(funcResult) && argumentReceivers.empty()
            && callExpression->typeArguments.size() == 1 && callExpression->arguments.size() == 2)
        {
            auto calleeName = thisSymbolRefOp->getAttrOfType<mlir::FlatSymbolRefAttr>(StringRef(IDENTIFIER_ATTR_NAME));
            auto arrayType = dyn_cast<mlir_ts::ArrayType>(thisSymbolRefOp.getThisVal().getType());
            if (calleeName && arrayType && calleeName.getValue() == "__array_reduce")
            {
                if (auto resultType = getType(callExpression->typeArguments[0], genContext); resultType && !mth.isNoneType(resultType))
                {
                    argumentReceivers.push_back(getFunctionType({resultType, arrayType.getElementType()}, {resultType}, false));
                    argumentReceivers.push_back(resultType);
                }
            }
        }

        GenContext operandsGenContext(genContext);
        operandsGenContext.inspectArguments = isConsoleOutput;
        std::optional<GenContext> callGenContext;
        if (auto callbackResult = mapCallbackResult(funcResult, callExpression->typeArguments, callExpression->arguments, genContext))
        {
            operandsGenContext.callbackResultType = callbackResult;
            operandsGenContext.callbackResultFor = callExpression->arguments[0].as<FunctionLikeDeclarationBase>().operator->();
            // (the callback may be made by the call: a generic one's parameters are known there)
            callGenContext.emplace(operandsGenContext);
            callGenContext->inspectArguments = genContext.inspectArguments;
        }

        if (mlir::failed(checkGivenToIntegerInstance(location, funcResult, funcResult.getType(), callExpression->arguments, genContext)))
        {
            return mlir::failure();
        }

        if (mlir::failed(mlirGenOperands(callExpression->arguments, operands, operandsFuncType, operandsGenContext, offsetArgs,
                                         noReceiverTypesForGenericCall, argumentReceivers, constraintReceivers)))
        {
            return mlir::failure();
        }

        auto outerLiteralsGivenToMapped = std::move(literalsGivenToMapped);
        literalsGivenToMapped.clear();
        auto restoreLiteralsGivenToMapped =
            llvm::make_scope_exit([&]() { literalsGivenToMapped = std::move(outerLiteralsGivenToMapped); });
        for (auto index : mappedArguments)
        {
            if (operands.size() == callExpression->arguments.size() && operands[index])
            {
                literalsGivenToMapped[operands[index]] = callExpression->arguments[index];
            }
        }

        // `xs.fill(v)` changes xs: a number given to a list of integers is stored as one, as an assignment of an element
        // does. T was the number, and what was filled a copy of the list, a `number[]`, given up after
        if (auto extensionOp = funcResult.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>();
            extensionOp && operands.size() > 0 && callExpression->typeArguments.size() == 0
            && callExpression->expression == SyntaxKind::PropertyAccessExpression
            && MLIRHelper::getName(callExpression->expression.as<PropertyAccessExpression>()->name) == "fill")
        {
            auto arrayType = dyn_cast<mlir_ts::ArrayType>(extensionOp.getThisVal().getType());
            auto &value = operands.front();
            if (arrayType && isa<mlir::IntegerType>(arrayType.getElementType())
                && isa<mlir_ts::NumberType>(mth.stripLiteralType(value.getType())))
            {
                if (mlir::failed(checkStoredInWholeNumber(location, extensionOp.getThisVal(), arrayType.getElementType(), value, genContext, "[]")))
                {
                    return mlir::failure();
                }
                CAST(value, location, arrayType.getElementType(), value, genContext);
            }
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! function: [" << funcResult << "] ops: "; for (auto o
                                                                                       : operands) llvm::dbgs()
                                                                                  << "\n param type: " << o.getType();
                   llvm::dbgs() << "\n";);

        return mlirGenCallExpression(location, funcResult, callExpression->typeArguments, operands,
                                     callGenContext ? *callGenContext : genContext);
    }

    // `h[k](x)` where the methods the literals of `k` name take different parameters (#2279): a call of each, chosen by the key.
    // None where `h` or `k` is not a name (read once for every test), or `k` is not of literals
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenCallByLiteralKey(mlir::Location location, CallExpression callExpression,
                                                                            mlir::Type funcType, const GenContext &genContext)
    {
        auto functionUnion = dyn_cast<mlir_ts::UnionType>(funcType);
        if (!functionUnion || !llvm::all_of(functionUnion.getTypes(), [&](mlir::Type member) { return mth.isAnyFunctionType(member); })
            || callExpression->expression != SyntaxKind::ElementAccessExpression)
        {
            return std::nullopt;
        }

        auto access = callExpression->expression.as<ElementAccessExpression>();
        if (access->expression != SyntaxKind::Identifier && access->expression != SyntaxKind::ThisKeyword
            || access->argumentExpression != SyntaxKind::Identifier)
        {
            return std::nullopt;
        }

        auto keyUnion = dyn_cast_or_null<mlir_ts::UnionType>(evaluate(access->argumentExpression, genContext));
        SmallVector<StringRef> keys;
        for (auto member : keyUnion ? keyUnion.getTypes() : ArrayRef<mlir::Type>())
        {
            auto literalType = dyn_cast<mlir_ts::LiteralType>(member);
            auto text = literalType ? dyn_cast<mlir::StringAttr>(literalType.getValue()) : mlir::StringAttr();
            if (!text)
            {
                return std::nullopt;
            }

            keys.push_back(text.getValue());
        }

        if (keys.size() < 2)
        {
            return std::nullopt;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto callOf = [&](StringRef key) -> Expression {
            auto member = nf.createElementAccessExpression(access->expression, nf.createStringLiteral(stows(key.str())));
            auto call = nf.createCallExpression(member, callExpression->typeArguments, callExpression->arguments);
            call->pos = callExpression->pos;
            call->_end = callExpression->_end;
            return call;
        };
        Expression chosen = callOf(keys.back());
        for (auto key : llvm::reverse(ArrayRef<StringRef>(keys).drop_back()))
        {
            auto same = nf.createBinaryExpression(access->argumentExpression, nf.createToken(SyntaxKind::EqualsEqualsEqualsToken),
                                                  nf.createStringLiteral(stows(key.str())));
            chosen = nf.createConditionalExpression(same, nf.createToken(SyntaxKind::QuestionToken), callOf(key),
                                                    nf.createToken(SyntaxKind::ColonToken), chosen);
        }

        chosen->pos = callExpression->pos;
        chosen->_end = callExpression->_end;
        return mlirGen(chosen, genContext);
    }

    // What the `valueOf` of an object literal gives (`{ n: 1, valueOf() { return this.n; } }`), where JavaScript asks for a
    // primitive. None of any other value, nor of an object with a [Symbol.toPrimitive], which is asked instead
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenObjectValueOf(mlir::Location location, mlir::Value value, const GenContext &genContext)
    {
        auto type = value.getType();
        auto objectType = dyn_cast<mlir_ts::ObjectType>(type);
        if (!isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(objectType ? objectType.getStorageType() : type))
        {
            return std::nullopt;
        }

        auto valueOfType = mth.getFieldTypeByFieldName(type, MLIRHelper::TupleFieldName("valueOf", builder.getContext()));
        if (!valueOfType || !mth.isAnyFunctionType(valueOfType) || evaluateProperty(location, value, SYMBOL_TO_PRIMITIVE, genContext))
        {
            return std::nullopt;
        }

        return mlirGenCallThisMethod(location, value, "valueOf", undefined, undefined, genContext);
    }

    // An object literal with a function member whose parameters are not all typed (`{ write: value => s = value }`):
    // they take their types from the literal's receiver
    static bool isContextSensitiveMember(ObjectLiteralElementLike item)
    {
        Node member = item;
        if (item == SyntaxKind::PropertyAssignment)
        {
            member = item.as<PropertyAssignment>()->initializer;
        }

        if (member != SyntaxKind::ArrowFunction && member != SyntaxKind::FunctionExpression
            && member != SyntaxKind::MethodDeclaration)
        {
            return false;
        }

        return llvm::any_of(member.as<FunctionLikeDeclarationBase>()->parameters,
                            [](ParameterDeclaration parameter) { return !parameter->type && !parameter->initializer; });
    }

    static bool isContextSensitiveObjectLiteral(Expression expression)
    {
        if (expression != SyntaxKind::ObjectLiteralExpression)
        {
            return false;
        }

        return llvm::any_of(expression.as<ObjectLiteralExpression>()->properties, isContextSensitiveMember);
    }

    // ...or one with a function member whose result is not declared (`{ produce: () => 44 }`): made on its own it
    // returns the s32 of its integer, while the parameter it is given to may be `() => number` once the call's other
    // arguments give the type parameter a number (`takeG({ produce: () => 44 }, 1.5)` was "can't assign '() => s32'
    // to '() => number'"). Typed by its receiver, it returns what the receiver says, as it does for a known type.
    static bool isResultInferredMember(ObjectLiteralElementLike item)
    {
        if (item != SyntaxKind::PropertyAssignment)
        {
            return false;
        }

        auto initializer = item.as<PropertyAssignment>()->initializer;
        if (initializer != SyntaxKind::ArrowFunction && initializer != SyntaxKind::FunctionExpression)
        {
            return false;
        }

        return !initializer.as<FunctionLikeDeclarationBase>()->type;
    }

    static bool isReceiverTypedObjectLiteral(Expression expression)
    {
        if (expression != SyntaxKind::ObjectLiteralExpression)
        {
            return false;
        }

        return isContextSensitiveObjectLiteral(expression)
            || llvm::any_of(expression.as<ObjectLiteralExpression>()->properties, isResultInferredMember);
    }

    // `{ v: 2, l: { v: 1 } }`, `{ v: 1, kids: [{ v: 2 }] }`: an object literal with one in it
    static bool isNestedObjectLiteral(Expression expression)
    {
        if (expression != SyntaxKind::ObjectLiteralExpression)
        {
            return false;
        }

        return llvm::any_of(expression.as<ObjectLiteralExpression>()->properties, [](ObjectLiteralElementLike item) {
            if (item != SyntaxKind::PropertyAssignment)
            {
                return false;
            }

            auto initializer = item.as<PropertyAssignment>()->initializer;
            return initializer == SyntaxKind::ObjectLiteralExpression
                || (initializer == SyntaxKind::ArrayLiteralExpression
                    && llvm::any_of(initializer.as<ArrayLiteralExpression>()->elements,
                                    [](Expression element) { return element == SyntaxKind::ObjectLiteralExpression; }));
        });
    }

    // `function* () { ... }` that says nothing of what it gives
    static bool isUntypedGenerator(Node node)
    {
        return node == SyntaxKind::FunctionExpression && node.as<FunctionExpression>()->asteriskToken && !node.as<FunctionExpression>()->type
            && !hasModifier(node, SyntaxKind::AsyncKeyword) && node.as<FunctionExpression>()->parameters.empty();
    }

    // `[c => c + 1, c => c * 2]`: an array literal of functions only, one of them with a parameter of no written type
    static bool isArrayOfUntypedFunctions(Expression expression)
    {
        if (expression != SyntaxKind::ArrayLiteralExpression)
        {
            return false;
        }

        // (`columns(rows, [{ title: "N", get: (x) => x.n }])` of `cols: Col<T>[]`: objects that have them, #2999)
        auto elements = expression.as<ArrayLiteralExpression>()->elements;
        if (llvm::all_of(elements, [](Expression element) { return element == SyntaxKind::ObjectLiteralExpression; })
            && llvm::any_of(elements, isContextSensitiveObjectLiteral))
        {
            return true;
        }

        auto isFunction = [](Expression element) {
            return element == SyntaxKind::ArrowFunction || element == SyntaxKind::FunctionExpression;
        };
        return llvm::all_of(elements, isFunction) && llvm::any_of(elements, [](Expression element) {
                   return llvm::any_of(element.as<FunctionLikeDeclarationBase>()->parameters, [](ParameterDeclaration parameter) {
                       return !parameter->type && !parameter->initializer;
                   });
               });
    }

    // a function with a parameter of no written type (`max => ...`, `(max = 3) => ...`), or an object literal with one
    static bool hasUntypedParameter(Node node)
    {
        if (node == SyntaxKind::ObjectLiteralExpression)
        {
            return llvm::any_of(node.as<ObjectLiteralExpression>()->properties, [](ObjectLiteralElementLike item) {
                return hasUntypedParameter(item == SyntaxKind::PropertyAssignment
                                                      ? Node(item.as<PropertyAssignment>()->initializer)
                                                      : Node(item));
            });
        }

        if (node != SyntaxKind::ArrowFunction && node != SyntaxKind::FunctionExpression
            && node != SyntaxKind::MethodDeclaration)
        {
            return false;
        }

        return llvm::any_of(node.as<FunctionLikeDeclarationBase>()->parameters,
                            [](ParameterDeclaration parameter) { return !parameter->type; });
    }

    // the generic function, or method of a class, this names
    GenericFunctionInfo::TypePtr MLIRGenImpl::genericFunctionOf(mlir::Value funcResult)
    {
        StringRef funcName;
        if (auto symbolOp = funcResult.getDefiningOp<mlir_ts::SymbolRefOp>())
        {
            funcName = symbolOp.getIdentifierAttr().getValue();
        }
        else if (auto thisSymbolOp = funcResult.getDefiningOp<mlir_ts::ThisSymbolRefOp>())
        {
            funcName = thisSymbolOp.getIdentifierAttr().getValue();
        }

        if (funcName.empty() || !funcResult.getDefiningOp()->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME))
        {
            return {};
        }

        return getGenericFunctionInfoByFullName(funcName);
    }

    // The constraint of the type parameter a generic function's parameter is typed by (`{ n: number }` of `test<M extends {
    // n: number }>(m: M)`), or no type: `index` is the parameter's place among the declared ones. One that names another
    // type parameter (`M extends { c: (x: T) => void }`) has the type the call's other `arguments` give it (#1515).
    mlir::Type MLIRGenImpl::constraintOfGenericParameter(mlir::Value funcResult, size_t index, const GenContext &genContext,
                                                         NodeArray<Expression> arguments, mlir::Type *plainType, bool *isMapped,
                                                         bool ofRest)
    {
        auto info = genericFunctionOf(funcResult);
        if (!info || !info->funcOp || !info->functionDeclaration)
        {
            return mlir::Type();
        }

        auto params = info->funcOp->getParams();
        auto declarationParams = info->functionDeclaration->parameters;
        // (one of the rest, `...xs: T[]`: an element of the parameter's type)
        auto isOfRest = ofRest && declarationParams.size() > 0 && index + 1 >= declarationParams.size()
            && declarationParams[declarationParams.size() - 1]->dotDotDotToken;
        if (isOfRest)
        {
            index = declarationParams.size() - 1;
        }

        if (params.size() < declarationParams.size() || index >= declarationParams.size()
            || (!isOfRest && declarationParams[index]->dotDotDotToken))
        {
            return mlir::Type();
        }

        // (`this` ahead of the declared parameters)
        auto paramType = params[index + params.size() - declarationParams.size()]->getType();
        auto genericType = paramType ? dyn_cast<mlir_ts::NamedGenericType>(mth.stripOptionalType(paramType))
                                     : mlir_ts::NamedGenericType();
        if (!genericType)
        {
            if (isMapped)
            {
                *isMapped = paramType && isa<mlir_ts::MappedType>(mth.stripOptionalType(paramType));
            }

            // no type parameter in it (plainParameterReceivers)
            if (plainType)
            {
                *plainType = paramType && !mth.isGenericType(paramType) ? paramType : mlir::Type();
                return mlir::Type();
            }

            // T deeper in the parameter's type (`props: Readonly<T>`): that type, of T's constraint (#1590)
            auto hasConstraint = llvm::any_of(info->typeParams, [](auto &typeParam) { return typeParam->hasConstraint(); });
            if (!paramType || !hasConstraint || !mth.isGenericType(paramType) || mth.isAnyFunctionType(paramType)
                || !declarationParams[index]->type)
            {
                return mlir::Type();
            }

            auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
            GenContext typeGenContext(genContext);
            typeGenContext.typeParamsWithArgs = info->typeParamsWithArgs;
            for (auto &typeParam : info->typeParams)
            {
                typeGenContext.typeParamsWithArgs[typeParam->getName()] = {typeParam, getNamedGenericType(typeParam->getName())};
            }

            mlir::Type type;
            {
                MLIRNamespaceGuard ng(currentNamespace);
                currentNamespace = info->elementNamespace;
                SourceFileScope sourceFileScope(*this, info->sourceFile, info->fileName);
                for (auto &typeParam : info->typeParams)
                {
                    auto constraintType = typeParam->hasConstraint() ? getType(typeParam->getConstraint(), typeGenContext) : mlir::Type();
                    if (constraintType && !mth.isGenericType(constraintType))
                    {
                        typeGenContext.typeParamsWithArgs[typeParam->getName()] = {typeParam, constraintType};
                    }
                }

                type = getType(declarationParams[index]->type, typeGenContext);
            }

            if (genContext.postponedMessages)
            {
                rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
            }

            if (auto restType = isOfRest ? dyn_cast_or_null<mlir_ts::ArrayType>(type) : mlir_ts::ArrayType())
            {
                type = restType.getElementType();
            }
            else if (isOfRest)
            {
                return mlir::Type();
            }

            return type && !mth.isNoneType(type) && !mth.isGenericType(type) ? type : mlir::Type();
        }

        for (auto &typeParam : info->typeParams)
        {
            if (typeParam->getName() != genericType.getName().getValue() || !typeParam->hasConstraint())
            {
                continue;
            }

            // read where the function is declared; what fails here is the call's to report
            auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
            mlir::Type type;
            {
                GenContext typeGenContext(genContext);
                typeGenContext.typeParamsWithArgs = info->typeParamsWithArgs;
                for (auto &otherParam : info->typeParams)
                {
                    typeGenContext.typeParamsWithArgs[otherParam->getName()] = {otherParam, getNamedGenericType(otherParam->getName())};
                }

                auto readConstraint = [&]() {
                    MLIRNamespaceGuard ng(currentNamespace);
                    currentNamespace = info->elementNamespace;
                    SourceFileScope sourceFileScope(*this, info->sourceFile, info->fileName);
                    type = getType(typeParam->getConstraint(), typeGenContext);
                };

                readConstraint();
                if (type && mth.isGenericType(type) && arguments)
                {
                    StringMap<mlir::Type> inferredTypes;
                    for (auto [otherIndex, argument] : enumerate(arguments))
                    {
                        // (a function's own types are inferred with the call, and made here it would keep them)
                        if (otherIndex == index || hasUntypedParameter(argument) || isReceiverTypedObjectLiteral(argument)
                            || argument == SyntaxKind::ArrowFunction || argument == SyntaxKind::FunctionExpression
                            || argument == SyntaxKind::SpreadElement)
                        {
                            continue;
                        }

                        if (otherIndex >= declarationParams.size() || declarationParams[otherIndex]->dotDotDotToken)
                        {
                            break;
                        }

                        auto otherType = params[otherIndex + params.size() - declarationParams.size()]->getType();
                        if (auto argumentType = evaluate(argument, genContext))
                        {
                            inferType(loc(argument), otherType, mth.wideStorageType(argumentType), inferredTypes, genContext);
                        }
                    }

                    for (auto &otherParam : info->typeParams)
                    {
                        auto found = inferredTypes.find(otherParam->getName());
                        if (found != inferredTypes.end() && found->getValue() && !mth.isGenericType(found->getValue()))
                        {
                            typeGenContext.typeParamsWithArgs[otherParam->getName()] = {otherParam, found->getValue()};
                        }
                    }

                    readConstraint();
                }
            }

            if (genContext.postponedMessages)
            {
                rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
            }

            return type && !mth.isNoneType(type) ? type : mlir::Type();
        }

        return mlir::Type();
    }

    // A generic call whose parameter is a type parameter with a constraint (`test<M extends { c: (max: number) => void
    // }>(m: M)`), given a function whose parameter has only a default (`{ c: (max = 3) => ... }`): the constraint says
    // `max` is a number, as TypeScript's contextual type does. Typed by its default it was an integer, which the
    // constraint refused (#1506). It types those parameters only: M is still what the argument is, with the fields the
    // constraint does not name.
    void MLIRGenImpl::constraintArgumentReceivers(mlir::Value funcResult, NodeArray<Expression> arguments,
                                                  SmallVector<mlir::Type> &receivers, const GenContext &genContext)
    {
        receivers.resize(arguments.size());
        for (auto [index, argument] : enumerate(arguments))
        {
            if (hasUntypedParameter(argument))
            {
                receivers[index] = constraintOfGenericParameter(funcResult, index, genContext, arguments);
            }
            // (one whose constraint names string literals: they are the types of the literal's fields there, #2352)
            else if (stripParentheses(argument) == SyntaxKind::ObjectLiteralExpression)
            {
                auto constraintType = constraintOfGenericParameter(funcResult, index, genContext, arguments);
                if (holdsStringLiteral(constraintType, genContext))
                {
                    receivers[index] = constraintType;
                }
            }
        }
    }

    // `{ b: 1 }` for `{ a?: number }`: an object literal has only the fields of the type it is given to, as TypeScript has it
    // (TS2353): the field was dropped, and a mistyped name lost with it (#2921). A literal only, and where a type is written for
    // it: not what is asserted (`as`), not what a function returns whose result is not written, nor what a type parameter
    // is inferred from.

    // `{}`, `object`: any object
    bool MLIRGenImpl::isEmptyObjectType(mlir::Type type)
    {
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            return tupleType.getFields().empty();
        }

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            return constTupleType.getFields().empty();
        }

        return false;
    }

    // the constructor of a generic class's instance
    bool MLIRGenImpl::isMadeOfGenericClass(mlir::Type constructorType)
    {
        auto parameters = constructorType ? mth.getParamsFromFuncRef(constructorType) : mlir::ArrayRef<mlir::Type>();
        auto classType = parameters.empty() ? mlir_ts::ClassType() : dyn_cast_or_null<mlir_ts::ClassType>(parameters.front());
        auto info = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        return info && !info->typeParamsWithArgs.empty();
    }

    // whether an object of the type may have the field. Any: the type takes every name, or it is not known what it takes;
    // NoObject: no object literal is of the type (`string` of `P | string`)
    MLIRGenImpl::HasField MLIRGenImpl::fieldOfType(mlir::Type typeIn, mlir::Attribute name, const GenContext &genContext, int depth)
    {
        if (!typeIn || depth > 16)
        {
            return HasField::Any;
        }

        auto type = objectTypesAsTuples(mth.stripOptionalType(MLIRTypeHelper::stripValueType(typeIn)));
        if (mth.isGenericType(type) || isEmptyObjectType(type))
        {
            return HasField::Any;
        }

        auto ofFields = [&](ArrayRef<mlir_ts::FieldInfo> fields) {
            for (auto &field : fields)
            {
                if (!field.id)
                {
                    // (`[number, string]`)
                    return HasField::NoObject;
                }

                if (field.id == name)
                {
                    return HasField::Yes;
                }
            }

            return HasField::No;
        };
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            return ofFields(tupleType.getFields());
        }

        if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            return ofFields(constTupleType.getFields());
        }

        auto nameAttr = dyn_cast_or_null<mlir::StringAttr>(name);
        auto isNamed = [&](auto &member) { return nameAttr && nameAttr.getValue() == member.name; };
        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type))
        {
            auto info = getInterfaceInfoByFullName(interfaceType.getName().getValue());
            if (!info || !info->indexes.empty()
                || (info->fields.empty() && info->methods.empty() && info->accessors.empty() && info->extends.empty()))
            {
                return HasField::Any;
            }

            if (info->getFieldIndex(name) >= 0 || llvm::any_of(info->methods, isNamed) || llvm::any_of(info->accessors, isNamed))
            {
                return HasField::Yes;
            }

            auto ownMembers = !info->fields.empty() || !info->methods.empty() || !info->accessors.empty();
            for (auto &extent : info->extends)
            {
                auto inherited = fieldOfType(std::get<1>(extent)->interfaceType, name, genContext, depth + 1);
                // (`interface E extends Empty { a: number }`)
                auto &base = std::get<1>(extent);
                auto isEmptyBase = base->fields.empty() && base->methods.empty() && base->accessors.empty()
                    && base->extends.empty() && base->indexes.empty();
                if (inherited == HasField::Yes || (inherited == HasField::Any && !(ownMembers && isEmptyBase)))
                {
                    return inherited;
                }
            }

            return HasField::No;
        }

        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            auto info = getClassInfoByFullName(classType.getName().getValue());
            if (!info || !info->indexes.empty() || dictionaryClassInfoOf(type, genContext)
                || (info->methods.empty() && info->accessors.empty() && info->baseClasses.empty()))
            {
                return HasField::Any;
            }

            auto storageType = dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType());
            if (!storageType || storageType.size() == 0 || storageType.getIndex(name) >= 0
                || llvm::any_of(info->methods, isNamed) || llvm::any_of(info->accessors, isNamed))
            {
                return storageType && storageType.size() > 0 ? HasField::Yes : HasField::Any;
            }

            for (auto &base : info->baseClasses)
            {
                auto inherited = fieldOfType(base->classType, name, genContext, depth + 1);
                if (inherited == HasField::Yes || inherited == HasField::Any)
                {
                    return inherited;
                }
            }

            return HasField::No;
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            auto result = HasField::NoObject;
            for (auto member : unionType.getTypes())
            {
                auto ofMember = fieldOfType(member, name, genContext, depth + 1);
                if (ofMember == HasField::Any || ofMember == HasField::Yes)
                {
                    return ofMember;
                }

                result = ofMember == HasField::No ? ofMember : result;
            }

            return result;
        }

        if (isa<mlir_ts::NullType, mlir_ts::UndefinedType, mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::LiteralType,
                mlir_ts::BigIntType, mlir_ts::CharType, mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::NeverType, mlir_ts::VoidType,
                mlir::IntegerType, mlir::FloatType, mlir::IndexType>(type)
            || mth.isAnyFunctionType(type))
        {
            return HasField::NoObject;
        }

        return HasField::Any;
    }

    // (said once, where the code is made; and not of what the compiler writes itself)
    bool MLIRGenImpl::checkKnownFieldsNow(mlir::Location location, const GenContext &genContext)
    {
        return !genContext.dummyRun && !genContext.allowPartialResolve && !isInHelperSource(location, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::checkKnownFieldsOfLiteral(ObjectLiteralExpression objectLiteral, mlir::Type type, const GenContext &genContext)
    {
        auto fieldName = [&](Node name) -> mlir::Attribute {
            if (name == SyntaxKind::ComputedPropertyName)
            {
                auto expression = name.as<ComputedPropertyName>()->expression;
                return expression == SyntaxKind::StringLiteral ? TupleFieldName(expression, genContext) : mlir::Attribute();
            }

            return name == SyntaxKind::Identifier || name == SyntaxKind::StringLiteral || name == SyntaxKind::NumericLiteral
                       ? TupleFieldName(name, genContext) : mlir::Attribute();
        };

        // (the object a generator is, which the compiler writes: `.step`)
        for (auto item : objectLiteral->properties)
        {
            if (item == SyntaxKind::PropertyAssignment && item.as<PropertyAssignment>()->name == SyntaxKind::Identifier
                && StringRef(MLIRHelper::getName(item.as<PropertyAssignment>()->name.as<Identifier>())).starts_with("."))
            {
                return mlir::success();
            }
        }

        // the member of a union its literal fields name (`{ kind: "a", ... }`), or else any that may have the field
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(objectTypesAsTuples(type)))
        {
            if (auto member = unionMemberNamedByLiteral(unionType, objectLiteral, genContext))
            {
                auto isNamed = llvm::any_of(objectLiteral->properties, [&](ObjectLiteralElementLike item) {
                    auto name = item == SyntaxKind::PropertyAssignment ? fieldName(item.as<PropertyAssignment>()->name) : mlir::Attribute();
                    auto memberField = name ? getTypeByFieldNameFromReceiverType(name, member) : mlir::Type();
                    return memberField && isLiteralOrUnionOfThem(mth.stripOptionalType(memberField));
                });
                type = isNamed ? member : type;
            }
        }

        for (auto item : objectLiteral->properties)
        {
            Node name = item == SyntaxKind::PropertyAssignment ? item.as<PropertyAssignment>()->name.as<Node>()
                        : item == SyntaxKind::ShorthandPropertyAssignment ? item.as<ShorthandPropertyAssignment>()->name.as<Node>()
                        : item == SyntaxKind::MethodDeclaration ? item.as<MethodDeclaration>()->name.as<Node>()
                        : item == SyntaxKind::GetAccessor ? item.as<GetAccessorDeclaration>()->name.as<Node>()
                        : item == SyntaxKind::SetAccessor ? item.as<SetAccessorDeclaration>()->name.as<Node>()
                                                           : Node();
            auto id = name ? fieldName(name) : mlir::Attribute();
            if (!id)
            {
                continue;
            }

            if (fieldOfType(type, id, genContext) == HasField::No)
            {
                auto nameAttr = dyn_cast<mlir::StringAttr>(id);
                if (nameAttr && nameAttr.getValue() == "__proto__")
                {
                    continue;
                }

                // (of `{ kind: "ci", r: 1 }` given to a `{ kind: "sq"; side: number }` the tag is what is wrong: said where the
                // literal is made)
                if (llvm::any_of(objectLiteral->properties, [&](ObjectLiteralElementLike other) {
                        auto otherName = other == SyntaxKind::PropertyAssignment ? fieldName(other.as<PropertyAssignment>()->name) : mlir::Attribute();
                        auto tagType = otherName ? getTypeByFieldNameFromReceiverType(otherName, objectTypesAsTuples(mth.stripOptionalType(type))) : mlir::Type();
                        auto tag = tagType ? dyn_cast<mlir_ts::LiteralType>(tagType) : mlir_ts::LiteralType();
                        auto given = tag ? dyn_cast_if_present<mlir_ts::LiteralType>(evaluate(other.as<PropertyAssignment>()->initializer, genContext)) : mlir_ts::LiteralType();
                        return given && given.getElementType() == tag.getElementType() && given.getValue() != tag.getValue();
                    }))
                {
                    return mlir::success();
                }

                auto diag = emitError(loc(name)) << TSLANG_CODE(20906) << "an object literal can have only the fields of its type, and '";
                if (nameAttr)
                {
                    diag << nameAttr.getValue();
                }
                else
                {
                    diag << id;
                }

                diag << "' is not a field of '" << to_print(type) << "'";
                return mlir::failure();
            }

            if (item == SyntaxKind::PropertyAssignment)
            {
                auto valueType = getTypeByFieldNameFromReceiverType(id, objectTypesAsTuples(mth.stripOptionalType(type)));
                if (!valueType && isa<mlir_ts::ClassType>(mth.stripOptionalType(type)))
                {
                    valueType = dictionaryValueTypeOf(type, genContext);
                }

                EXIT_IF_FAILED(checkKnownFields(item.as<PropertyAssignment>()->initializer, valueType, genContext))
            }
        }

        return mlir::success();
    }

    // of every literal the expression may give, and those in them
    mlir::LogicalResult MLIRGenImpl::checkKnownFields(Expression expression, mlir::Type typeIn, const GenContext &genContext)
    {
        if (!typeIn || !expression)
        {
            return mlir::success();
        }

        expression = stripParentheses(expression);
        if (expression == SyntaxKind::ConditionalExpression)
        {
            auto conditional = expression.as<ConditionalExpression>();
            EXIT_IF_FAILED(checkKnownFields(conditional->whenTrue, typeIn, genContext))
            return checkKnownFields(conditional->whenFalse, typeIn, genContext);
        }

        if (expression == SyntaxKind::BinaryExpression)
        {
            auto binary = expression.as<BinaryExpression>();
            switch ((SyntaxKind)binary->operatorToken)
            {
            case SyntaxKind::QuestionQuestionToken:
            case SyntaxKind::BarBarToken:
                EXIT_IF_FAILED(checkKnownFields(binary->left, typeIn, genContext))
                return checkKnownFields(binary->right, typeIn, genContext);
            case SyntaxKind::AmpersandAmpersandToken:
            case SyntaxKind::CommaToken:
                return checkKnownFields(binary->right, typeIn, genContext);
            default:
                return mlir::success();
            }
        }

        if ((expression != SyntaxKind::ObjectLiteralExpression && expression != SyntaxKind::ArrayLiteralExpression)
            || !checkKnownFieldsNow(loc(expression), genContext))
        {
            return mlir::success();
        }

        auto type = mth.stripOptionalType(typeIn);
        if (mth.isGenericType(type))
        {
            return mlir::success();
        }

        if (expression == SyntaxKind::ObjectLiteralExpression)
        {
            return checkKnownFieldsOfLiteral(expression.as<ObjectLiteralExpression>(), type, genContext);
        }

        // the one list of a union (`P | P[]`)
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            mlir::Type only;
            for (auto member : unionType.getTypes())
            {
                if (isa<mlir_ts::ArrayType, mlir_ts::TupleType>(member))
                {
                    if (only)
                    {
                        return mlir::success();
                    }

                    only = member;
                }
            }

            type = only;
        }

        auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(type);
        auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(type);
        for (auto [index, element] : enumerate(expression.as<ArrayLiteralExpression>()->elements))
        {
            if (element == SyntaxKind::SpreadElement)
            {
                if (tupleType)
                {
                    break;
                }

                continue;
            }

            auto elementType = arrayType ? arrayType.getElementType()
                : tupleType && index < tupleType.size() && !tupleType.getFieldInfo(index).id && !tupleType.getFieldInfo(index).isRest
                    ? tupleType.getFieldInfo(index).type : mlir::Type();
            EXIT_IF_FAILED(checkKnownFields(element, elementType, genContext))
        }

        return mlir::success();
    }

    // what a function with a written result returns, or yields: `Promise<T>` of an async one is its T
    mlir::LogicalResult MLIRGenImpl::checkKnownFieldsOfReturns(FunctionLikeDeclarationBase functionAST, const GenContext &genContext)
    {
        if (!functionAST->type || !functionAST->body || !checkKnownFieldsNow(loc(functionAST), genContext))
        {
            return mlir::success();
        }

        TypeNode typeNode = functionAST->type;
        auto isGenerator = !!functionAST->asteriskToken;
        if (isGenerator || hasModifier(functionAST, SyntaxKind::AsyncKeyword))
        {
            if (typeNode != SyntaxKind::TypeReference || typeNode.as<TypeReferenceNode>()->typeArguments.size() == 0)
            {
                return mlir::success();
            }

            typeNode = typeNode.as<TypeReferenceNode>()->typeArguments[0];
        }

        SmallVector<Expression> given;
        if (functionAST->body != SyntaxKind::Block)
        {
            given.push_back(functionAST->body.as<Expression>());
        }
        else if (isGenerator)
        {
            FilterVisitorSkipFuncsAST<YieldExpression> yields(SyntaxKind::YieldExpression, [&](auto yielded) {
                if (yielded->expression && !yielded->asteriskToken)
                {
                    given.push_back(yielded->expression);
                }
            });
            yields.visit(functionAST->body);
        }
        else
        {
            FilterVisitorSkipFuncsAST<ReturnStatement> returns(SyntaxKind::ReturnStatement, [&](auto returned) {
                // (a generator's of a TReturn other than T is dropped, #3007)
                if (returned->expression && !(returned->internalFlags & InternalFlags::GeneratorReturnOfOtherType))
                {
                    given.push_back(returned->expression);
                }
            });
            returns.visit(functionAST->body);
        }

        llvm::erase_if(given, [&](Expression expression) {
            return !yieldsExpression(expression, [](Expression yielded) {
                return yielded == SyntaxKind::ObjectLiteralExpression || yielded == SyntaxKind::ArrayLiteralExpression; });
        });
        if (given.empty())
        {
            return mlir::success();
        }

        auto type = getType(typeNode, genContext);
        for (auto expression : given)
        {
            EXIT_IF_FAILED(checkKnownFields(expression, type, genContext))
        }

        return mlir::success();
    }

    // A parameter of a generic function whose type names no type parameter (`options: Options`): a literal is made for that
    // type, as where the function is not generic. On its own `[{ mode: "a" }, { mode: 1 }]` was an array of two shapes no
    // `Options[]` takes, and `{ mode: "a" }` one to be copied (#2832)
    void MLIRGenImpl::plainParameterReceivers(mlir::Value funcResult, NodeArray<Expression> arguments,
                                              SmallVector<mlir::Type> &receivers, const GenContext &genContext)
    {
        for (auto [index, argument] : enumerate(arguments))
        {
            if ((index < receivers.size() && receivers[index])
                || !yieldsExpression(argument, [](Expression literal) {
                       return literal == SyntaxKind::ObjectLiteralExpression || literal == SyntaxKind::ArrayLiteralExpression; }))
            {
                continue;
            }

            mlir::Type plainType;
            constraintOfGenericParameter(funcResult, index, genContext, arguments, &plainType);
            if (plainType)
            {
                receivers.resize(std::max(receivers.size(), static_cast<size_t>(arguments.size())));
                receivers[index] = plainType;
            }
        }
    }

    // A generic call with such a literal for an argument: `foo({ read: () => s, write: value => s = value })` for
    // `foo<T>(x: Computed<T>)`. The members' parameters are of T, which the rest of the call gives - the other
    // arguments, and the literal's other members. Inferred from their types first (no code is made), the
    // parameter's type with T known is the literal's receiver, which types the members' parameters
    // (getObjectLiteralMemberReceiverFuncType). A receiver that can't be known is left out; one with type parameters
    // still unknown types the members' parameters only (mlirGenOperand).
    // `xs.reduce(reducer, { count: 0, log: [] })` of `reduce<T, V = T>(this: T[], func: (v: V, ...) => V, initial?: V)`: V is what
    // the reducer, a function named there, says it takes, and the literal is made as one (#1611). On its own its `log` is an
    // `any[]` and its count an integer
    void MLIRGenImpl::functionArgumentsTypeLiterals(mlir::Value funcResult, NodeArray<Expression> arguments,
                                                    SmallVector<mlir::Type> &receivers, const GenContext &genContext)
    {
        if (llvm::none_of(arguments, [](Expression argument) { return argument == SyntaxKind::ObjectLiteralExpression; })
            || llvm::none_of(arguments, [](Expression argument) {
                   return argument == SyntaxKind::Identifier || argument == SyntaxKind::ArrowFunction
                       || argument == SyntaxKind::FunctionExpression; }))
        {
            return;
        }

        if (auto extensionOp = funcResult.getDefiningOp<mlir_ts::CreateExtensionFunctionOp>())
        {
            funcResult = extensionOp.getFunc();
        }

        auto symbolOp = funcResult.getDefiningOp<mlir_ts::SymbolRefOp>();
        if (!symbolOp || !symbolOp->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME))
        {
            return;
        }

        auto info = getGenericFunctionInfoByFullName(symbolOp.getIdentifierAttr().getValue());
        if (!info || !info->funcOp)
        {
            return;
        }

        auto params = info->funcOp->getParams();
        auto offset = !params.empty() && params.front()->getName() == THIS_NAME ? 1 : 0;
        StringMap<mlir::Type> inferredTypes;
        for (auto [index, argument] : enumerate(arguments))
        {
            if (argument == SyntaxKind::SpreadElement || index + offset >= params.size())
            {
                break;
            }

            auto paramType = params[index + offset]->getType();
            // a callback written there, by the types it gives its parameters: `(o: Record<string, number>, c) => ...` (#2210)
            if ((argument == SyntaxKind::ArrowFunction || argument == SyntaxKind::FunctionExpression) && paramType
                && mth.isAnyFunctionType(paramType))
            {
                auto inputs = mth.getParamsFromFuncRef(paramType);
                for (auto [paramIndex, parameter] : enumerate(argument.as<FunctionLikeDeclarationBase>()->parameters))
                {
                    if (paramIndex >= inputs.size() || !parameter->type || parameter->dotDotDotToken
                        || !isa_and_nonnull<mlir_ts::NamedGenericType>(inputs[paramIndex]))
                    {
                        continue;
                    }

                    auto writtenType = getType(parameter->type, genContext);
                    if (writtenType && dictionaryClassInfoOf(writtenType, genContext))
                    {
                        inferType(loc(argument), inputs[paramIndex], writtenType, inferredTypes, genContext);
                    }
                }

                continue;
            }

            if (argument != SyntaxKind::Identifier)
            {
                continue;
            }

            auto type = evaluate(argument, genContext);
            if (type && paramType && mth.isAnyFunctionType(type) && !mth.isGenericType(type) && mth.isAnyFunctionType(paramType))
            {
                inferType(loc(argument), paramType, type, inferredTypes, genContext);
            }
        }

        receivers.resize(std::max<size_t>(receivers.size(), arguments.size()));
        for (auto [index, argument] : enumerate(arguments))
        {
            if (argument == SyntaxKind::SpreadElement || index + offset >= params.size())
            {
                break;
            }

            auto paramType = params[index + offset]->getType();
            auto genericType = paramType ? dyn_cast<mlir_ts::NamedGenericType>(mth.stripOptionalType(paramType)) : mlir_ts::NamedGenericType();
            if (argument != SyntaxKind::ObjectLiteralExpression || receivers[index] || !genericType)
            {
                continue;
            }

            auto type = inferredTypes.lookup(genericType.getName().getValue());
            if (type && !mth.isGenericType(type) && (isa<mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::InterfaceType>(type)
                                                     || dictionaryClassInfoOf(type, genContext)))
            {
                receivers[index] = type;
            }
        }
    }

    void MLIRGenImpl::inferObjectLiteralArgumentReceivers(mlir::Location location, mlir::Value funcResult,
                                                          NodeArray<Expression> arguments, SmallVector<mlir::Type> &receivers,
                                                          ArrayRef<mlir::Type> constraints, const GenContext &genContext)
    {
        auto symbolOp = funcResult.getDefiningOp<mlir_ts::SymbolRefOp>();
        if (!symbolOp || !symbolOp->hasAttrOfType<mlir::BoolAttr>(GENERIC_ATTR_NAME)
            || llvm::none_of(arguments, [](Expression argument) {
                   return isReceiverTypedObjectLiteral(argument) || isArrayOfUntypedFunctions(argument) || isNestedObjectLiteral(argument)
                       || isUntypedGenerator(argument);
               })
            || !genContext.postponedMessages)
        {
            return;
        }

        auto functionGenericTypeInfo = getGenericFunctionInfoByFullName(symbolOp.getIdentifierAttr().getValue());
        if (!functionGenericTypeInfo || !functionGenericTypeInfo->funcOp || !functionGenericTypeInfo->functionDeclaration)
        {
            return;
        }

        auto params = functionGenericTypeInfo->funcOp->getParams();
        auto declarationParams = functionGenericTypeInfo->functionDeclaration->parameters;
        if (params.size() < declarationParams.size())
        {
            return;
        }

        // `this` ahead of the declared parameters
        auto offset = params.size() - declarationParams.size();

        // `f({ v: 2, l: { v: 1 } })` of `f<T>(t: Tree<T>)`, `type Tree<T> = { v: T; l?: Tree<T> }`: the literals in it are Trees too.
        // Made on their own, they were objects of their fields, which the interface refused, "field "l" not matching type" (#2328)
        auto isReceiverTyped = [&](size_t index, Expression argument) {
            return isReceiverTypedObjectLiteral(argument)
                || (isNestedObjectLiteral(argument) && index < declarationParams.size()
                    && isa_and_nonnull<mlir_ts::InterfaceType>(mth.stripOptionalType(params[index + offset]->getType())));
        };
        auto anyReceiverTyped = false;
        for (auto [index, argument] : enumerate(arguments))
        {
            anyReceiverTyped = anyReceiverTyped || isArrayOfUntypedFunctions(argument) || isReceiverTyped(index, argument)
                || isUntypedGenerator(argument);
        }

        if (!anyReceiverTyped)
        {
            return;
        }

        // what is tried here and fails is the call's to report
        auto savedErrorMessagesCount = genContext.postponedMessages->size();

        // the literal's members whose types don't wait for T
        auto typedFieldsOf = [&](Expression literal) {
            SmallVector<mlir_ts::FieldInfo> fields;
            for (auto &item : literal.as<ObjectLiteralExpression>()->properties)
            {
                if (item != SyntaxKind::PropertyAssignment || isContextSensitiveObjectLiteral(item.as<PropertyAssignment>()->initializer))
                {
                    continue;
                }

                auto propertyAssignment = item.as<PropertyAssignment>();
                auto initializer = propertyAssignment->initializer;
                mlir::Type type;
                if (initializer == SyntaxKind::ArrowFunction || initializer == SyntaxKind::FunctionExpression)
                {
                    // a function made now would be made again with the literal: its type is its parameters' and,
                    // for `() => s`, its expression's
                    auto funcLikeDeclaration = initializer.as<FunctionLikeDeclarationBase>();
                    if (!funcLikeDeclaration->body || funcLikeDeclaration->body == SyntaxKind::Block
                        || llvm::any_of(funcLikeDeclaration->parameters, [](ParameterDeclaration parameter) { return !parameter->type; }))
                    {
                        continue;
                    }

                    SmallVector<mlir::Type> inputs;
                    for (auto parameter : funcLikeDeclaration->parameters)
                    {
                        inputs.push_back(getType(parameter->type, genContext));
                    }

                    // its declared result (`(): number => 42` is a number, not the s32 its expression is)
                    auto resultType = funcLikeDeclaration->type
                        ? getType(funcLikeDeclaration->type, genContext)
                        : evaluate(funcLikeDeclaration->body.as<Expression>(), genContext);
                    if (!resultType || mth.isNoneType(resultType) || llvm::any_of(inputs, [](mlir::Type input) { return !input; }))
                    {
                        continue;
                    }

                    type = getFunctionType(inputs, {mth.wideStorageType(resultType)}, false);
                }
                else
                {
                    type = evaluate(initializer, genContext);
                    type = type ? mth.wideStorageType(type) : type;
                }

                auto fieldId = TupleFieldName(propertyAssignment->name, genContext);
                if (fieldId && type && !mth.isNoneType(type))
                {
                    fields.push_back({fieldId, type, false, mlir_ts::AccessLevel::Public});
                }
            }
            return fields;
        };

        StringMap<mlir::Type> inferredTypes;
        for (auto [index, argument] : enumerate(arguments))
        {
            if (index >= declarationParams.size() || declarationParams[index]->dotDotDotToken)
            {
                break;
            }

            auto paramType = params[index + offset]->getType();
            // (`collect(function* () { yield 1; })` of `f: () => Iterable<T>`: T is known from it, and it is made again as what
            // the parameter says it gives, #3013)
            if ((argument == SyntaxKind::ArrowFunction || argument == SyntaxKind::FunctionExpression) && !isUntypedGenerator(argument))
            {
                // a lambda's own types are inferred with the call
                continue;
            }

            // (nor those of an array of them: they are given below)
            if (isArrayOfUntypedFunctions(argument))
            {
                // (`[{ name: "a", key: (r) => r.a }]`: what the objects say besides)
                auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(paramType ? mth.stripOptionalType(paramType) : paramType);
                for (auto element : argument.as<ArrayLiteralExpression>()->elements)
                {
                    if (!arrayType || element != SyntaxKind::ObjectLiteralExpression)
                    {
                        break;
                    }

                    if (auto fields = typedFieldsOf(element); !fields.empty())
                    {
                        inferType(location, arrayType.getElementType(), getTupleType(fields), inferredTypes, genContext);
                    }
                }

                continue;
            }

            // (not a literal with a function member whose result is not declared: evaluating it makes the function,
            // whose type - the `() => s32` of `() => 44` - then stays the function's when the literal is made for
            // its receiver; its members are read one by one below, without making them)
            if (!isReceiverTyped(index, argument))
            {
                // widened, as an inference from a literal is (`5` gives s32, not the literal type 5)
                if (auto type = evaluate(argument, genContext))
                {
                    type = mth.wideStorageType(type);
                    // (a literal given for a T is an object there, as the call makes it: typed by its fields' tuple, the functions
                    // of the literal beside it took another type, #2999)
                    if (argument == SyntaxKind::ObjectLiteralExpression && isa_and_nonnull<mlir_ts::NamedGenericType>(paramType)
                        && isa<mlir_ts::TupleType>(type))
                    {
                        type = getObjectType(type);
                    }

                    inferType(location, paramType, type, inferredTypes, genContext);
                }
                continue;
            }

            auto fields = typedFieldsOf(argument);
            // (a bare type parameter typed by its constraint is the whole literal, not these members of it: `extra` of
            // `{ c: (max = 3) => ..., extra: "x" }` alone left its `c` with no type)
            auto isWholeLiteral = index < constraints.size() && constraints[index];
            if (!fields.empty() && !isWholeLiteral)
            {
                inferType(location, paramType, getTupleType(fields), inferredTypes, genContext);
            }
        }

        GenContext typeGenContext(genContext);
        typeGenContext.typeParamsWithArgs = functionGenericTypeInfo->typeParamsWithArgs;
        auto anyNamedGenericType = IsGeneric::False;
        if (mlir::succeeded(appendInferredTypes(location, functionGenericTypeInfo->typeParams, inferredTypes,
                                                anyNamedGenericType, typeGenContext, false, true)))
        {
            // a type parameter not known yet (`U` of `w: (x: T) => U`, given by `w` itself) stays one
            for (auto &typeParam : functionGenericTypeInfo->typeParams)
            {
                if (!typeGenContext.typeParamsWithArgs.count(typeParam->getName()))
                {
                    typeGenContext.typeParamsWithArgs[typeParam->getName()] = {typeParam, getNamedGenericType(typeParam->getName())};
                }
            }

            // the parameter's type, read where the function is declared
            auto receiverOf = [&](size_t index, bool integersAsNumbers = false) -> mlir::Type {
                // (T of `3` is an s32, which would cut what `c => c / 2` gives)
                GenContext typeGenContextOfParameter(typeGenContext);
                if (integersAsNumbers)
                {
                    for (auto &typeParam : functionGenericTypeInfo->typeParams)
                    {
                        auto found = typeGenContextOfParameter.typeParamsWithArgs.find(typeParam->getName());
                        if (found != typeGenContextOfParameter.typeParamsWithArgs.end()
                            && isa_and_nonnull<mlir::IntegerType>(found->getValue().second)
                            && found->getValue().second.getIntOrFloatBitWidth() > 1)
                        {
                            found->getValue().second = getNumberType();
                        }
                    }
                }

                MLIRNamespaceGuard ng(currentNamespace);
                currentNamespace = functionGenericTypeInfo->elementNamespace;
                SourceFileScope sourceFileScope(*this, functionGenericTypeInfo->sourceFile, functionGenericTypeInfo->fileName, functionGenericTypeInfo->writtenIn);
                auto type = getType(declarationParams[index]->type, typeGenContextOfParameter);
                return type && !mth.isNoneType(type) ? type : mlir::Type();
            };

            receivers.resize(arguments.size());
            for (auto [index, argument] : enumerate(arguments))
            {
                if (index >= declarationParams.size() || !declarationParams[index]->type)
                {
                    continue;
                }

                // `pipe(3, [c => c + 1, c => c * 2])` of `(d: T, fs: ((c: T) => T)[])`: the functions take their parameters'
                // types from the parameter's, T given by the call's other arguments. Made on their own, their
                // parameters were `any` and the array was not the one asked for (#2234)
                if (isArrayOfUntypedFunctions(argument) && !declarationParams[index]->dotDotDotToken)
                {
                    auto type = receiverOf(index, true);
                    if (type && !mth.isGenericType(type) && isa<mlir_ts::ArrayType>(mth.stripOptionalType(type)))
                    {
                        receivers[index] = type;
                    }

                    continue;
                }

                if (isUntypedGenerator(argument))
                {
                    auto type = receiverOf(index);
                    if (type && !mth.isGenericType(type) && mth.isAnyFunctionType(type))
                    {
                        receivers[index] = type;
                    }

                    continue;
                }

                if (!isReceiverTyped(index, argument))
                {
                    continue;
                }

                // (T of an integer given by itself, `ap(3, { g: c => c / 2 })` of `(d: T, f: { g: (c: T) => T })`, is a number for
                // the literal's functions too, #2256)
                auto givenByItself = [&]() {
                    auto ofFunction = false;
                    for (auto property : argument.as<ObjectLiteralExpression>()->properties)
                    {
                        // (`{ w: x => x, r: () => 0 }` of `{ w: (x: T) => U; r: () => T }`: its `r` gives a T too, an integer)
                        if (isResultInferredMember(property) && !hasUntypedParameter(property.as<PropertyAssignment>()->initializer))
                        {
                            return false;
                        }

                        ofFunction = ofFunction || (property == SyntaxKind::PropertyAssignment
                            && property.as<PropertyAssignment>()->initializer != SyntaxKind::ObjectLiteralExpression
                            && hasUntypedParameter(property.as<PropertyAssignment>()->initializer));
                    }

                    for (auto [other, otherArgument] : enumerate(arguments))
                    {
                        if (other == index || other >= declarationParams.size() || !declarationParams[other]->type
                            || declarationParams[other]->type == SyntaxKind::TypeReference)
                        {
                            continue;
                        }

                        FilterVisitorAST<Node> namesVisitor(SyntaxKind::Identifier, [&](auto identifier) {
                            ofFunction = ofFunction && llvm::none_of(functionGenericTypeInfo->typeParams, [&](auto &typeParam) {
                                return typeParam->getName() == MLIRHelper::getName(identifier.template as<Identifier>());
                            });
                        });
                        namesVisitor.visit(declarationParams[other]->type);
                    }

                    return ofFunction;
                };
                auto type = receiverOf(index, givenByItself());
                receivers[index] = type;

                // a receiver still of a type parameter (`Int<string, U>`) types the literal's members as far as it
                // can; what they give (`method(p1) { return p1.length }` gives U) types the literals after it
                // (`{ method(p2) { ... } }` for `Int<U, T>`: its p2 was the type parameter U, and the call failed
                // with no message). So is the literal itself: `{ produce() { return 42; }, consume(d) {} }` for
                // `Options<Data>` gives Data from `produce`, which types `consume`'s d (it was the type parameter, and
                // the call failed with no message)
                if (type && mth.isGenericType(type))
                {
                    GenContext argGenContext(genContext);
                    argGenContext.clearReceiverTypes();
                    // (a bare type parameter says nothing of the members, its constraint does: a function made here keeps
                    // the types it is given, constraintArgumentReceivers)
                    argGenContext.receiverFuncType = index < constraints.size() && constraints[index]
                                                         && isa<mlir_ts::NamedGenericType>(mth.stripOptionalType(type))
                                                         ? constraints[index]
                                                         : type;
                    auto anyInferred = false;
                    auto literalType = evaluate(argument, argGenContext);
                    if (!literalType || mth.isNoneType(literalType))
                    {
                        // a member typed by a type parameter not known yet (`consume(d) {}` for `consume(data: Data)`)
                        // fails the literal: its other members (`produce() { return 42; }`) still give what they give
                        NodeArray<ObjectLiteralElementLike> givingMembers;
                        auto properties = argument.as<ObjectLiteralExpression>()->properties;
                        for (auto item : properties)
                        {
                            if (!isContextSensitiveMember(item))
                            {
                                givingMembers.push_back(item);
                            }
                        }

                        if (!givingMembers.empty() && givingMembers.size() < properties.size())
                        {
                            // making the literal's members sets their parents (processObjectFunctionLike): they are the
                            // argument's own again after
                            SmallVector<std::pair<Node, Node>> parents;
                            for (auto item : givingMembers)
                            {
                                parents.push_back({item, item->parent});
                                if (item == SyntaxKind::PropertyAssignment)
                                {
                                    auto initializer = item.as<PropertyAssignment>()->initializer;
                                    parents.push_back({initializer, initializer->parent});
                                }
                            }

                            NodeFactory nf(NodeFactoryFlags::None);
                            auto givingLiteral = nf.createObjectLiteralExpression(givingMembers, false);
                            givingLiteral->pos = argument->pos;
                            givingLiteral->_end = argument->_end;
                            literalType = evaluate(givingLiteral.as<Expression>(), argGenContext);

                            for (auto &[node, parent] : parents)
                            {
                                node->parent = parent;
                            }
                        }
                    }

                    if (literalType && !mth.isNoneType(literalType))
                    {
                        StringMap<mlir::Type> moreInferredTypes;
                        inferType(location, params[index + offset]->getType(), literalType, moreInferredTypes, genContext);
                        for (auto &inferred : moreInferredTypes)
                        {
                            auto found = typeGenContext.typeParamsWithArgs.find(inferred.getKey());
                            if (found != typeGenContext.typeParamsWithArgs.end()
                                && isa<mlir_ts::NamedGenericType>(found->getValue().second)
                                && inferred.getValue() && !mth.isGenericType(inferred.getValue()))
                            {
                                found->getValue().second = mth.wideStorageType(inferred.getValue());
                                anyInferred = true;
                            }
                        }
                    }

                    if (anyInferred)
                    {
                        receivers[index] = receiverOf(index);
                    }
                }
            }
        }

        rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
    }

    // `Symbol("d")` is a unique symbol known at compile time (user ruling 11-18): its type is a literal of the
    // symbol type, so `const k = Symbol()` is a constant key as `const k = "x"` is - `{ [k]: 1 }`, `o[k]`.
    // The literal's value is its name as a key, `Symbol(d)@<where the call is>`: the same in every pass over
    // the code, and so the same symbol each time the call runs, unlike JavaScript. `Symbol.for("d")` is
    // `Symbol(d)@for`, the same for every call with that description. At run time a symbol is the address
    // of a constant string that reads `Symbol(d)` (LowerToLLVM), so two symbols are equal only when they
    // are the same one.
    ValueOrLogicalResult MLIRGenImpl::mlirGenSymbolCall(mlir::Location location, CallExpression callExpression,
                                                        bool isFor, const GenContext &genContext)
    {
        if (callExpression->arguments.size() > 1 || (isFor && callExpression->arguments.size() != 1))
        {
            emitError(location) << TSLANG_CODE(20484) << (isFor ? "'Symbol.for' takes one argument" : "'Symbol' takes at most one argument");
            return mlir::failure();
        }

        std::string description;
        if (callExpression->arguments.size() == 1)
        {
            auto argument = mlirGen(callExpression->arguments.front(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(argument)
            auto argumentValue = V(argument);

            MLIRCodeLogic mcl(builder, compileOptions);
            auto attr = mcl.ExtractAttr(argumentValue);
            if (!attr)
            {
                if (auto literalType = dyn_cast<mlir_ts::LiteralType>(argumentValue.getType()))
                {
                    attr = literalType.getValue();
                }
            }

            auto stringAttr = dyn_cast_or_null<mlir::StringAttr>(attr);
            if (!stringAttr)
            {
                emitError(loc(callExpression->arguments.front())) << TSLANG_CODE(20485)
                    << "the description of a symbol must be a constant string: a symbol is known at compile time";
                return mlir::failure();
            }

            description = stringAttr.getValue().str();
        }

        std::string where;
        if (isFor)
        {
            where = "for";
        }
        else if (callExpression->arguments.empty())
        {
            // `Symbol()`: no description (`~`), which `s.description` reads as undefined; its text is `Symbol()`,
            // as `Symbol("")`'s is
            std::string locationText;
            llvm::raw_string_ostream os(locationText);
            location.print(os);
            os.flush();
            where = "~" + llvm::utohexstr(llvm::xxh3_64bits(locationText));
        }
        else
        {
            std::string locationText;
            llvm::raw_string_ostream os(locationText);
            location.print(os);
            os.flush();
            where = llvm::utohexstr(llvm::xxh3_64bits(locationText));
        }

        auto name = builder.getStringAttr("Symbol(" + description + ")@" + where);
        return V(builder.create<mlir_ts::ConstantOp>(location, mlir_ts::LiteralType::get(name, getSymbolType()), name));
    }

    // `s.toString()` of a symbol: its text, `Symbol(d)`, as `String(s)` gives it. `s.description`: `d`, what it was
    // made with (`Symbol.iterator` for the well-known one). A symbol known here that was made with no description
    // (`Symbol()`) has undefined; one known at run time only reads the empty string for it
    ValueOrLogicalResult MLIRGenImpl::mlirGenSymbolMember(mlir::Location location, mlir::Value symbolValue,
                                                          StringRef member, const GenContext &genContext)
    {
        // a symbol known here: its name is in its literal type, or in the constant it is read from
        mlir::StringAttr name;
        for (auto read = symbolValue; read && !name;)
        {
            if (auto literalType = dyn_cast<mlir_ts::LiteralType>(read.getType()))
            {
                name = dyn_cast<mlir::StringAttr>(literalType.getValue());
            }
            else if (auto constantOp = read.getDefiningOp<mlir_ts::ConstantOp>())
            {
                name = dyn_cast<mlir::StringAttr>(constantOp.getValue());
            }

            auto castOp = read.getDefiningOp<mlir_ts::CastOp>();
            read = castOp ? castOp.getIn() : mlir::Value();
        }

        {
            if (name)
            {
                auto text = MLIRHelper::symbolText(name.getValue());
                if (member == "description")
                {
                    // `Symbol()`, made with no description: undefined
                    auto at = name.getValue().rfind('@');
                    if (at != StringRef::npos && name.getValue().substr(at + 1).starts_with("~"))
                    {
                        NodeFactory nf(NodeFactoryFlags::None);
                        return mlirGen(nf.createIdentifier(S("undefined")).as<Expression>(), genContext);
                    }

                    // `Symbol(` ... `)`
                    text = text.size() >= 8 ? text.substr(7, text.size() - 8) : std::string();
                }

                return mlirGenStringValue(location, text, true);
            }
        }

        CAST_A(text, location, getStringType(), symbolValue, genContext);
        if (member != "description")
        {
            return V(text);
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> sliceArguments;
        sliceArguments.push_back(nf.createNumericLiteral(S("7")));
        sliceArguments.push_back(
            nf.createPrefixUnaryExpression(SyntaxKind::MinusToken, nf.createNumericLiteral(S("1"))));
        return mlirGenCallThisMethod(location, text, "slice", undefined, sliceArguments, genContext);
    }

    // `Shared.count(s)` (own spec 23.1): the number of handles under rc and own, -1 under gc and none.
    ValueOrLogicalResult MLIRGenImpl::mlirGenSharedCount(mlir::Location location, CallExpression callExpression,
                                                         const GenContext &genContext)
    {
        if (callExpression->arguments.size() != 1)
        {
            emitError(location) << TSLANG_CODE(20486) << "Shared.count(handle) takes one argument";
            return mlir::failure();
        }

        auto result = mlirGen(callExpression->arguments.front(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto handle = V(result);
        // `Shared<T> | null` narrowed by `if (s)`, which keeps the union's type: unwrapped to the
        // handle, as `.value` collapses a tag-free union (mlirGenPropertyAccessExpressionBaseLogic)
        if (MLIRTypeHelper::isSharedHandleType(handle.getType()) && !isa<mlir_ts::SharedType>(handle.getType()))
        {
            auto handleType = handle.getType();
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(handleType))
            {
                handleType = optionalType.getElementType();
            }

            mlir::Type baseType;
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(handleType))
            {
                if (!mth.isUnionTypeNeedsTag(location, unionType, baseType))
                {
                    handleType = baseType;
                }
            }

            if (isa<mlir_ts::SharedType>(handleType))
            {
                CAST(handle, location, handleType, handle, genContext);
            }
        }

        if (!isa<mlir_ts::SharedType>(handle.getType()))
        {
            emitError(location) << TSLANG_CODE(20487) << "Shared.count takes a Shared<T>, not " << to_print(handle.getType());
            return mlir::failure();
        }

        return V(builder.create<mlir_ts::SharedCountOp>(location, getNumberType(), handle));
    }

    // `Shared.share(v)`: sets the shared bit of every counted block `v` reaches (ts.MarkShared), so
    // that from here on their counts change atomically and other threads may hold them. Any value:
    // one that owns no heap memory has nothing to mark. Returns nothing.
    ValueOrLogicalResult MLIRGenImpl::mlirGenSharedShare(mlir::Location location, CallExpression callExpression,
                                                         const GenContext &genContext)
    {
        if (callExpression->arguments.size() != 1)
        {
            emitError(location) << TSLANG_CODE(20488) << "Shared.share(value) takes one argument";
            return mlir::failure();
        }

        auto result = mlirGen(callExpression->arguments.front(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);

        builder.create<mlir_ts::MarkSharedOp>(location, value);

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(NewExpression newExpression, const GenContext &genContext)
    {
        llvm::SaveAndRestore<bool> notLiteralElements(castsLiteralElements, false);
        auto location = loc(newExpression);
        if (newExpression->typeArguments.size() == 0)
        {
            for (auto argument : newExpression->arguments)
            {
                givenToNewWithoutTypes.insert(argument.operator->());
            }
        }

        // 3 cases, name, index access, method call
        mlir::Type type;
        auto typeExpression = newExpression->expression;
        ////auto isNewArray = typeExpression == SyntaxKind::ElementAccessExpression && newExpression->arguments.isTextRangeEmpty();
        // Without type arguments, the type may come from the constructor's arguments or the receiver
        // (below): the generic is specialized by its defaults only when neither gives one. Done
        // first, `new Set([1, 2])` made all of Set<any> beside the Set<si32> it is.
        // `new WeakRef(x)` is the compiler's own, whatever a library declares (own spec 84)
        if (typeExpression == SyntaxKind::Identifier && MLIRHelper::getName(typeExpression.as<Identifier>()) == "WeakRef")
        {
            return mlirGenNewWeakRef(location, newExpression, genContext);
        }

        // `new WeakMap()`, `new WeakSet()`: the library's are built on the collector's weak links, which only -mm=gc has. Said
        // here, as for WeakRef's link (it was an error inside the library's code, #1973)
        if (typeExpression == SyntaxKind::Identifier && !compileOptions.needsGCRuntime())
        {
            auto name = MLIRHelper::getName(typeExpression.as<Identifier>());
            if (name == "WeakMap" || name == "WeakSet")
            {
                emitError(location) << TSLANG_CODE(20880) << "'" << name << "' holds its keys through the garbage collector's weak links, which -mm="
                                    << memoryModelName(compileOptions.memoryModel) << " does not have; it needs -mm=gc (a Map "
                                    << "keyed by the objects keeps them alive instead)";
                return mlir::failure();
            }
        }

        // -mm=own: `new Error("...", { cause: e })` of the library's errors is `new Error("...")` whose `cause` is given `e`: the
        // constructor copied it out of the options it is lent, and an `any` that holds an object can't be copied - the
        // program ended (#2113)
        if (compileOptions.memoryModel == MemoryModelOwn && typeExpression == SyntaxKind::Identifier && newExpression->arguments.size() > 1
            && newExpression->arguments.back() == SyntaxKind::ObjectLiteralExpression
            && llvm::is_contained({"Error", "TypeError", "RangeError", "SyntaxError", "URIError", "ReferenceError", "EvalError", "AggregateError"},
                                  MLIRHelper::getName(typeExpression.as<Identifier>())))
        {
            auto options = newExpression->arguments.back().as<ObjectLiteralExpression>();
            Expression cause = undefined;
            if (options->properties.size() == 1)
            {
                auto property = options->properties.front();
                if (property == SyntaxKind::PropertyAssignment && property.as<PropertyAssignment>()->name == SyntaxKind::Identifier
                    && MLIRHelper::getName(property.as<PropertyAssignment>()->name.as<Identifier>()) == "cause")
                {
                    cause = property.as<PropertyAssignment>()->initializer;
                }
                else if (property == SyntaxKind::ShorthandPropertyAssignment
                         && MLIRHelper::getName(property.as<ShorthandPropertyAssignment>()->name.as<Identifier>()) == "cause")
                {
                    cause = property.as<ShorthandPropertyAssignment>()->name.as<Expression>();
                }
            }

            auto errorType = cause ? evaluate(typeExpression, genContext) : mlir::Type();
            auto errorClass = dyn_cast_or_null<mlir_ts::ClassType>(errorType);
            if (errorClass && errorClass.getName().getValue() == MLIRHelper::getName(typeExpression.as<Identifier>()))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> arguments;
                for (size_t index = 0; index + 1 < newExpression->arguments.size(); index++)
                {
                    arguments.push_back(newExpression->arguments[index]);
                }

                auto withoutOptions = nf.createNewExpression(typeExpression, newExpression->typeArguments, arguments);
                withoutOptions->pos = newExpression->pos;
                withoutOptions->_end = newExpression->_end;
                withoutOptions->parent = newExpression->parent;
                auto made = mlirGen(withoutOptions.as<NewExpression>(), genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(made)

                SymbolTableScopeT varScope(symbolTable);
                auto errorDecl = std::make_shared<VariableDeclarationDOM>(EXPR_TEMPVAR_NAME, V(made).getType(), location);
                errorDecl->setIgnoreCapturing();
                DECLARE(errorDecl, V(made));
                auto assignment = nf.createBinaryExpression(
                    nf.createPropertyAccessExpression(nf.createIdentifier(S(EXPR_TEMPVAR_NAME)), nf.createIdentifier(S("cause"))),
                    nf.createToken(SyntaxKind::EqualsToken), cause);
                assignment->pos = newExpression->pos;
                assignment->_end = newExpression->_end;
                auto given = mlirGen(assignment.as<Expression>(), genContext);
                EXIT_IF_FAILED(given)
                return made;
            }
        }

        // `new Set("banana")`: a string is iterable by its characters, so it is `new Set([..."banana"])`, a Set<string>;
        // the string was cast to an array, which nothing makes ("cast from type string to array type", #1780)
        // `new Uint16Array(new Set([1, 2]))`, `new Uint8Array(numbers())`: of what an iterable gives, its constructors taking an
        // array, a length, another typed array or a buffer (#2172)
        auto newClassName = typeExpression == SyntaxKind::Identifier ? MLIRHelper::getName(typeExpression.as<Identifier>()) : std::string();
        auto isTypedArray = newClassName != "Array" && StringRef(newClassName).ends_with("Array") && newExpression->typeArguments.size() == 0
            && (StringRef(newClassName).starts_with("Int") || StringRef(newClassName).starts_with("Uint")
                || StringRef(newClassName).starts_with("Float") || StringRef(newClassName).starts_with("Big"));
        if ((newClassName == "Set" || newClassName == "Map" || isTypedArray)
            && newExpression->arguments.size() == 1 && newExpression->arguments[0] != SyntaxKind::SpreadElement)
        {
            if (newClassName == "Map" && newExpression->typeArguments.size() == 0)
            {
                notePairLiterals(newExpression->arguments[0]);
            }

            // (a tuple, `new Uint8Array(t)`: the array of its elements, #2975)
            auto argument = isTypedArray && onlyReadsArrays(typeExpression, true, genContext)
                ? tupleAsReadonlyArray(newExpression->arguments[0], genContext) : Expression(newExpression->arguments[0]);
            auto argumentType = evaluate(argument, genContext);
            // (`new Set(items)` of an `items?: Iterable<T>`: none, when it is not given. A name only, as it is read twice)
            auto isOptional = false;
            if (!isTypedArray && argumentType && stripParentheses(argument) == SyntaxKind::Identifier)
            {
                auto givenType = mth.stripOptionalType(argumentType);
                isOptional = givenType != argumentType && isa<mlir_ts::InterfaceType, mlir_ts::ClassType, mlir_ts::ObjectType>(givenType);
                argumentType = isOptional ? givenType : argumentType;
            }

            auto isIterable = [&]() -> bool {
                if (auto classType = dyn_cast<mlir_ts::ClassType>(argumentType))
                {
                    auto name = classType.getName().getValue();
                    return !name.starts_with("TypedArray") && !name.starts_with("ConvertingTypedArray")
                        && (bool)evaluateProperty(newExpression->arguments[0], SYMBOL_ITERATOR, genContext);
                }

                return isa<mlir_ts::ObjectType, mlir_ts::InterfaceType>(argumentType)
                    && ((bool)evaluateProperty(newExpression->arguments[0], SYMBOL_ITERATOR, genContext)
                        || (bool)evaluateProperty(newExpression->arguments[0], ITERATOR_NEXT, genContext));
            };
            // (an array of other elements too, `new Uint8Array(numbers)`: `Uint8Array.from`, which converts each)
            auto arrayType = argumentType ? dyn_cast<mlir_ts::ArrayType>(argumentType) : mlir_ts::ArrayType();
            auto iterable = isTypedArray && argumentType && isIterable();
            // (and a list with a spread, `new Uint8Array([...numbers])`, whose elements are of the type spread, #2985; a plain
            // list is made with elements of the typed array's)
            auto given = stripParentheses(argument);
            auto isPlainList = given == SyntaxKind::ArrayLiteralExpression
                && llvm::none_of(given.as<ArrayLiteralExpression>()->elements, [](auto item) { return item == SyntaxKind::SpreadElement; });
            if (iterable || (isTypedArray && arrayType && !isPlainList
                             && isa<mlir_ts::NumberType, mlir_ts::BigIntType, mlir::IntegerType, mlir::FloatType>(arrayType.getElementType())))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto source = argument;
                if (iterable)
                {
                    NodeArray<Expression> spreadItems;
                    spreadItems.push_back(nf.createSpreadElement(source));
                    auto arrayLiteral = nf.createArrayLiteralExpression(spreadItems, false);
                    arrayLiteral->pos = source->pos;
                    arrayLiteral->_end = source->_end;
                    source = arrayLiteral;
                    arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(evaluate(source, genContext));
                }

                NodeArray<Expression> arguments;
                // `new BigInt64Array(bigints)`: each given as the integer the array keeps, `from` gives numbers
                if (arrayType && isa<mlir_ts::BigIntType>(arrayType.getElementType()))
                {
                    auto placed = [&](auto node) {
                        node->pos = source->pos;
                        node->_end = source->_end;
                        return node;
                    };
                    auto name = [&]() { return placed(nf.createIdentifier(S(".bigint"))); };
                    NodeArray<ParameterDeclaration> parameters;
                    parameters.push_back(placed(nf.createParameterDeclaration(undefined, undefined, name())));
                    auto integer = placed(nf.createTypeReferenceNode(
                        placed(nf.createIdentifier(StringRef(newClassName).starts_with("BigU") ? S("u64") : S("s64")))));
                    NodeArray<Expression> mapArguments;
                    mapArguments.push_back(placed(nf.createArrowFunction(undefined, undefined, parameters, undefined,
                                                                         nf.createToken(SyntaxKind::EqualsGreaterThanToken),
                                                                         placed(nf.createTypeAssertion(integer, name())))));
                    arguments.push_back(placed(nf.createCallExpression(
                        placed(nf.createPropertyAccessExpression(source, nf.createIdentifier(S("map")))), undefined, mapArguments)));
                    auto made = placed(nf.createNewExpression(typeExpression, undefined, arguments));
                    made->parent = newExpression->parent;
                    return mlirGen(made.template as<NewExpression>(), genContext);
                }

                arguments.push_back(source);
                auto call = nf.createCallExpression(nf.createPropertyAccessExpression(typeExpression, nf.createIdentifier(S("from"))),
                                                    undefined, arguments);
                call->pos = newExpression->pos;
                call->_end = newExpression->_end;
                call->parent = newExpression->parent;
                return mlirGen(call.as<CallExpression>(), genContext);
            }

            // (and a class of the program that is iterable, #2177, and a Set or a Map: the library's constructors take an array,
            // `new Map(otherMap)` was "cast from class type to array type", #2663)
            auto ofIterableClass = [&]() {
                auto classType = argumentType ? dyn_cast<mlir_ts::ClassType>(argumentType) : mlir_ts::ClassType();
                // (and an object literal with a `[Symbol.iterator]`, or an iterator: `new Set(map.keys())`, #2250)
                // (or a generator, `new Map(pairs())`, #2388)
                auto isIterableObject = argumentType && isa<mlir_ts::ObjectType, mlir_ts::InterfaceType>(argumentType) && isIterable();
                return isIterableObject || (classType && isIterable());
            };
            if (!isTypedArray && argumentType
                && ((newClassName == "Set" && (isa<mlir_ts::StringType>(mth.stripLiteralType(argumentType))
                                               || (isa<mlir_ts::AnyType>(argumentType) && canIterateAny(location, genContext))))
                    || ofIterableClass()))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> spreadItems;
                spreadItems.push_back(nf.createSpreadElement(newExpression->arguments[0]));
                auto arrayLiteral = nf.createArrayLiteralExpression(spreadItems, false);
                arrayLiteral->pos = newExpression->arguments[0]->pos;
                arrayLiteral->_end = newExpression->arguments[0]->_end;
                NodeArray<Expression> arguments;
                if (isOptional)
                {
                    auto items = nf.createConditionalExpression(newExpression->arguments[0], nf.createToken(SyntaxKind::QuestionToken), arrayLiteral,
                                                                nf.createToken(SyntaxKind::ColonToken),
                                                                nf.createArrayLiteralExpression(NodeArray<Expression>(), false));
                    items->pos = arrayLiteral->pos;
                    items->_end = arrayLiteral->_end;
                    arguments.push_back(items);
                }
                else
                {
                    arguments.push_back(arrayLiteral);
                }

                auto ofCharacters = nf.createNewExpression(typeExpression, newExpression->typeArguments, arguments);
                ofCharacters->pos = newExpression->pos;
                ofCharacters->_end = newExpression->_end;
                ofCharacters->parent = newExpression->parent;
                return mlirGen(ofCharacters.as<NewExpression>(), genContext);
            }
        }

        // `new Array(16)` in a kernel, or for an array variable in a program with kernels (`const buf: number[] =
        // new Array(16)`): an array literal of 16 zeros (falses), as the default library's array is, which a kernel
        // makes on its thread's stack (tslang/gpu.cpp, lowerKernelObjects). The library's, of a length known when
        // it runs, the GPU cannot make: a length known only then stays the library's (an error in a kernel)
        // (the kernel known by its name too: a pass may compile the body in a function of its own, without the
        // kernel's attributes)
        auto currentFunction = genContext.funcOp;
        auto inKernel = currentFunction && (currentFunction->hasAttr("tslang.gpu_kernel") ||
                                            gpuKernelFunctions.count(currentFunction.getName().str()) ||
                                            currentFunction.getName().starts_with(".gpu_arrow_"));
        if (typeExpression == SyntaxKind::Identifier && MLIRHelper::getName(typeExpression.as<Identifier>()) == "Array" &&
            newExpression->arguments.size() == 1 && newExpression->typeArguments.size() <= 1 && genContext.funcOp &&
            (inKernel ||
             // a function a kernel may call: the same zeros, so the GPU can run it too
             (gpuProgram &&
              (newExpression->typeArguments.size() == 1 ||
               (genContext.receiverType && isa<mlir_ts::ArrayType>(genContext.receiverType))))))
        {
            mlir::Type elementType;
            if (newExpression->typeArguments.size() == 1)
            {
                elementType = getType(newExpression->typeArguments.front(), genContext);
            }
            else if (auto receiverArray = dyn_cast_or_null<mlir_ts::ArrayType>(genContext.receiverType))
            {
                elementType = receiverArray.getElementType();
            }
            else
            {
                elementType = getNumberType();
            }

            auto lengthArgument = newExpression->arguments.front();
            int64_t length = -1;
            if (lengthArgument == SyntaxKind::NumericLiteral)
            {
                auto text = convertWideToUTF8(lengthArgument.as<NumericLiteral>()->text);
                char *end = nullptr;
                auto parsed = std::strtoll(text.c_str(), &end, 10);
                if (end && *end == 0)
                {
                    length = parsed;
                }
            }

            auto isBoolean = elementType && isa<mlir_ts::BooleanType>(elementType);
            auto isNumeric = elementType && (isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType>(elementType));
            if (length >= 0 && length <= 4096 && (isBoolean || isNumeric))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> zeros;
                for (int64_t index = 0; index < length; index++)
                {
                    zeros.push_back(isBoolean ? nf.createToken(SyntaxKind::FalseKeyword).as<Expression>()
                                              : nf.createNumericLiteral(S("0")).as<Expression>());
                }

                auto arrayType = mlir_ts::ArrayType::get(elementType);
                GenContext zerosGenContext(genContext);
                zerosGenContext.clearReceiverTypes();
                zerosGenContext.receiverType = arrayType;
                auto zerosResult = mlirGen(nf.createArrayLiteralExpression(zeros), zerosGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(zerosResult)
                auto zerosValue = V(zerosResult);
                if (zerosValue.getType() != arrayType)
                {
                    CAST(zerosValue, location, arrayType, zerosValue, genContext);
                }

                return zerosValue;
            }

            if (inKernel)
            {
                emitError(location) << TSLANG_CODE(20489) << "a kernel makes an array of a constant length (`new Array<number>(16)`, at most "
                                    "4096) of numbers, integers, floats or booleans: one of a length known only "
                                    "when it runs, or of other elements, needs the CPU's heap";
                return mlir::failure();
            }
        }

        // a typed array in a kernel: the default library's, made on the CPU's heap
        if (typeExpression == SyntaxKind::Identifier && inKernel)
        {
            auto name = MLIRHelper::getName(typeExpression.as<Identifier>());
            static const std::set<std::string> typedArrays = {
                "Int8Array",   "Uint8Array",   "Uint8ClampedArray", "Int16Array",    "Uint16Array",
                "Int32Array",  "Uint32Array",  "Float16Array",      "Float32Array",  "Float64Array",
                "BigInt64Array", "BigUint64Array"};
            if (typedArrays.count(name))
            {
                emitError(location) << TSLANG_CODE(20490) << "a kernel cannot make a typed array ('" << name
                    << "' is made on the CPU's heap): make an array of a constant length, `new Array<float>(16)`, or "
                       "pass the typed array to the kernel";
                return mlir::failure();
            }
        }

        // `const c: string[] = new Array(2)`: a length, and the elements of the type it is given to (they were the
        // length's own type: "invalid cast from s32[] to string[]")
        // ...and `new Array(n).fill(v)`: of v's type (filledNewArrayType, #1980)
        auto filledType = filledNewArrayPlace.first >= 0 &&
                                  filledNewArrayPlace == std::make_pair(static_cast<int>(newExpression->pos), static_cast<int>(newExpression->_end))
                              ? filledNewArrayType
                              : mlir::Type();
        if (typeExpression == SyntaxKind::Identifier && MLIRHelper::getName(typeExpression.as<Identifier>()) == "Array" &&
            (newExpression->typeArguments.size() == 0 || filledType) && newExpression->arguments.size() == 1 &&
            newExpression->arguments.front() != SyntaxKind::SpreadElement && !symbolTable.lookup("Array").first &&
            (genContext.receiverType || filledType))
        {
            if (auto receiverArray = dyn_cast<mlir_ts::ArrayType>(filledType ? filledType : mth.stripOptionalType(genContext.receiverType)))
            {
                auto lengthType = evaluate(newExpression->arguments.front(), genContext);
                if (lengthType)
                {
                    lengthType = mth.stripLiteralType(lengthType);
                }

                // (`new Array(b.length)`: a length is an index, #2129)
                if (lengthType && isa<mlir_ts::NumberType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(lengthType))
                {
                    auto array = NewArray(location, receiverArray, newExpression->arguments, genContext);
                    // (the array `fill` is called on: its value under -mm=own, #2028)
                    if (filledType && !array.failed_or_no_value())
                    {
                        filledNewArray = V(array);
                    }

                    return array;
                }
            }
        }

        auto deferDefaults = newExpression->typeArguments.size() == 0 &&
                             (newExpression->arguments.size() > 0 || genContext.receiverType);
        auto savedErrorMessagesCount = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
        auto result = deferDefaults ? mlirGen(typeExpression, genContext)
                                    : mlirGen(typeExpression, newExpression->typeArguments, genContext);
        if (result.failed())
        {
            if (typeExpression == SyntaxKind::Identifier)
            {
                // TODO: review it, seems it should be resolved earlier
                auto name = MLIRHelper::getName(typeExpression.as<Identifier>());
                if (name == "Shared")
                {
                    // (nor is "'Shared' is a type here, not a value", shown when another error fails the module, #2068)
                    if (genContext.postponedMessages)
                    {
                        rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
                    }

                    return mlirGenNewShared(location, newExpression, genContext);
                }

                type = findEmbeddedType(location, name, newExpression->typeArguments, genContext);
                if (type)
                {
                    // the name is a type after all: "'Object' is a type here, not a value" is not this one's error
                    if (genContext.postponedMessages)
                    {
                        rollbackPostponedErrorMessages(genContext.postponedMessages, savedErrorMessagesCount);
                    }

                    result = V(builder.create<mlir_ts::TypeRefOp>(location, type));
                }
            }
        }

        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);

        // a constructor function (`function Point(x) { this.x = x; }`, `new Point(3)`) makes an object of
        // what its body assigns to `this`, which is known only at run time; a class says it ('ts.New' failed
        // verification, with a function type for the object)
        if (isa<mlir_ts::FunctionType>(value.getType()) || isa<mlir_ts::HybridFunctionType>(value.getType())
            || isa<mlir_ts::BoundFunctionType>(value.getType()))
        {
            emitError(location) << TSLANG_CODE(20491) << "'new' on a function is not supported: declare a class with a constructor";
            return mlir::failure();
        }

        // `new Object()` is an object with no fields, `{}`: `Object` names the type `object`, which has no
        // constructor of its own to call
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(value.getType());
            objectType && isa<mlir_ts::AnyType>(objectType.getStorageType()) && newExpression->arguments.size() == 0)
        {
            NodeFactory nf(NodeFactoryFlags::None);
            NodeArray<ObjectLiteralElementLike> noProperties;
            auto emptyObject = nf.createObjectLiteralExpression(noProperties, false);
            emptyObject->pos = newExpression->pos;
            emptyObject->_end = newExpression->_end;
            return mlirGen(emptyObject.as<Expression>(), genContext);
        }

        auto unspecialized = deferDefaults ? value : mlir::Value();
        MLIRValueGuard<bool> sharedElementsRefusedGuard(sharedElementsRefused);
        sharedElementsRefused = false;

        // `type Uint8Array = TypedArray<u8>`: `new Uint8Array([250])` names a class its alias already
        // gave type arguments, which neither the constructor's arguments nor the receiver override.
        // Inferred from the arguments, it was a TypedArray<s32>.
        auto namesSpecializedAlias = [&](mlir_ts::ClassType classType) {
            if (getGenericClassInfoByFullName(classType.getName().getValue()))
            {
                // the generic class itself
                return false;
            }

            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (!classInfo || !classInfo->originClassType)
            {
                return false;
            }

            auto genericClassInfo = getGenericClassInfoByFullName(classInfo->originClassType.getName().getValue());
            StringRef name;
            if (typeExpression == SyntaxKind::Identifier)
            {
                name = MLIRHelper::getName(typeExpression.as<Identifier>(), stringAllocator);
            }
            else if (typeExpression == SyntaxKind::PropertyAccessExpression)
            {
                name = MLIRHelper::getName(typeExpression.as<PropertyAccessExpression>()->name, stringAllocator);
            }

            return genericClassInfo && !name.empty() && name != genericClassInfo->name;
        };

        auto classOfType = dyn_cast<mlir_ts::ClassType>(value.getType());
        // (`new C(t)` as a call is)
        auto writtenArguments = newExpression->arguments;
        NodeArray<Expression> givenArguments;
        auto restoreArguments = llvm::make_scope_exit([&]() {
            putBackWritten(newExpression->arguments, writtenArguments, givenArguments); });
        if (classOfType && writtenArguments.size() > 0 && onlyReadsArrays(newExpression->expression, true, genContext))
        {
            NodeArray<Expression> arrays;
            for (auto argument : writtenArguments)
            {
                arrays.push_back(tupleAsReadonlyArray(argument, genContext));
            }

            arrays.pos = writtenArguments.pos;
            arrays._end = writtenArguments._end;
            givenArguments = arrays;
            newExpression->arguments = arrays;
        }
        else if (classOfType && writtenArguments.size() > 0)
        {
            std::optional<ReadonlyArrayParameters> parameters;
            if (auto genericClassInfo = getGenericClassInfoByFullName(classOfType.getName().getValue());
                genericClassInfo && genericClassInfo->classDeclaration)
            {
                for (auto member : genericClassInfo->classDeclaration->members)
                {
                    if (member == SyntaxKind::Constructor)
                    {
                        parameters = readonlyArrayParametersOf(member.as<ConstructorDeclaration>()->parameters);
                    }
                }
            }

            for (auto classInfo = getClassInfoByFullName(classOfType.getName().getValue()); classInfo && !parameters;
                 classInfo = classInfo->baseClasses.empty() ? ClassInfo::TypePtr() : classInfo->baseClasses.front())
            {
                if (auto index = classInfo->getMethodIndex(CONSTRUCTOR_NAME); index >= 0)
                {
                    auto found = readonlyArrayParameters.find(classInfo->methods[index].funcName);
                    if (found != readonlyArrayParameters.end())
                    {
                        parameters = found->getValue();
                    }

                    break;
                }
            }

            if (auto arrays = parameters ? tuplesAsReadonlyArrays(*parameters, writtenArguments, genContext)
                                         : std::optional<NodeArray<Expression>>())
            {
                givenArguments = *arrays;
                newExpression->arguments = *arrays;
            }
        }

        auto inferTypeArguments = newExpression->typeArguments.size() == 0 && !(classOfType && namesSpecializedAlias(classOfType));
        if (!inferTypeArguments)
        {
            unspecialized = mlir::Value();
        }

        // `new Set([2, 4, 6, 8])`: a generic class written without type arguments takes them from
        // its constructor's arguments (see inferClassTypeFromConstructorArguments). Ahead of the
        // receiver below, which overrides it: `const s: Set<number> = new Set([1, 2])` is Set<number>.
        // With none (`new SS()`), a type parameter is `any` (inferClassTypeFromConstructorArguments) - not for `new this()`,
        // which the class makes itself (its `..new`): in a generic class that is the class being instantiated, and given
        // `any` it made a `Box<any>` no one asked for (a library's declarations then named `!ts.any`).
        if (inferTypeArguments
            && (newExpression->arguments.size() > 0 || newExpression->expression != SyntaxKind::ThisKeyword))
        {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(value.getType()))
            {
                // the generic itself, or its specialization by the defaults
                auto genericClassInfo = getGenericClassInfoByFullName(classType.getName().getValue());
                if (!genericClassInfo)
                {
                    if (auto classInfo = getClassInfoByFullName(classType.getName().getValue());
                        classInfo && classInfo->originClassType)
                    {
                        genericClassInfo = getGenericClassInfoByFullName(classInfo->originClassType.getName().getValue());
                    }
                }

                if (genericClassInfo)
                {
                    for (auto member : genericClassInfo->classDeclaration->members)
                    {
                        if (member == SyntaxKind::Constructor)
                        {
                            noteTupleLiteralsGiven(member.as<ConstructorDeclaration>()->parameters, newExpression->arguments);
                        }
                    }

                    if (auto inferredClassType = inferClassTypeFromConstructorArguments(
                            location, genericClassInfo, newExpression->arguments, genContext))
                    {
                        inferredClassType = instanceOfNumbers(location, newExpression, genericClassInfo, inferredClassType, genContext);
                        value = builder.create<mlir_ts::ClassRefOp>(
                            location, inferredClassType,
                            mlir::FlatSymbolRefAttr::get(builder.getContext(), inferredClassType.getName().getValue()));
                    }
                }
            }
        }

        // the inferred type arguments were refused (checkSharedElements): already reported
        if (sharedElementsRefused)
        {
            return mlir::failure();
        }

        // `const m: Map<string, number[]> = new Map()`: a generic class written without type
        // arguments takes them from the type it is given to, when that is the same class. Its
        // type parameter defaults (`Map<K = any, V = any>`) made Map<any, any> otherwise, a
        // different layout, and the cast to the declared type crashed at run time.
        if (inferTypeArguments && genContext.receiverType)
        {
            if (auto classType = dyn_cast<mlir_ts::ClassType>(value.getType()))
            {
                // the generic itself, or its specialization by the defaults
                auto genericClassType = mlir_ts::ClassType();
                if (getGenericClassInfoByFullName(classType.getName().getValue()))
                {
                    genericClassType = classType;
                }
                else if (auto classInfo = getClassInfoByFullName(classType.getName().getValue()))
                {
                    genericClassType = classInfo->originClassType;
                }

                // `const r: Repo<X> = new MemRepo()` of a `class MemRepo<T> implements Repo<T>`: T is X, the receiver's
                // argument where the class gives its own parameter to the interface (#1839; it was made for T's constraint,
                // another layout)
                auto receiverInterfaceType = dyn_cast<mlir_ts::InterfaceType>(mth.stripOptionalType(genContext.receiverType));
                auto genericClassInfo = genericClassType ? getGenericClassInfoByFullName(genericClassType.getName().getValue())
                                                         : GenericClassInfo::TypePtr();
                auto receiverInterfaceInfo = receiverInterfaceType ? getInterfaceInfoByFullName(receiverInterfaceType.getName().getValue())
                                                                   : InterfaceInfo::TypePtr();
                // (`const o: Opt<number> = new Some(2)` of a `class Some<T> extends Opt<T>` too: a Some<s32>, made for the
                // argument alone, is no Opt<number>, #3021)
                auto receiverBaseInfo = ClassInfo::TypePtr();
                if (auto receiverBaseType = dyn_cast<mlir_ts::ClassType>(mth.stripOptionalType(genContext.receiverType)))
                {
                    receiverBaseInfo = getClassInfoByFullName(receiverBaseType.getName().getValue());
                }

                std::string receiverOrigin;
                SmallVector<mlir::Type> receiverArgs;
                if (receiverInterfaceInfo && receiverInterfaceInfo->originInterfaceType)
                {
                    receiverOrigin = receiverInterfaceInfo->originInterfaceType.getName().getValue().str();
                    receiverArgs.assign(receiverInterfaceInfo->typeArgs.begin(), receiverInterfaceInfo->typeArgs.end());
                }
                else if (receiverBaseInfo && receiverBaseInfo->originClassType && receiverBaseInfo->originClassType != genericClassType)
                {
                    receiverOrigin = receiverBaseInfo->originClassType.getName().getValue().str();
                    if (auto receiverGenericInfo = getGenericClassInfoByFullName(receiverOrigin))
                    {
                        for (auto &typeParam : receiverGenericInfo->typeParams)
                        {
                            auto found = receiverBaseInfo->typeParamsWithArgs.find(typeParam->getName());
                            receiverArgs.push_back(found != receiverBaseInfo->typeParamsWithArgs.end() ? found->getValue().second : mlir::Type());
                        }
                    }
                }

                if (genericClassInfo && genericClassInfo->classDeclaration && !receiverArgs.empty())
                {
                    llvm::StringMap<mlir::Type> classArgs;
                    typeArgumentsForReceiver(genericClassInfo->name, genericClassInfo->classDeclaration->heritageClauses,
                                             receiverOrigin, receiverArgs, classArgs, 0);
                    // (what only the arguments say: `class Pair<A, T> extends Box<T>`)
                    if (auto argumentsInfo = classArgs.empty() || genericClassType == classType
                            ? ClassInfo::TypePtr() : getClassInfoByFullName(classType.getName().getValue()))
                    {
                        for (auto &given : argumentsInfo->typeParamsWithArgs)
                        {
                            if (given.getValue().second)
                            {
                                classArgs.try_emplace(given.getKey(), given.getValue().second);
                            }
                        }
                    }

                    auto allGiven = !genericClassInfo->typeParams.empty()
                        && llvm::all_of(genericClassInfo->typeParams, [&](auto &typeParam) { return classArgs.count(typeParam->getName()); });
                    if (allGiven)
                    {
                        NodeFactory nf(NodeFactoryFlags::None);
                        GenContext argsGenContext(genContext);
                        NodeArray<TypeNode> typeArgumentNodes;
                        for (auto [index, typeParam] : llvm::enumerate(genericClassInfo->typeParams))
                        {
                            auto alias = ".NEW_RECEIVER_ARG" + std::to_string(index);
                            argsGenContext.typeAliasMap.insert_or_assign(alias, classArgs[typeParam->getName()]);
                            typeArgumentNodes.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
                        }

                        auto specialized = mlirGen(typeExpression, typeArgumentNodes, argsGenContext);
                        if (!specialized.failed() && V(specialized))
                        {
                            value = V(specialized);
                        }
                    }
                }

                auto receiverClassType = dyn_cast<mlir_ts::ClassType>(mth.stripOptionalType(genContext.receiverType));
                if (genericClassType && receiverClassType && receiverClassType != classType)
                {
                    auto receiverClassInfo = getClassInfoByFullName(receiverClassType.getName().getValue());
                    if (receiverClassInfo && receiverClassInfo->originClassType == genericClassType)
                    {
                        // specialized as `new Box<number>(5)` is: a class made for a type only (a function's return type,
                        // `function mk(): Box<number> { return new Box(5); }`) has no constructor yet, "'Box<number>.constructor'
                        // does not reference a valid function"
                        auto specializedValue = mlir::Value();
                        if (genericClassInfo && !genericClassInfo->typeParams.empty()
                            && llvm::all_of(genericClassInfo->typeParams, [&](auto &typeParam) {
                                   auto found = receiverClassInfo->typeParamsWithArgs.find(typeParam->getName());
                                   return found != receiverClassInfo->typeParamsWithArgs.end() && found->getValue().second;
                               }))
                        {
                            NodeFactory nf(NodeFactoryFlags::None);
                            GenContext argsGenContext(genContext);
                            NodeArray<TypeNode> typeArgumentNodes;
                            for (auto [index, typeParam] : llvm::enumerate(genericClassInfo->typeParams))
                            {
                                auto alias = ".NEW_RECEIVER_CLASS_ARG" + std::to_string(index);
                                argsGenContext.typeAliasMap.insert_or_assign(
                                    alias, receiverClassInfo->typeParamsWithArgs.find(typeParam->getName())->getValue().second);
                                typeArgumentNodes.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
                            }

                            auto specialized = mlirGen(typeExpression, typeArgumentNodes, argsGenContext);
                            if (!specialized.failed() && V(specialized) && V(specialized).getType() == receiverClassType)
                            {
                                specializedValue = V(specialized);
                            }
                        }

                        value = specializedValue ? specializedValue
                                                 : builder.create<mlir_ts::ClassRefOp>(
                                                       location, receiverClassType,
                                                       mlir::FlatSymbolRefAttr::get(builder.getContext(), receiverClassType.getName().getValue()))
                                                       .getResult();
                    }
                }
            }
        }

        // neither gave the type: the defaults, as without the deferral
        if (unspecialized && value == unspecialized)
        {
            SmallVector<mlir::Value, 4> emptyOperands;
            auto specialized = mlirGenSpecialized(location, value, newExpression->typeArguments, emptyOperands, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(specialized)
            value = V(specialized);
        }

        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(value.getType()))
        {
            return NewArray(location, arrayType, newExpression->arguments, genContext);
        }

#ifdef ARRAY_TYPE_AS_ARRAY_CLASS
        // to support custom Array<T>
        if (auto classType = dyn_cast<mlir_ts::ClassType>(value.getType()))
        {
            if (newExpression->typeArguments > 0 && classType.getName().getValue().starts_with("Array<"))
            {
                auto arrayType = findEmbeddedType(location, "Array", newExpression->typeArguments, genContext);
                if (arrayType)
                {
                    return NewArray(location, arrayType, newExpression->arguments, genContext);
                }
            }
        }
#endif        

        if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(value.getType()))
        {
            return NewClassInstanceByCallingNewCtor(location, value, newExpression->arguments, newExpression->typeArguments, genContext);
        }

        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(value.getType()))
        {
            auto newCtorMethod = evaluateProperty(location, value, NEW_CTOR_METHOD_NAME, genContext);
            if (newCtorMethod)
            {
                return NewClassInstanceByCallingNewCtor(location, value, newExpression->arguments, newExpression->typeArguments, genContext);
            }
        }

        // default - class instance
        auto suppressConstructorCall = (newExpression->internalFlags & InternalFlags::SuppressConstructorCall) ==
                                        InternalFlags::SuppressConstructorCall;

        return NewClassInstance(location, value, newExpression->arguments, newExpression->typeArguments, suppressConstructorCall, genContext);
    }

    // `new Shared(x)` (own spec 23): T is the type argument, else the receiver's, else x's.
    ValueOrLogicalResult MLIRGenImpl::mlirGenNewShared(mlir::Location location, NewExpression newExpression,
                                                       const GenContext &genContext)
    {
        if (newExpression->arguments.size() != 1)
        {
            emitError(location) << TSLANG_CODE(20492) << "new Shared(value) takes one argument";
            return mlir::failure();
        }

        if (newExpression->typeArguments.size() > 1)
        {
            emitError(location) << TSLANG_CODE(20493) << "Shared<T> takes one type argument";
            return mlir::failure();
        }

        mlir::Type elementType;
        if (newExpression->typeArguments.size() == 1)
        {
            elementType = getType(newExpression->typeArguments.front(), genContext);
            if (!elementType)
            {
                return mlir::failure();
            }
        }
        else if (auto receiver = mlir::dyn_cast_or_null<mlir_ts::SharedType>(genContext.receiverType))
        {
            elementType = receiver.getElementType();
        }

        // the value is given T as its receiver, not the handle's type
        GenContext valueGenContext(genContext);
        valueGenContext.clearReceiverTypes();
        valueGenContext.receiverType = elementType;

        auto result = mlirGen(newExpression->arguments.front(), valueGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);

        if (!elementType)
        {
            elementType = mth.wideStorageType(value.getType());
        }

        CAST_A(stored, location, elementType, value, genContext);
        // the block owns what it holds, as an array literal owns its elements
        mlirGenRetainCaptured(location, mlir::ValueRange{stored});
        auto handle = builder.create<mlir_ts::SharedNewOp>(location, mlir_ts::SharedType::get(elementType), stored);
        markFreshBlockOwned(location, handle);
        return V(handle);
    }

    // `new WeakRef(x)` (own spec 84): T is the type argument, else the receiver's, else x's. gc
    // takes any object; own and none a class object, whose header holds the weak count under own.
    ValueOrLogicalResult MLIRGenImpl::mlirGenNewWeakRef(mlir::Location location, NewExpression newExpression,
                                                        const GenContext &genContext)
    {
        if (compileOptions.isRefCounted())
        {
            emitError(location) << TSLANG_CODE(20494) << "WeakRef is not supported under -mm=rc; use -mm=gc, -mm=own or -mm=none";
            return mlir::failure();
        }

        if (newExpression->arguments.size() != 1 || newExpression->typeArguments.size() > 1)
        {
            emitError(location) << TSLANG_CODE(20495) << "new WeakRef(target) takes one argument and one type argument";
            return mlir::failure();
        }

        mlir::Type elementType;
        if (newExpression->typeArguments.size() == 1)
        {
            elementType = getType(newExpression->typeArguments.front(), genContext);
            if (!elementType)
            {
                return mlir::failure();
            }
        }
        else if (auto receiver = genContext.receiverType
                                     ? mlir::dyn_cast<mlir_ts::WeakRefType>(mth.stripOptionalType(NonNullableTypes(genContext.receiverType)))
                                     : mlir_ts::WeakRefType())
        {
            elementType = receiver.getElementType();
        }

        GenContext valueGenContext(genContext);
        valueGenContext.clearReceiverTypes();
        valueGenContext.receiverType = elementType;

        auto result = mlirGen(newExpression->arguments.front(), valueGenContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);

        // T is the target's type without null: TypeScript reads `n` as `Node` after
        // `let n: Node | null = new Node()`, where this compiler keeps the declared type. A null
        // target makes a WeakRef whose deref() gives undefined (the copy, the release and deref
        // all test for null).
        if (!elementType)
        {
            elementType = mth.wideStorageType(mth.stripOptionalType(NonNullableTypes(value.getType())));
        }

        // a class object, or one a test narrowed out of `C | null` (`if (m) new WeakRef(m)`)
        auto isClass = mlir::isa<mlir_ts::ClassType>(elementType) &&
                       mlir::isa<mlir_ts::ClassType>(mth.stripOptionalType(NonNullableTypes(value.getType())));
        if (!compileOptions.needsGCRuntime() && !isClass)
        {
            emitError(location) << TSLANG_CODE(20496) << "WeakRef needs a class object";
            return mlir::failure();
        }

        CAST_A(target, location, elementType, value, genContext);
        auto weakRef = builder.create<mlir_ts::WeakRefNewOp>(location, mlir_ts::WeakRefType::get(elementType), target, mlir::StringAttr());
        // born with no weak count, as a Shared block with no count: the retain this adds is the first
        markFreshBlockOwned(location, weakRef);
        return V(weakRef);
    }

    // `w.deref()`: an optional of the target; `w?.deref()` on a WeakRef that may be null or
    // undefined is the empty optional then.
    ValueOrLogicalResult MLIRGenImpl::mlirGenWeakRefDeref(mlir::Location location, PropertyAccessExpression access,
                                                          const GenContext &genContext)
    {
        auto result = mlirGen(access->expression.as<Expression>(), genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);

        auto weakRefType = mlir::dyn_cast<mlir_ts::WeakRefType>(value.getType());
        auto deref = [&](mlir::Value weakRef) -> ValueOrLogicalResult {
            auto type = mlir::cast<mlir_ts::WeakRefType>(weakRef.getType());
            return V(builder.create<mlir_ts::WeakRefDerefOp>(location, mlir_ts::OptionalType::get(type.getElementType()), weakRef));
        };

        if (weakRefType)
        {
            return deref(value);
        }

        // a WeakRef that may be null or undefined
        auto nonNullType = mth.stripOptionalType(NonNullableTypes(value.getType()));
        weakRefType = mlir::dyn_cast<mlir_ts::WeakRefType>(nonNullType);
        if (!weakRefType)
        {
            emitError(location) << TSLANG_CODE(20497) << "deref() of a value that is no WeakRef";
            return mlir::failure();
        }

        CAST_A(condValue, location, getBooleanType(), value, genContext);
        return conditionalValue(location, condValue,
            [&]() -> ValueOrLogicalResult {
                CAST_A(weakRef, location, weakRefType, value, genContext);
                return deref(weakRef);
            },
            [&](mlir::Type trueValueType) {
                return ValueOrLogicalResult(builder.create<mlir_ts::OptionalUndefOp>(location, trueValueType));
            });
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(DeleteExpression deleteExpression, const GenContext &genContext)
    {

        auto location = loc(deleteExpression);

        if (auto deleted = mlirGenDictionaryDelete(location, deleteExpression->expression, genContext))
        {
            return *deleted;
        }

        if (auto deleted = mlirGenAnyDelete(location, deleteExpression->expression, genContext))
        {
            return *deleted;
        }

        auto result = mlirGen(deleteExpression->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto expr = V(result);
        if (mlir::failed(checkReadonlyFieldAssignment(location, expr, genContext, /*deleting=*/true)))
        {
            return mlir::failure();
        }

        // what the expression named, before an array is turned into a reference to its elements
        auto place = expr;

        if (!isa<mlir_ts::RefType>(expr.getType()) && !isa<mlir_ts::ValueRefType>(expr.getType()) &&
            !isa<mlir_ts::ClassType>(expr.getType()))
        {
            if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(expr.getType()))
            {
                CAST(expr, location, mlir_ts::RefType::get(arrayType.getElementType()), expr, genContext);
            }
            else if (deleteExpression->expression == SyntaxKind::Identifier)
            {
                // `delete n` of a local holding a number: nothing to free (a class instance, an
                // array or a value made by `new`, which can be freed, took the paths above)
                emitError(location) << TSLANG_CODE(20498) << "The operand of a 'delete' operator must be a property reference";
                return mlir::failure();
            }
            else
            {
                // e.g. `delete obj.a` where `a` is a plain, non-optional field of a value-tuple
                // object literal - confirmed via repro. Real TypeScript itself rejects this
                // (TS2790: "The operand of a 'delete' operator must be optional"), since deleting
                // a required property doesn't type-check; this compiler doesn't enforce that
                // check, so it fell through to here instead. There's also no way to actually
                // "delete" a field from this compiler's fixed-layout value tuple regardless
                // (unlike a real heap object) - fail cleanly rather than crash.
                // an optional one (`delete users[0].email`, `delete cfg.port`, a member of an interface) is left `undefined`, as
                // one not given is: its optional value says so, and `in`, JSON.stringify and Object.keys leave it out (#2055)
                auto deletedType = dyn_cast<mlir_ts::OptionalType>(expr.getType());
                if (deletedType
                    && (deleteExpression->expression == SyntaxKind::PropertyAccessExpression
                        || deleteExpression->expression == SyntaxKind::ElementAccessExpression))
                {
                    NodeFactory nf(NodeFactoryFlags::None);
                    auto cleared = nf.createBinaryExpression(deleteExpression->expression.as<Expression>(), nf.createToken(SyntaxKind::EqualsToken),
                                                             nf.createIdentifier(S(UNDEFINED_NAME)));
                    cleared->pos = deleteExpression->pos;
                    cleared->_end = deleteExpression->_end;
                    auto assigned = mlirGen(cleared.as<Expression>(), genContext);
                    return assigned.failed() ? mlir::failure() : mlir::success();
                }

                emitError(location) << TSLANG_CODE(20499) << "the operand of a 'delete' operator must be optional";
                return mlir::failure();
            }
        }

        // -mm=own: `delete` ends the owner the expression names, and only an owner can be ended. There is no
        // ts.Delete: a local or a field that owns its value is released and cleared the way an assignment
        // releases what it replaces, which the ownership passes already follow - what was moved out of the local
        // is not freed, a borrow of it ends, and a caller learns the function may drop. A value no storage holds
        // (`delete new C()`, or a `const` the compiler kept as a value) is released where its block ends, as it
        // would have been. Anything else - a parameter, a local that owns nothing, a value read out of another
        // owner - belongs to someone who would free it again.
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            // a discovery run marks no value as carrying a reference, so it cannot tell whose the value is
            if (genContext.dummyRun)
            {
                return mlir::success();
            }

            // `new` of a number (`new (TypeOf<1>)()`) is a box nothing counts and nothing releases at a scope end:
            // `delete` frees it outright, as under rc. Left to the end of its block it was never freed: a `const`
            // kept alive by its debug variable (--di) leaked one box per call.
            if (isa<mlir_ts::ValueRefType>(place.getType()))
            {
                builder.create<mlir_ts::DeleteOp>(location, place);
                return mlir::success();
            }

            // ...and any other value that owns no block has no owner to end
            if (!mth.ownsHeapMemory(location, place.getType()) || producesOwnedReferenceAtLastUse(place))
            {
                return mlir::success();
            }

            MLIRCodeLogic mcl(builder, compileOptions);
            auto reference = mcl.GetReferenceFromValue(location, place);
            if (!reference || !isOwningSlot(location, reference))
            {
                emitError(location) << TSLANG_CODE(20500) << "'delete' of a value this function does not own: under -mm=own only a local or a field "
                                    "that owns its value can be deleted";
                return mlir::failure();
            }

            auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
            auto clearedResult = cast(location, place.getType(), nullValue, genContext, /*disableStrictNullCheck*/ true);
            EXIT_IF_FAILED_OR_NO_VALUE(clearedResult)
            auto saved = mlirGenSaveLogicOneItem(location, place, V(clearedResult), genContext);
            EXIT_IF_FAILED(saved)
            return mlir::success();
        }

        auto deleteOp = builder.create<mlir_ts::DeleteOp>(location, expr);

        // Under reference counting `delete` gives up the reference the expression named, so the
        // storage that named it has to stop holding one. Otherwise the release that storage
        // gets anyway - scope exit for a local, the instance's release routine for a field -
        // runs a second time against a block this already let go of, and the second one lands
        // wherever the allocator has since put that memory. Whether that faults depends on what
        // was allocated in between, which is why `00class_static.ts` needed two `print` calls
        // between the delete and the end of the function to show it.
        if (compileOptions.tracksOwnership())
        {
            // `delete new C()` and `delete c`, where `c` is a `const` the compiler kept as a
            // value rather than storage: the reference is one nobody has claimed, and §9.30
            // releases those at the end of the block. This is the claim.
            if (producesOwnedReferenceAtLastUse(expr))
            {
                // ...only where the delete runs whenever the value's block does. In a branch (`if (c) delete x;` of a
                // `const x = new C()`) the path that does not delete still needs the end-of-block release, and the
                // consumed mark took it from every path: under rc the object leaked wherever the branch was not
                // taken. There the delete gives up a count of its own instead.
                auto *definingOp = expr.getDefiningOp();
                if (compileOptions.isRefCounted() && definingOp && definingOp->getBlock() != deleteOp->getBlock())
                {
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    builder.setInsertionPoint(deleteOp);
                    builder.create<mlir_ts::RetainOp>(location, expr);
                }
                else
                {
                    consumeOwnedReference(expr);
                }
            }

            // And the other way the same reference gets released twice: a variable with real
            // storage is deleted through a load of its slot, and the slot is released again on
            // the way out. `ts.Delete` then `ts.ReleaseSlot` on the same slot is visible in the
            // dialect for `let c = new C(); delete c;`. Storing null is what makes the second
            // one a no-operation - every release routine checks its pointer first. This is a
            // raw store on purpose: the assignment path would retain and release around it.
            MLIRCodeLogic mcl(builder, compileOptions);
            auto reference = mcl.GetReferenceFromValue(location, expr);
            if (reference && isOwningSlot(location, reference))
            {
                auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                // not a null the program stores, so no strict-null check: it failed this cast for
                // `let c = new C()`, and the store was never made
                auto clearedResult = cast(location, expr.getType(), nullValue, genContext, /*disableStrictNullCheck*/ true);
                EXIT_IF_FAILED_OR_NO_VALUE(clearedResult)
                auto clearedValue = V(clearedResult);
                builder.create<mlir_ts::StoreOp>(location, clearedValue, reference);
            }
        }

        return mlir::success();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(VoidExpression voidExpression, const GenContext &genContext)
    {

        auto location = loc(voidExpression);

        auto result = mlirGen(voidExpression->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto expr = V(result);

        auto value = getUndefined(location);

        return value;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(TypeOfExpression typeOfExpression, const GenContext &genContext)
    {
        auto location = loc(typeOfExpression);
        markTested(typeOfExpression->expression);

        auto result = mlirGen(typeOfExpression->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto resultValue = V(result);
        // auto typeOfValue = builder.create<mlir_ts::TypeOfOp>(location, getStringType(), resultValue);
        // return V(typeOfValue);

        // `typeof x` of a value narrowed to nothing: the code is never reached, and it is some string
        if (isa<mlir_ts::NeverType>(resultValue.getType()))
        {
            return V(builder.create<mlir_ts::UndefOp>(location, getStringType()));
        }

        // `typeof s[i]` past the end of the string (not in a helper of tslang's own, which asks it for the type "char")
        if (mayBeMissingCharacter(resultValue) && !isInHelperSource(location, genContext))
        {
            resultValue = characterOrUndefined(location, resultValue);
        }

        // needed to use optimizers
        TypeOfOpHelper toh(builder);
        auto typeOfValue = toh.typeOfLogic(location, resultValue, resultValue.getType(), compileOptions,
                                           /*asksNull*/ !isInHelperSource(location, genContext));
        return typeOfValue;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(NonNullExpression nonNullExpression, const GenContext &genContext)
    {
        // a callee (CalleeNonNull): an optional function read out, a missing one a TypeError (an optional interface
        // method read so by InterfaceFieldAccess, which leaves the optional it read for the check)
        auto callee = !!(nonNullExpression->internalFlags & InternalFlags::CalleeNonNull);
        MLIRValueGuard<bool> uncheckedGuard(uncheckedOptionalMember, callee || uncheckedOptionalMember);
        MLIRValueGuard<mlir::Value> readGuard(uncheckedOptionalRead, mlir::Value());
        auto result = mlirGen(nonNullExpression->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto value = V(result);

        // `x!` of a `T | null | undefined`: a `T | undefined`, as `x!` of one is, with no value for a null. The union in it was
        // left, which has no element (`x![1]`) and is no function to call
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(value.getType()))
        {
            auto unionType = dyn_cast<mlir_ts::UnionType>(optionalType.getElementType());
            if (unionType && unionType.getTypes().size() == 2 && llvm::any_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::NullType>))
            {
                auto location = loc(nonNullExpression);
                auto memberType = *llvm::find_if_not(unionType.getTypes(), llvm::IsaPred<mlir_ts::NullType>);
                mlir::Type storedType;
                auto needsTag = mth.isUnionTypeNeedsTag(location, unionType, storedType);
                if (needsTag || storedType == memberType)
                {
                    auto isThere = mlirGenBinaryValues(location, SyntaxKind::ExclamationEqualsToken, value,
                                                       builder.create<mlir_ts::NullOp>(location, getNullType()), genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(isThere)
                    auto present = optionalValueOrUndefined(
                        location, V(isThere),
                        [&](auto genContext) -> ValueOrLogicalResult {
                            mlir::Value held = builder.create<mlir_ts::ValueOp>(location, unionType, value);
                            return needsTag ? V(builder.create<mlir_ts::GetValueFromUnionOp>(location, memberType, held))
                                            : V(builder.create<mlir_ts::CastOp>(location, memberType, held));
                        },
                        genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(present)
                    value = V(present);
                }
            }
        }

        if (callee)
        {
            auto optionalType = dyn_cast<mlir_ts::OptionalType>(value.getType());
            auto checked = uncheckedOptionalRead ? uncheckedOptionalRead : optionalType ? value : mlir::Value();
            if (checked && mth.isAnyFunctionType(optionalType ? optionalType.getElementType() : value.getType()))
            {
                if (mlir::failed(mlirGenFunctionValuePresent(loc(nonNullExpression), checked, genContext)))
                {
                    return mlir::failure();
                }

                if (optionalType)
                {
                    return V(builder.create<mlir_ts::ValueOp>(loc(nonNullExpression), optionalType.getElementType(), value));
                }

                return value;
            }
        }

        // `null!` (and `undefined!`): `never`, as TypeScript types it - a value of every type (`null! as P`,
        // `let v = null!; equal(v as B, ...)`), a declaration's trick. It was the null, which strict null mode does not
        // give a type that holds none ("can't cast from 'null' to '{name:string}'"). Its value is still the null
        // pointer, or zero, the cast of a `never` makes (castNever)
        if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(value.getType()))
        {
            return V(builder.create<mlir_ts::UndefOp>(loc(nonNullExpression), mlir_ts::NeverType::get(builder.getContext())));
        }

        // `n!` of a `number | null` (a union with a tag, one member and null) is that member, read out
        // unchecked - the way a narrowing reads it. Left a union, it was cast to the member as any
        // union is, and null is not a number.
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(value.getType()))
        {
            SmallVector<mlir::Type> members;
            llvm::copy_if(unionType.getTypes(), std::back_inserter(members),
                [](mlir::Type member) { return !isa<mlir_ts::NullType>(member); });
            if (members.size() == 1 && members.size() != unionType.getTypes().size())
            {
                mlir::Type baseType;
                if (mth.isUnionTypeNeedsTag(loc(nonNullExpression), unionType, baseType))
                {
                    return V(builder.create<mlir_ts::GetValueFromUnionOp>(loc(nonNullExpression), members.front(), value));
                }

                // ...and of a `string | null`, whose null is the pointer itself, the same pointer: left a union, `s.length + s`
                // of a `const s = w!` was the number alone (#2396), and `Object.keys(r)` of a Record was refused (#2397)
                if (baseType == members.front())
                {
                    return V(builder.create<mlir_ts::CastOp>(loc(nonNullExpression), baseType, value));
                }
            }
        }

        return value;
    }

    // `a?.b.c`: once a `?.` meets null or undefined, TypeScript skips the whole rest of its chain, and
    // the chain is undefined. A link reads only the link before it, so `.c` read `a?.b`'s undefined:
    // `.c` of a missing @value type threw, of a missing type literal read 0. So a link of a chain (`.c`,
    // `[i]`, `.m()`, `!`) that is not a `?.` itself and has one below it is made whole here
    // (mlirGenOptionalChain): this is the object of the nearest `?.` below it (`a`), or none.
    // Made on that object (optionalChainObjects), the chain is a chain as before.
    Expression MLIRGenImpl::optionalChainObject(Expression expressionAST)
    {
        // (an absent expression - `for (;;)` - is made as an empty one)
        if (!expressionAST || (expressionAST->flags & NodeFlags::OptionalChain) != NodeFlags::OptionalChain)
        {
            return undefined;
        }

        // whether a link has a `?.`, and its object; a node of any other kind ends the chain
        auto linkOf = [](Node link, Expression &object) -> std::optional<bool> {
            switch ((SyntaxKind)link)
            {
            case SyntaxKind::PropertyAccessExpression:
                object = link.as<PropertyAccessExpression>()->expression;
                return !!link.as<PropertyAccessExpression>()->questionDotToken;
            case SyntaxKind::ElementAccessExpression:
                object = link.as<ElementAccessExpression>()->expression;
                return !!link.as<ElementAccessExpression>()->questionDotToken;
            case SyntaxKind::CallExpression:
                object = link.as<CallExpression>()->expression;
                return !!link.as<CallExpression>()->questionDotToken;
            case SyntaxKind::NonNullExpression:
                object = link.as<NonNullExpression>()->expression;
                return false;
            default:
                return std::nullopt;
            }
        };

        Node link = expressionAST;
        Expression object;
        for (;;)
        {
            if ((link->flags & NodeFlags::OptionalChain) != NodeFlags::OptionalChain)
            {
                return undefined;
            }

            auto hasQuestionDot = linkOf(link, object);
            if (!hasQuestionDot)
            {
                return undefined;
            }

            if (*hasQuestionDot)
            {
                break;
            }

            link = object;
        }

        // a call's `?.()` gives undefined of a function that is not there: what is after it (`f.b?.()[0]`, `f.b?.().n`) is
        // made on what the call gives, only where that is there (it was read of a missing one: 0, or a crash)
        if (link != expressionAST && link == SyntaxKind::CallExpression)
        {
            object = link.as<Expression>();
        }

        // a `?.` link tests its object itself (mlirGenPropertyAccessExpressionLogic, the element access);
        // and a chain being made on its object already is a chain as before
        if (link == expressionAST || optionalChainObjects.count(optionalChainKey(object)))
        {
            return undefined;
        }

        return object;
    }

    // ...made whole: the object of the nearest `?.` is read once and tested as that `?.` tests it, the
    // chain is made on the value read only when it is there, as an optional, and is undefined when not;
    // a chain that ends in a call of a void function (`c?.m.print()`) is only made when it is there.
    // The `?.` tests it again, which is the chain as it was made before.
    ValueOrLogicalResult MLIRGenImpl::mlirGenOptionalChain(Expression chainAST, Expression questionDotObject,
                                                           const GenContext &genContext)
    {
        auto location = loc(chainAST);

        markTested(questionDotObject, TestedAs::Nullish);
        markElementAsked(questionDotObject);
        auto objectResult = mlirGen(questionDotObject, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(objectResult)
        auto objectValue = V(objectResult);

        auto key = optionalChainKey(questionDotObject);
        optionalChainObjects[key] = objectValue;
        auto forget = llvm::make_scope_exit([&]() {
            optionalChainObjects.erase(key);
            optionalChainPresent.erase(key);
        });

        // (the link the object is read by: found going down the chain, a parsed node's parent not being set)
        Node link = undefined;
        for (Node node = chainAST; node && !link;)
        {
            Node object = node == SyntaxKind::CallExpression ? node.as<CallExpression>()->expression.as<Node>()
                          : node == SyntaxKind::PropertyAccessExpression ? node.as<PropertyAccessExpression>()->expression.as<Node>()
                          : node == SyntaxKind::ElementAccessExpression ? node.as<ElementAccessExpression>()->expression.as<Node>()
                          : node == SyntaxKind::NonNullExpression ? node.as<NonNullExpression>()->expression.as<Node>()
                                                                   : Node();
            if (object && object == questionDotObject.as<Node>())
            {
                link = node;
            }

            node = object;
        }

        // a generic method called (`p?.id("o")`): it is made for the call, and one read as an optional of it never was (#2733)
        std::function<bool(mlir::Type)> readsGenericMethod = [&](mlir::Type type) {
            auto classType = dyn_cast_or_null<mlir_ts::ClassType>(type);
            auto classInfo = classType && link && link == SyntaxKind::PropertyAccessExpression
                ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
            return classInfo
                && (classInfo->getGenericMethodIndex(MLIRHelper::getName(link.as<PropertyAccessExpression>()->name)) >= 0
                    || llvm::any_of(classInfo->baseClasses, [&](auto &baseClass) { return readsGenericMethod(baseClass->classType); }));
        };
        auto genericMethodOfClass = readsGenericMethod(objectValue.getType());

        // (a class by its name is there, and has no value to test)
        if (genericMethodOfClass && objectValue.getDefiningOp<mlir_ts::ClassRefOp>())
        {
            optionalChainPresent.insert(key);
            return mlirGen(chainAST, genContext);
        }

        if (!genericMethodOfClass && !MLIRTypeCore::isNullableOrOptionalType(objectValue.getType()))
        {
            return mlirGen(chainAST, genContext);
        }

        // (a 0, an "" or a false is there: `n?.toFixed(2).length` of 0 was undefined)
        std::function<bool(mlir::Type)> mayBeFalsy = [&](mlir::Type type) {
            type = mth.stripLiteralType(type);
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
            {
                return mayBeFalsy(optionalType.getElementType());
            }

            if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
            {
                return llvm::any_of(unionType.getTypes(), mayBeFalsy);
            }

            return isa<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::BigIntType, mlir_ts::EnumType,
                       mlir::IntegerType, mlir::FloatType, mlir::IndexType>(type);
        };

        mlir::Value condValue;
        if (mayBeFalsy(objectValue.getType()))
        {
            auto isNullish = mlirGenIsNullish(location, objectValue, genContext);
            if (!isNullish)
            {
                return mlir::failure();
            }

            condValue = builder.create<mlir_ts::ArithmeticUnaryOp>(location, getBooleanType(),
                builder.getI32IntegerAttr((int)SyntaxKind::ExclamationToken), isNullish);
        }
        else
        {
            CAST(condValue, location, getBooleanType(), objectValue, genContext);
        }

        // the result's type is the chain's, known once it is made
        auto ifOp = builder.create<mlir_ts::IfOp>(location, builder.getNoneType(), condValue, true);
        auto abandon = [&]() {
            // after it, not before it: a position before an op that is then erased is a dangling iterator
            builder.setInsertionPointAfter(ifOp);
            ifOp.erase();
            return mlir::failure();
        };

        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        // it is there: an optional's value, whose `?.` is a `.` (tested again, `a?.forEach(x => ...)` had the method as an
        // optional of it, which types no callback, #1546)
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(objectValue.getType());
            optionalType && !MLIRTypeHelper::getMissingValueElement(optionalType)
            && !isa<mlir_ts::UnionType>(optionalType.getElementType()))
        {
            optionalChainObjects[key] = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), objectValue);
            optionalChainPresent.insert(key);
        }
        else if (genericMethodOfClass)
        {
            optionalChainPresent.insert(key);
        }
        // ...and so is a union of one type and null (`m?.join()` of a `string[] | null`: the method was taken as an
        // optional of it, a library function not made for the array's element type, #1788)
        else if (auto unionType = dyn_cast<mlir_ts::UnionType>(objectValue.getType()))
        {
            auto presentType = NonNullableTypes(unionType);
            // (an array or a string only, whose methods are the library's functions: a class or an interface value is
            // read as it was, through its own place, which keeps it alive across the call under rc, #1252)
            // (and the library's RegExpMatchArray, which is a string[] for an array's methods: `s.match(re)?.join("|")`, #1808)
            auto matchArray = isa_and_nonnull<mlir_ts::ClassType>(presentType)
                && mlir::cast<mlir_ts::ClassType>(presentType).getName().getValue() == "RegExpMatchArray";
            // (a tuple whose array method is called, `found?.join(",")` of a `[number, number] | null`: the array of its
            // elements, as `found.join(",")` reads it, #1808)
            auto tupleAsArray = isa_and_nonnull<mlir_ts::TupleType>(presentType) && link
                && link == SyntaxKind::PropertyAccessExpression
                && isArrayReadMember(MLIRHelper::getName(link.as<PropertyAccessExpression>()->name))
                && MLIRHelper::getName(link.as<PropertyAccessExpression>()->name) != LENGTH_FIELD_NAME;
            if (presentType && presentType != unionType
                // (or a number, whose methods are the library's functions too, #2292)
                && (isa<mlir_ts::ArrayType, mlir_ts::StringType, mlir_ts::NumberType, mlir_ts::BigIntType, mlir_ts::BooleanType,
                        mlir::IntegerType>(presentType)
                    || matchArray || tupleAsArray || readsGenericMethod(presentType))
                && !mth.isGenericType(presentType))
            {
                // (a tuple read out of the union as it is: a cast tests the union's tag again)
                mlir::Value present;
                if (tupleAsArray)
                {
                    present = builder.create<mlir_ts::GetValueFromUnionOp>(location, presentType, objectValue);
                    present = mlirGenTupleAsArray(location, present, genContext);
                }
                else
                {
                    auto presentValue = cast(location, presentType, objectValue, genContext);
                    present = presentValue.failed_or_no_value() ? mlir::Value() : V(presentValue);
                }

                if (present)
                {
                    optionalChainObjects[key] = present;
                    optionalChainPresent.insert(key);
                }
            }
        }

        auto chainResult = mlirGen(chainAST, genContext);
        if (chainResult.failed())
        {
            return abandon();
        }

        if (!chainResult.value)
        {
            // no value: the chain's ops move to an `if` with none
            builder.setInsertionPoint(ifOp);
            auto voidIfOp = builder.create<mlir_ts::IfOp>(location, condValue, false);
            auto &thenBlock = voidIfOp.getThenRegion().front();
            auto at = !thenBlock.empty() && thenBlock.back().hasTrait<mlir::OpTrait::IsTerminator>()
                ? mlir::Block::iterator(&thenBlock.back()) : thenBlock.end();
            thenBlock.getOperations().splice(at, ifOp.getThenRegion().front().getOperations());
            ifOp.erase();
            builder.setInsertionPointAfter(voidIfOp);
            return mlir::success();
        }

        auto chainValue = V(chainResult);
        if (mth.isNoneType(chainValue.getType()))
        {
            // a discovery pass that could not resolve the chain yet (a call's UndefOp of none)
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{chainValue});
            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto noneValue = builder.create<mlir_ts::UndefOp>(location, builder.getNoneType());
            builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{noneValue});
            builder.setInsertionPointAfter(ifOp);
            return V(ifOp.getResults().front());
        }

        auto optValue = isa<mlir_ts::OptionalType>(chainValue.getType()) ? chainValue : mlirGenOptionalValueOf(location, chainValue);
        ifOp.getResults().front().setType(optValue.getType());
        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{optValue});

        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
        auto undefValue = builder.create<mlir_ts::OptionalUndefOp>(location, optValue.getType());
        builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{undefValue});

        builder.setInsertionPointAfter(ifOp);
        return V(ifOp.getResults().front());
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(OmittedExpression ommitedExpression, const GenContext &genContext)
    {
        auto location = loc(ommitedExpression);

        return V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(TemplateLiteralLikeNode templateExpressionAST, const GenContext &genContext)
    {
        auto location = loc(templateExpressionAST);

        auto stringType = getStringType();
        SmallVector<mlir::Value, 4> strs;

        // the text with its escapes processed (`text`), not as written (`rawText`): `${n}\n${n}` held
        // a backslash and an n
        auto text = convertWideToUTF8(templateExpressionAST->head->text);
        auto head = builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(text));

        // first string
        strs.push_back(head);
        for (auto span : templateExpressionAST->templateSpans)
        {
            auto expression = span->expression;
            // (any value has a text)
            markTested(expression);
            auto result = mlirGen(expression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto exprValue = V(result);

            // `${1 + 1}`, `${"a"}`: the text is known here, as `"n=" + 2` folds
            std::optional<std::string> constantText;
            if (auto constantOp = foldableConstant(exprValue))
            {
                constantText = constantAsJSString(constantOp);
            }
            else if (isa<mlir_ts::NullType>(exprValue.getType()))
            {
                // the text of null, which is no string to be cast to one (#1549)
                constantText = "null";
            }

            if (constantText)
            {
                exprValue = builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(*constantText));
            }
            else if (exprValue.getType() != stringType)
            {
                MLIRValueGuard<bool> textGuard(inTextConversion, true);
                CAST(exprValue, location, stringType, exprValue, genContext);
            }

            // expr value
            strs.push_back(exprValue);

            auto spanText = convertWideToUTF8(span->literal->text);
            auto spanValue = builder.create<mlir_ts::ConstantOp>(location, stringType, getStringAttr(spanText));

            // text
            strs.push_back(spanValue);
        }

        if (strs.size() <= 1)
        {
            return V(head);
        }

        // every piece known here: one string constant, nothing to build at run time
        std::string constantText;
        auto allConstant = llvm::all_of(strs, [&](mlir::Value str) {
            auto constantOp = str.getDefiningOp<mlir_ts::ConstantOp>();
            auto stringAttr = constantOp ? dyn_cast_or_null<mlir::StringAttr>(constantOp.getValue()) : mlir::StringAttr();
            if (!stringAttr)
            {
                return false;
            }

            constantText += stringAttr.getValue();
            return true;
        });
        if (allConstant)
        {
            return V(mlirGenFoldedString(location, constantText));
        }

        auto concatValues =
            builder.create<mlir_ts::StringConcatOp>(location, stringType, mlir::ArrayRef<mlir::Value>{strs});

        // a template builds a new string, as `"a" + b` does: it carries a reference of its own,
        // which a receiver takes over and which is given back at the end of the block otherwise.
        // Unmarked, `f(\`a${b}\`)` passed a string nothing held: under rc a callee that handed its
        // parameter to a call (`console.log(text)`) dropped the count to zero and freed it before
        // `this.message = text` stored it (TSLANG 27).
        markFreshBlockOwned(location, concatValues);

        return V(concatValues);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(TaggedTemplateExpression taggedTemplateExpressionAST, const GenContext &genContext)
    {
        auto location = loc(taggedTemplateExpressionAST);

        auto templateExpressionAST = taggedTemplateExpressionAST->_template;
        // (a line break as written is "\n", whichever the file has)
        auto rawTextOf = [](ts::TemplateLiteralLikeNode node) {
            auto text = convertWideToUTF8(node->rawText);
            std::string raw;
            for (size_t index = 0; index < text.size(); index++)
            {
                if (text[index] == '\r')
                {
                    raw += '\n';
                    index += index + 1 < text.size() && text[index + 1] == '\n' ? 1 : 0;
                    continue;
                }

                raw += text[index];
            }

            return raw;
        };

        // String.raw`a\n${x}`: its texts as written - a backslash and an `n` - and the values between them, as strings
        // (#1872: "can't resolve property/field/base 'raw' of class 'String'")
        if (auto tag = taggedTemplateExpressionAST->tag; tag == SyntaxKind::PropertyAccessExpression)
        {
            auto access = tag.as<PropertyAccessExpression>();
            if (access->expression == SyntaxKind::Identifier && MLIRHelper::getName(access->expression.as<Identifier>()) == "String"
                && access->name == SyntaxKind::Identifier && MLIRHelper::getName(access->name.as<Identifier>()) == "raw")
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto text = [&](ts::TemplateLiteralLikeNode node) {
                    return nf.createStringLiteral(stows(rawTextOf(node)));
                };
                Expression concatenation = templateExpressionAST->head
                    ? text(templateExpressionAST->head.as<ts::TemplateLiteralLikeNode>())
                    : text(templateExpressionAST.as<ts::TemplateLiteralLikeNode>());
                for (auto span : templateExpressionAST->templateSpans)
                {
                    concatenation = nf.createBinaryExpression(concatenation, nf.createToken(SyntaxKind::PlusToken),
                                                              nf.createParenthesizedExpression(span->expression));
                    concatenation = nf.createBinaryExpression(concatenation, nf.createToken(SyntaxKind::PlusToken),
                                                              text(span->literal.as<ts::TemplateLiteralLikeNode>()));
                }

                concatenation->pos = taggedTemplateExpressionAST->pos;
                concatenation->_end = taggedTemplateExpressionAST->_end;
                return mlirGen(concatenation, genContext);
            }
        }

        // a generic tag (`id\`hello\`` with `function id<T>(x: T)`) is the call `id(["hello"])`, which
        // infers its type arguments; called as is, its reference named no function ('ts.Call' op 'id'
        // does not reference a valid function). The tag is evaluated first, as in JavaScript.
        auto tagResult = mlirGen(taggedTemplateExpressionAST->tag, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(tagResult)
        auto callee = V(tagResult);
        {
            if (isGenericFunctionReference(callee))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<Expression> strings;
                strings.push_back(nf.createStringLiteral(
                    templateExpressionAST->head ? templateExpressionAST->head->text : templateExpressionAST->text));
                NodeArray<Expression> callArguments;
                for (auto span : templateExpressionAST->templateSpans)
                {
                    strings.push_back(nf.createStringLiteral(span->literal->text));
                }

                auto stringsLiteral = nf.createArrayLiteralExpression(strings, false);
                callArguments.push_back(stringsLiteral);
                // (known by the array's address only while the call is made: the array is freed after it, and an
                // array made later at that address - the arguments of a call of an `any` in the function's next pass -
                // was taken for these strings, its elements read as string literals, and the compiler failed with
                // bad_alloc, now and then)
                auto stringsKey = static_cast<const void *>(stringsLiteral.operator->());
                auto forgetStrings = llvm::make_scope_exit([&]() { templateRawTexts.erase(stringsKey); });
                auto &rawTexts = templateRawTexts[stringsKey];
                rawTexts.push_back(rawTextOf(templateExpressionAST->head ? templateExpressionAST->head.as<ts::TemplateLiteralLikeNode>()
                                                                         : templateExpressionAST.as<ts::TemplateLiteralLikeNode>()));
                for (auto span : templateExpressionAST->templateSpans)
                {
                    callArguments.push_back(span->expression);
                    rawTexts.push_back(rawTextOf(span->literal.as<ts::TemplateLiteralLikeNode>()));
                }

                auto callExpression = nf.createCallExpression(taggedTemplateExpressionAST->tag,
                                                              taggedTemplateExpressionAST->typeArguments, callArguments);
                callExpression->pos = taggedTemplateExpressionAST->pos;
                callExpression->_end = taggedTemplateExpressionAST->_end;
                return mlirGen(callExpression.as<Expression>(), genContext);
            }
        }

        SmallVector<mlir::Attribute, 4> strs;
        SmallVector<mlir::Value, 4> vals;

        // the strings a tag receives have their escapes processed, as in JavaScript
        std::string text = convertWideToUTF8(
            templateExpressionAST->head
                ? templateExpressionAST->head->text
                : templateExpressionAST->text);

        SmallVector<mlir::Attribute, 4> rawStrs;
        rawStrs.push_back(getStringAttr(rawTextOf(templateExpressionAST->head ? templateExpressionAST->head.as<ts::TemplateLiteralLikeNode>()
                                                                              : templateExpressionAST.as<ts::TemplateLiteralLikeNode>())));
        // first string
        strs.push_back(getStringAttr(text));
        for (auto span : templateExpressionAST->templateSpans)
        {
            // expr value
            auto expression = span->expression;
            auto result = mlirGen(expression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto exprValue = V(result);

            vals.push_back(exprValue);

            auto spanText = convertWideToUTF8(span->literal->text);
            // text
            strs.push_back(getStringAttr(spanText));
            rawStrs.push_back(getStringAttr(rawTextOf(span->literal.as<ts::TemplateLiteralLikeNode>())));
        }

        // tag method
        auto stringsResult = templateStringsArray(location, strs, rawStrs, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(stringsResult)
        auto strArrayValue = V(stringsResult);
        // the array is a copy of the constant on the heap (castToArrayType) that only this call holds: under -mm=own
        // it arrives with its reference, given back after the call (as a constant's cast it was taken for an
        // immortal literal and never freed). rc's call takes a reference of the argument and gives it back.
        if (compileOptions.tracksOwnership() && !compileOptions.isRefCounted())
        {
            if (auto *castOp = strArrayValue.getDefiningOp(); castOp && mlir::isa<mlir_ts::CastOp>(castOp))
            {
                castOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }
        }

        vals.insert(vals.begin(), strArrayValue);

        if (!mth.isAnyFunctionType(callee.getType()))
        {
            emitError(location) << TSLANG_CODE(20501) << "is not callable";
            return mlir::failure();
        }

        VALIDATE_FUNC(callee.getType(), location)

        // a call as any other: the values go to a rest parameter as its array, an optional one left out
        // is undefined (`tag \`foo\`` gave a tag `(parts, ...values)` one operand for its two inputs, and
        // the verifier read past the operands)
        return mlirGenCall(location, callee, vals, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(NullLiteral nullLiteral, const GenContext &genContext)
    {
        return V(builder.create<mlir_ts::NullOp>(loc(nullLiteral), getNullType()));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(TrueLiteral trueLiteral, const GenContext &genContext)
    {
        return mlirGenBooleanValue(loc(trueLiteral), true);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(FalseLiteral falseLiteral, const GenContext &genContext)
    {
        return mlirGenBooleanValue(loc(falseLiteral), false);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(NumericLiteral numericLiteral, const GenContext &genContext)
    {
        auto attrVal = getNumericLiteralAttribute(numericLiteral);

        auto attrType = mlir::cast<mlir::TypedAttr>(attrVal).getType();
        auto valueType = isa<mlir::FloatType>(attrType) ? getNumberType() : attrType;
        auto literalType = mlir_ts::LiteralType::get(attrVal, valueType);
        return V(builder.create<mlir_ts::ConstantOp>(loc(numericLiteral), literalType, attrVal));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(BigIntLiteral bigIntLiteral, const GenContext &genContext)
    {
        APSInt newVal(wstos(
            *(bigIntLiteral->text.end() - 1) == S('n') 
                ? bigIntLiteral->text.substr(0, bigIntLiteral->text.length() - 1) 
                : bigIntLiteral->text.c_str()));
        // 64-bit whatever the target: a `bigint` is the language's own 64-bit integer; its width is fixed
        // by the language, not by the pointer width. A literal that does not fit was wrapped silently
        // (12345678901234567890n printed -6101065172474983726).
        if (newVal.getActiveBits() > 63)
        {
            emitError(loc(bigIntLiteral)) << TSLANG_CODE(20502) << "bigint literal '" << convertWideToUTF8(bigIntLiteral->text)
                                          << "' is out of range: a bigint is a 64-bit signed integer";
            return mlir::failure();
        }

        // the literal is a `bigint`: widened, it is one (`x ?? 7n` of an optional bigint), and a union
        // with bigint takes it (`5n` given for `bigint | string`); typed by its i64 it was neither
        auto type = builder.getI64Type();
        auto attrVal = mlir::IntegerAttr::get(type, newVal.getExtValue());
        auto literalType = mlir_ts::LiteralType::get(attrVal, getBigIntType());
        return V(builder.create<mlir_ts::ConstantOp>(loc(bigIntLiteral), literalType, attrVal));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ts::StringLiteral stringLiteral, const GenContext &genContext)
    {
        auto text = convertWideToUTF8(stringLiteral->text);
        return mlirGenStringValue(loc(stringLiteral), text);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ts::RegularExpressionLiteral regularExpressionLiteral, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);

        auto regName = nf.createIdentifier(S("RegExp"));

        auto begin = regularExpressionLiteral->text.find_first_of('/');
        auto end = regularExpressionLiteral->text.find_last_of('/');
        auto text = regularExpressionLiteral->text.substr(begin + 1, end - 1);
        auto flags = regularExpressionLiteral->text.substr(end + 1);

        NodeArray<Expression> argumentsArray;
        argumentsArray.push_back(
            nf.createStringLiteral(
                text, 
                false, 
                regularExpressionLiteral->hasExtendedUnicodeEscape));
        argumentsArray.push_back(
            nf.createStringLiteral(
                flags, 
                false, 
                regularExpressionLiteral->hasExtendedUnicodeEscape));

        auto newRegExpr = nf.createNewExpression(regName, undefined, argumentsArray);

        LLVM_DEBUG(printDebug(newRegExpr););

        return mlirGen(newRegExpr, genContext);
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ts::NoSubstitutionTemplateLiteral noSubstitutionTemplateLiteral,
                                 const GenContext &genContext)
    {
        auto text = convertWideToUTF8(noSubstitutionTemplateLiteral->text);

        auto attrVal = getStringAttr(text);
        auto literalType = mlir_ts::LiteralType::get(attrVal, getStringType());
        return V(builder.create<mlir_ts::ConstantOp>(loc(noSubstitutionTemplateLiteral), literalType, attrVal));
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ts::ArrayLiteralExpression arrayLiteral, const GenContext &genContext)
    {
        // (each element made for the type they have together, in which a method is a function value bound to the element: made as
        // it is written, it was copied into that type, and its method read the first object. Under -mm=own the copy borrowed)
        llvm::SaveAndRestore<bool> shapesApart(mergesShapesApart, !genContext.receiverType && isArrayOfObjectLiterals(arrayLiteral));
        const void *asked = arrayLiteral.operator->();
        if (!genContext.receiverType && !arraysAskedForTheirType.contains(asked) && hasFieldOfSomeElements(arrayLiteral))
        {
            arraysAskedForTheirType.insert(asked);
            // (its functions not entered: an arrow is a method of its literal here, and a function value where the elements are made)
            GenContext askedGenContext(genContext);
            askedGenContext.evaluatingParameterDefault = true;
            auto type = evaluate(arrayLiteral, askedGenContext);
            arraysAskedForTheirType.erase(asked);
            auto arrayType = type ? dyn_cast<mlir_ts::ArrayType>(mth.convertConstArrayTypeToArrayType(type)) : mlir_ts::ArrayType();
            if (arrayType && isa<mlir_ts::ObjectType>(arrayType.getElementType()))
            {
                // (made for the type, a method that says no `this` becomes an arrow, methodAsFunctionField: as written again after,
                // for the type to be the same one when it is asked for the next time)
                SmallVector<std::pair<ObjectLiteralExpression, NodeArray<ObjectLiteralElementLike>>> written;
                for (auto element : arrayLiteral->elements)
                {
                    auto object = stripParentheses(element).template as<ObjectLiteralExpression>();
                    written.push_back({object, object->properties});
                }

                GenContext elementsGenContext(genContext);
                elementsGenContext.receiverType = arrayType;
                auto result = mlirGen(arrayLiteral, elementsGenContext);
                for (auto &[object, properties] : written)
                {
                    object->properties = properties;
                }

                return result;
            }
        }

        llvm::SaveAndRestore<bool> literalElements(castsLiteralElements, true);
        auto result = mlirGenArrayLiteral(arrayLiteral, genContext);
        // (the receiver of a method giving it back, `[1, 2, 3].fill(n)`: its value under -mm=own, #2034)
        if (freshReceiverLiteral == static_cast<const void *>(arrayLiteral.operator->()) && !result.failed_or_no_value())
        {
            // ...a literal with a spread in it (`[...set].sort(f)`) read out of the slot it was filled in, which owns
            // nothing, put into an owned local of its own first, as `const t = [...set]; t.sort(f)` puts it, which the
            // value then takes it from: it was "'u' takes a second reference" (#2041)
            if (auto spreadLoad = V(result).getDefiningOp<mlir_ts::LoadOp>();
                spreadLoad && spreadLoad->hasAttr(SPREAD_ARRAY_LITERAL_ATTR_NAME) && !spreadLoad->hasAttr(OWNED_RESULT_ATTR_NAME) &&
                canMakeOwnedTemporaryLocal(genContext))
            {
                result = V(ownedTemporaryLocal(loc(arrayLiteral), V(result), genContext));
            }

            freshReceiver = V(result);
        }

        return result;
    }

    // An array literal that is a tuple. Under -mm=own it is made for the tuple's type, as `[...] as [string, number]` is, which
    // moves what it holds into it
    void MLIRGenImpl::receiveOwnTuple(Expression arrayLiteral, GenContext &genContext, bool keepLiterals)
    {
        genContext.arrayLiteralAsTuple = true;
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            return;
        }

        GenContext typeGenContext(genContext);
        typeGenContext.clearReceiverTypes();
        auto tupleType = dyn_cast_if_present<mlir_ts::TupleType>(evaluate(arrayLiteral, typeGenContext));
        if (!tupleType)
        {
            return;
        }

        SmallVector<mlir_ts::FieldInfo> fields(tupleType.getFields());
        for (auto &field : fields)
        {
            field.type = keepLiterals && isa<mlir_ts::LiteralType>(field.type) ? field.type : mth.wideStorageType(field.type);
        }

        genContext.clearReceiverTypes();
        genContext.receiverType = getTupleType(fields);
    }

    // `Object.fromEntries(items.map(x => [x.id, x]))`: what the arrow gives is a pair, as TypeScript types it there. As an array
    // it was one of `string | X`, and so were the dictionary's values: no field of them could be read (#2288). Only of an
    // arrow with one such literal: pairs of different types have no common one
    // (`size` of each: the elements of the tuple)
    void MLIRGenImpl::notePairLiterals(Expression entries, size_t size)
    {
        entries = stripParentheses(entries);
        // `[...xs.map(x => [x, 1])]`
        if (entries == SyntaxKind::ArrayLiteralExpression)
        {
            for (auto element : entries.as<ts::ArrayLiteralExpression>()->elements)
            {
                if (element == SyntaxKind::SpreadElement)
                {
                    notePairLiterals(element.as<SpreadElement>()->expression, size);
                }
            }

            return;
        }

        // `mapTo(xs, x => [x, 1])` of the program's `mapTo<T, U>(xs: T[], f: (x: T) => U): U[]`
        if (entries == SyntaxKind::CallExpression && entries.as<CallExpression>()->expression == SyntaxKind::Identifier)
        {
            auto call = entries.as<CallExpression>();
            auto info = getGenericFunctionInfoByFullName(getFullNamespaceName(MLIRHelper::getName(call->expression.as<Identifier>())));
            auto declaration = info ? info->functionDeclaration : FunctionLikeDeclarationBase();
            auto nameOf = [](Node type) {
                return type && type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                    ? MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>()) : std::string();
            };
            auto element = declaration && declaration->type && declaration->type == SyntaxKind::ArrayType
                ? nameOf(declaration->type.as<ArrayTypeNode>()->elementType) : std::string();
            if (element.empty() || call->typeArguments.size() > 0
                || llvm::none_of(info->typeParams, [&](auto &typeParam) { return typeParam->getName() == element; }))
            {
                return;
            }

            for (auto [parameter, argument] : llvm::zip(declaration->parameters, call->arguments))
            {
                if (parameter->type && parameter->type == SyntaxKind::FunctionType
                    && nameOf(parameter->type.template as<FunctionTypeNode>()->type) == element)
                {
                    noteReturnedTupleLiteral(argument, size);
                }
            }

            return;
        }

        while (entries == SyntaxKind::CallExpression
               && entries.as<CallExpression>()->expression == SyntaxKind::PropertyAccessExpression)
        {
            auto call = entries.as<CallExpression>();
            auto access = call->expression.as<PropertyAccessExpression>();
            auto name = MLIRHelper::getName(access->name);
            if (name == "filter" || name == "sort" || name == "toSorted" || name == "slice" || name == "reverse")
            {
                entries = stripParentheses(access->expression);
                continue;
            }

            if ((name == "map" || name == "flatMap") && call->arguments.size() == 1)
            {
                noteReturnedTupleLiteral(call->arguments.front(), size, name == "flatMap");
            }
            else if (name == "from" && call->arguments.size() == 2 && access->expression == SyntaxKind::Identifier
                     && MLIRHelper::getName(access->expression.as<Identifier>()) == "Array")
            {
                noteReturnedTupleLiteral(call->arguments[1], size);
            }

            return;
        }
    }

    // `t => [t.id, t]` given for a function that gives a tuple of so many elements: its literal is one
    // (`inList`: a list of them, `x => [[x, 1], [-x, 2]]` given to `flatMap`)
    void MLIRGenImpl::noteReturnedTupleLiteral(Expression callback, size_t size, bool inList)
    {
        callback = stripParentheses(callback);
        if (callback == SyntaxKind::ArrowFunction || callback == SyntaxKind::FunctionExpression)
        {
            auto arrow = callback.as<FunctionLikeDeclarationBase>();
            if (arrow->type)
            {
                return;
            }

            Expression returned;
            auto returns = 0;
            if (arrow->body == SyntaxKind::Block)
            {
                std::function<void(Node)> walk = [&](Node node) {
                    if (node == SyntaxKind::ReturnStatement)
                    {
                        returned = node.as<ReturnStatement>()->expression;
                        returns++;
                        return;
                    }

                    if (node == SyntaxKind::ArrowFunction || node == SyntaxKind::FunctionExpression
                        || node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::ClassDeclaration
                        || node == SyntaxKind::ClassExpression || node == SyntaxKind::ObjectLiteralExpression)
                    {
                        return;
                    }

                    ts::FuncT<> visitNode = [&](Node child) -> Node { walk(child); return undefined; };
                    ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> nodes) -> Node {
                        for (auto child : nodes) walk(child);
                        return undefined;
                    };
                    ts::forEachChild(node, visitNode, visitArray);
                };
                walk(arrow->body);
            }
            else
            {
                returned = arrow->body.as<Expression>();
                returns = 1;
            }

            if (returns != 1 || !returned)
            {
                return;
            }

            returned = stripParentheses(returned);
            if (returned == SyntaxKind::ArrayLiteralExpression)
            {
                auto note = [&](ts::ArrayLiteralExpression literal) {
                    if (literal->elements.size() == size
                        && llvm::none_of(literal->elements, [](auto element) {
                               return element == SyntaxKind::SpreadElement || element == SyntaxKind::OmittedExpression;
                           }))
                    {
                        pairLiterals.insert(static_cast<const void *>(literal.operator->()));
                    }
                };
                if (!inList)
                {
                    note(returned.as<ts::ArrayLiteralExpression>());
                    return;
                }

                for (auto element : returned.as<ts::ArrayLiteralExpression>()->elements)
                {
                    if (element == SyntaxKind::ArrayLiteralExpression)
                    {
                        note(element.as<ts::ArrayLiteralExpression>());
                    }
                }
            }
        }
    }

    // The arguments of a call whose type parameters they give, by what the parameters declare: for `e: [K, V][]` the literal
    // of `ts.map(t => [t.id, t])` is a [K, V], and for `f: () => [A, B]` the function's own, as TypeScript types them from
    // the parameter. Each was an array of a union, and so was K, and V (#2972)
    void MLIRGenImpl::noteTupleLiteralsGiven(NodeArray<ParameterDeclaration> parameters, NodeArray<Expression> arguments)
    {
        auto index = 0u;
        for (auto parameter : parameters)
        {
            if (parameter->name == SyntaxKind::Identifier && MLIRHelper::getName(parameter->name.as<Identifier>()) == THIS_NAME)
            {
                continue;
            }

            if (index >= arguments.size() || parameter->dotDotDotToken || arguments[index] == SyntaxKind::SpreadElement)
            {
                return;
            }

            auto argument = arguments[index++];
            auto isReadonly = [](TypeNode type) {
                return type == SyntaxKind::TypeOperator && type.as<TypeOperatorNode>()->_operator == SyntaxKind::ReadonlyKeyword;
            };
            auto plain = [&](TypeNode type) {
                while (type && (type == SyntaxKind::ParenthesizedType || isReadonly(type)))
                {
                    type = type == SyntaxKind::ParenthesizedType ? type.as<ParenthesizedTypeNode>()->type : type.as<TypeOperatorNode>()->type;
                }

                return type;
            };
            auto sizeOfTuple = [&](TypeNode type) -> size_t {
                type = plain(type);
                if (!type || type != SyntaxKind::TupleType)
                {
                    return 0;
                }

                auto elements = type.as<TupleTypeNode>()->elements;
                return llvm::any_of(elements, [](auto element) {
                           return element == SyntaxKind::RestType || element == SyntaxKind::OptionalType; }) ? 0 : elements.size();
            };

            auto type = plain(parameter->type);
            if (!type)
            {
                continue;
            }

            if (type == SyntaxKind::FunctionType)
            {
                if (auto size = sizeOfTuple(type.as<FunctionTypeNode>()->type))
                {
                    noteReturnedTupleLiteral(argument, size);
                }

                continue;
            }

            TypeNode element;
            if (type == SyntaxKind::ArrayType)
            {
                element = type.as<ArrayTypeNode>()->elementType;
            }
            else if (type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeArguments.size() == 1
                     && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                     && llvm::is_contained({"Array", "ReadonlyArray", "Iterable"}, MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>())))
            {
                element = type.as<TypeReferenceNode>()->typeArguments.front();
            }

            if (auto size = sizeOfTuple(element))
            {
                notePairLiterals(argument, size);
            }
        }
    }

    // a type as written, without its parentheses and the aliases that name it (one of a union that may be missing: that one)
    TypeNode MLIRGenImpl::withoutAlias(TypeNode type)
    {
        for (auto depth = 0; type && depth < 16; depth++)
        {
            if (type == SyntaxKind::ParenthesizedType)
            {
                type = type.as<ParenthesizedTypeNode>()->type;
                continue;
            }

            if (type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier)
            {
                if (auto named = typeAliasNodes.lookup(MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>())))
                {
                    type = named;
                    continue;
                }
            }

            break;
        }

        return type;
    }

    // `T` of a `T[]`, a `readonly T[]`, an `Array<T>`; none of another type
    TypeNode MLIRGenImpl::elementOfArrayType(TypeNode type)
    {
        type = withoutAlias(type);
        if (type && type == SyntaxKind::TypeOperator && type.as<TypeOperatorNode>()->_operator == SyntaxKind::ReadonlyKeyword)
        {
            type = type.as<TypeOperatorNode>()->type;
        }

        if (type && type == SyntaxKind::ArrayType)
        {
            return type.as<ArrayTypeNode>()->elementType;
        }

        return type && type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeArguments.size() == 1
                && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                && llvm::is_contained({"Array", "ReadonlyArray"}, MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>()))
            ? type.as<TypeReferenceNode>()->typeArguments.front() : TypeNode();
    }

    // is it such an array, or an array of them?
    bool MLIRGenImpl::hasReadonlyArray(TypeNode type)
    {
        for (auto depth = 0; type && depth < 8; depth++)
        {
            if (isReadonlyArrayType(type))
            {
                return true;
            }

            type = elementOfArrayType(type);
        }

        return false;
    }

    // `readonly T[]`, `ReadonlyArray<T>`, an alias of one, or one of them that may be missing
    bool MLIRGenImpl::isReadonlyArrayType(TypeNode type)
    {
        type = withoutAlias(type);
        if (!type)
        {
            return false;
        }

        if (type == SyntaxKind::TypeOperator)
        {
            return type.as<TypeOperatorNode>()->_operator == SyntaxKind::ReadonlyKeyword
                && type.as<TypeOperatorNode>()->type == SyntaxKind::ArrayType;
        }

        if (type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier)
        {
            return MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>()) == "ReadonlyArray";
        }

        if (type == SyntaxKind::UnionType)
        {
            auto arrays = 0;
            for (auto member : type.as<UnionTypeNode>()->types)
            {
                if (isReadonlyArrayType(member))
                {
                    arrays++;
                }
                else if (member != SyntaxKind::UndefinedKeyword && member != SyntaxKind::NullKeyword
                         && !(member == SyntaxKind::LiteralType
                              && member.as<LiteralTypeNode>()->literal == SyntaxKind::NullKeyword))
                {
                    return false;
                }
            }

            return arrays == 1;
        }

        return false;
    }

    MLIRGenImpl::ReadonlyArrayParameters MLIRGenImpl::readonlyArrayParametersOf(NodeArray<ParameterDeclaration> parameters)
    {
        ReadonlyArrayParameters result;
        for (auto parameter : parameters)
        {
            if (parameter->name == SyntaxKind::Identifier && MLIRHelper::getName(parameter->name.as<Identifier>()) == THIS_NAME)
            {
                continue;
            }

            auto type = parameter->type;
            if (parameter->dotDotDotToken)
            {
                result.hasRest = true;
                type = elementOfArrayType(type);
            }

            result.types.push_back(hasReadonlyArray(type) ? type : TypeNode());
        }

        return result;
    }

    // ...of a function, a method or a signature, or of what a variable, a parameter or a field holds: by the type written for it,
    // or by the function it is given. Nothing for another declaration
    std::optional<MLIRGenImpl::ReadonlyArrayParameters> MLIRGenImpl::readonlyArrayParametersOfDeclaration(Node declaration)
    {
        auto ofTypeOrValue = [&](TypeNode type, Expression value) -> std::optional<ReadonlyArrayParameters> {
            type = withoutAlias(type);
            if (type)
            {
                return type == SyntaxKind::FunctionType
                    ? std::optional(readonlyArrayParametersOf(type.as<FunctionTypeNode>()->parameters)) : std::nullopt;
            }

            return value && (value == SyntaxKind::ArrowFunction || value == SyntaxKind::FunctionExpression)
                ? std::optional(readonlyArrayParametersOf(value.as<FunctionLikeDeclarationBase>()->parameters)) : std::nullopt;
        };

        if (!declaration)
        {
            return std::nullopt;
        }

        switch ((SyntaxKind)declaration)
        {
        case SyntaxKind::FunctionDeclaration:
        case SyntaxKind::MethodDeclaration:
            return readonlyArrayParametersOf(declaration.as<FunctionLikeDeclarationBase>()->parameters);
        case SyntaxKind::MethodSignature:
            return readonlyArrayParametersOf(declaration.as<MethodSignature>()->parameters);
        case SyntaxKind::VariableDeclaration:
            return ofTypeOrValue(declaration.as<VariableDeclaration>()->type, declaration.as<VariableDeclaration>()->initializer);
        case SyntaxKind::Parameter:
            return ofTypeOrValue(declaration.as<ParameterDeclaration>()->type, undefined);
        case SyntaxKind::PropertyDeclaration:
            return ofTypeOrValue(declaration.as<PropertyDeclaration>()->type, declaration.as<PropertyDeclaration>()->initializer);
        case SyntaxKind::PropertySignature:
            return ofTypeOrValue(declaration.as<PropertySignature>()->type, undefined);
        default:
            return std::nullopt;
        }
    }

    std::optional<MLIRGenImpl::ReadonlyArrayParameters> MLIRGenImpl::readonlyArrayParametersOfCallee(mlir::Value callee,
                                                                                                     Expression calleeExpression)
    {
        auto *calleeOp = callee ? callee.getDefiningOp() : nullptr;
        if (auto getMethodOp = dyn_cast_or_null<mlir_ts::GetMethodOp>(calleeOp))
        {
            calleeOp = getMethodOp.getOperand().getDefiningOp();
        }

        // a function or a method by its name
        if (isa_and_nonnull<mlir_ts::SymbolRefOp, mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(calleeOp))
        {
            if (auto info = genericFunctionOf(callee); info && info->functionDeclaration)
            {
                return readonlyArrayParametersOf(info->functionDeclaration->parameters);
            }

            auto found = readonlyArrayParameters.find(calleeOp->getAttrOfType<mlir::FlatSymbolRefAttr>("identifier").getValue());
            // (`const g: F = (l) => l[0]`: by the type written for g)
            if (found != readonlyArrayParameters.end() || stripParentheses(calleeExpression) != SyntaxKind::Identifier)
            {
                return found != readonlyArrayParameters.end() ? std::optional(found->getValue()) : std::nullopt;
            }
        }

        // ...the constructor `super(...)` calls
        if (auto classStorageType = dyn_cast_or_null<mlir_ts::ClassStorageType>(callee ? callee.getType() : mlir::Type()))
        {
            for (auto classInfo = getClassInfoByFullName(classStorageType.getName().getValue()); classInfo;
                 classInfo = classInfo->baseClasses.empty() ? ClassInfo::TypePtr() : classInfo->baseClasses.front())
            {
                if (auto index = classInfo->getMethodIndex(CONSTRUCTOR_NAME); index >= 0)
                {
                    auto found = readonlyArrayParameters.find(classInfo->methods[index].funcName);
                    return found != readonlyArrayParameters.end() ? std::optional(found->getValue()) : std::nullopt;
                }
            }

            return std::nullopt;
        }

        // ...or one a variable, a field or an interface gives: by what this file declares
        if (!sourceFile)
        {
            return std::nullopt;
        }

        calleeExpression = stripParentheses(calleeExpression);
        if (calleeExpression == SyntaxKind::Identifier)
        {
            return readonlyArrayParametersOfDeclaration(declarationOf(calleeExpression));
        }

        if (calleeExpression != SyntaxKind::PropertyAccessExpression)
        {
            return std::nullopt;
        }

        // (only what every member of that name says)
        std::optional<ReadonlyArrayParameters> result;
        auto name = MLIRHelper::getName(calleeExpression.as<PropertyAccessExpression>()->name);
        for (auto member : usesOfSourceFile().membersOf.lookup(name))
        {
            auto given = readonlyArrayParametersOfDeclaration(member);
            if (!given || (result && (result->hasRest != given->hasRest
                                      || result->types.size() != given->types.size())))
            {
                return std::nullopt;
            }

            if (!result)
            {
                result = given;
                continue;
            }

            for (auto [all, one] : llvm::zip(result->types, given->types))
            {
                all = one ? all : one;
            }
        }

        return result;
    }

    // is it a variable, or a field, declared a `readonly T[]`?
    bool MLIRGenImpl::isReadonlyArrayPlace(Expression place)
    {
        place = stripParentheses(place);
        if (!sourceFile || (place != SyntaxKind::Identifier && place != SyntaxKind::PropertyAccessExpression))
        {
            return false;
        }

        if (place == SyntaxKind::Identifier)
        {
            auto declaration = declarationOf(place);
            return declaration
                && ((declaration == SyntaxKind::VariableDeclaration && isReadonlyArrayType(declaration.as<VariableDeclaration>()->type))
                    || (declaration == SyntaxKind::Parameter && isReadonlyArrayType(declaration.as<ParameterDeclaration>()->type)));
        }

        return isReadonlyArrayMember(MLIRHelper::getName(place.as<PropertyAccessExpression>()->name));
    }

    // is every field of that name the file declares such an array?
    bool MLIRGenImpl::isReadonlyArrayMember(StringRef name)
    {
        auto members = sourceFile ? usesOfSourceFile().membersOf.lookup(name) : SmallVector<Node, 1>();
        return !members.empty() && llvm::all_of(members, [&](Node member) {
                   return (member == SyntaxKind::PropertyDeclaration && isReadonlyArrayType(member.as<PropertyDeclaration>()->type))
                       || (member == SyntaxKind::PropertySignature && isReadonlyArrayType(member.as<PropertySignature>()->type));
               });
    }

    // A function or a class of the default library that only reads the arrays it is given, as TypeScript declares it: `new Set(t)`,
    // `Promise.all(t)`, `xs.concat(t)`. One the file declares by that name is another
    bool MLIRGenImpl::onlyReadsArrays(Expression callee, bool isNew, const GenContext &genContext)
    {
        callee = stripParentheses(callee);
        auto isOfLibrary = [&](Expression object) {
            return object == SyntaxKind::Identifier && sourceFile && !isGeneratingDefaultLib() && !declarationOf(object)
                && usesOfSourceFile().declared.lookup(MLIRHelper::getName(object.as<Identifier>())).empty();
        };

        // (a typed array; `new Array(t)` is a list of one tuple)
        auto isTypedArray = [](StringRef name) { return name.size() > 5 && name.ends_with("Array"); };
        if (isNew)
        {
            if (callee != SyntaxKind::Identifier)
            {
                return false;
            }

            auto name = MLIRHelper::getName(callee.as<Identifier>());
            return (isTypedArray(name)
                    || llvm::is_contained({"Set", "Map", "WeakSet", "WeakMap", "URLSearchParams", "AggregateError"}, name))
                && isOfLibrary(callee);
        }

        if (callee != SyntaxKind::PropertyAccessExpression)
        {
            return false;
        }

        auto object = stripParentheses(callee.as<PropertyAccessExpression>()->expression);
        auto method = MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name);
        if (method == "concat")
        {
            auto objectType = evaluate(object, genContext);
            return objectType && isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(objectType);
        }

        if (object != SyntaxKind::Identifier)
        {
            return false;
        }

        auto name = MLIRHelper::getName(object.as<Identifier>());
        auto isNamed = method == "from" ? name == "Array" || isTypedArray(name)
            : method == "all" || method == "allSettled" || method == "any" || method == "race" ? name == "Promise"
            : (method == "fromEntries" || method == "groupBy") && (name == "Object" || name == "Map");
        return isNamed && isOfLibrary(object);
    }

    // what is given for the type `type`, or the elements of a literal given for an array of such arrays (`[t, u]`)
    Expression MLIRGenImpl::tupleAsReadonlyArray(Expression expression, TypeNode type, const GenContext &genContext)
    {
        auto value = stripParentheses(expression);
        if (value != SyntaxKind::ArrayLiteralExpression)
        {
            return isReadonlyArrayType(type) ? tupleAsReadonlyArray(expression, genContext) : expression;
        }

        auto elementType = elementOfArrayType(type);
        if (!hasReadonlyArray(elementType))
        {
            return expression;
        }

        NodeArray<Expression> elements;
        auto changed = false;
        for (auto element : value.as<ts::ArrayLiteralExpression>()->elements)
        {
            auto given = element == SyntaxKind::SpreadElement ? element : tupleAsReadonlyArray(element, elementType, genContext);
            changed |= given.operator->() != element.operator->();
            elements.push_back(given);
        }

        if (!changed)
        {
            return expression;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto array = nf.createArrayLiteralExpression(elements, false);
        array->pos = value->pos;
        array->_end = value->_end;
        array->parent = value->parent;
        return array.as<Expression>();
    }

    // is a function written in it?
    bool MLIRGenImpl::makesFunction(Node node)
    {
        auto found = false;
        std::function<Node(Node)> visitNode = [&](Node child) -> Node {
            if (child == SyntaxKind::ArrowFunction || child == SyntaxKind::FunctionExpression)
            {
                found = true;
            }

            return found ? child : makesFunction(child) ? (found = true, child) : Node();
        };
        std::function<Node(NodeArray<Node>)> visitArray = [&](NodeArray<Node> nodes) -> Node {
            for (auto child : nodes)
            {
                if (visitNode(child))
                {
                    return child;
                }
            }

            return Node();
        };
        if (node)
        {
            ts::forEachChild(node, visitNode, visitArray);
        }

        return found;
    }

    // `[...t]` of a tuple `t`, and anything else as it is
    Expression MLIRGenImpl::tupleAsReadonlyArray(Expression expression, const GenContext &genContext)
    {
        auto value = stripParentheses(expression);
        switch ((SyntaxKind)value)
        {
        case SyntaxKind::Identifier:
        case SyntaxKind::PropertyAccessExpression:
        case SyntaxKind::ElementAccessExpression:
        case SyntaxKind::CallExpression:
        case SyntaxKind::AwaitExpression:
        case SyntaxKind::AsExpression:
        case SyntaxKind::NonNullExpression:
        case SyntaxKind::ConditionalExpression:
            break;
        default:
            return expression;
        }

        // (not one with a function in it, `new Map(xs.map((x) => [x.id, x]))`: made now, before the function is known to give
        // pairs, it is given a type for good)
        if (makesFunction(value))
        {
            return expression;
        }

        auto type = evaluate(value, genContext);
        auto tupleType = type ? dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(type)) : mlir_ts::TupleType();
        if (!tupleType || tupleType.size() == 0 || !isTupleOfElements(tupleType) || tupleType.getFields().back().isRest)
        {
            return expression;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> elements;
        elements.push_back(nf.createSpreadElement(expression));
        elements.back()->pos = expression->pos;
        elements.back()->_end = expression->_end;
        auto array = nf.createArrayLiteralExpression(elements, false);
        array->pos = expression->pos;
        array->_end = expression->_end;
        array->parent = expression->parent;
        return array.as<Expression>();
    }

    std::optional<NodeArray<Expression>> MLIRGenImpl::tuplesAsReadonlyArrays(const ReadonlyArrayParameters &parameters,
                                                                             NodeArray<Expression> arguments, const GenContext &genContext)
    {
        NodeArray<Expression> result;
        auto changed = false;
        for (auto [index, argument] : llvm::enumerate(arguments))
        {
            // (`f(...args, t)`: which parameter t is given for is not known here)
            auto known = llvm::none_of(llvm::make_range(arguments.begin(), arguments.begin() + index),
                                       [](Expression before) { return before == SyntaxKind::SpreadElement; });
            auto at = parameters.hasRest ? std::min(index, parameters.types.size() - 1) : index;
            auto type = known && at < parameters.types.size() ? TypeNode(parameters.types[at]) : TypeNode();
            auto given = type ? tupleAsReadonlyArray(argument, type, genContext) : argument;
            changed |= given.operator->() != argument.operator->();
            result.push_back(given);
        }

        result.pos = arguments.pos;
        result._end = arguments._end;
        return changed ? std::optional(result) : std::nullopt;
    }

    // an array literal that may be one of integers: of no element that is anything else as written, and of arrays of such ones
    bool MLIRGenImpl::isLiteralOfNumbers(ts::ArrayLiteralExpression arrayLiteral)
    {
        return arrayLiteral->elements.size() > 0 && llvm::all_of(arrayLiteral->elements, [](Expression element) {
                   switch ((SyntaxKind)element)
                   {
                   case SyntaxKind::ArrayLiteralExpression:
                       return isLiteralOfNumbers(element.as<ts::ArrayLiteralExpression>());
                   case SyntaxKind::NumericLiteral:
                   case SyntaxKind::Identifier:
                   case SyntaxKind::PrefixUnaryExpression:
                   case SyntaxKind::BinaryExpression:
                   case SyntaxKind::PropertyAccessExpression:
                   case SyntaxKind::ElementAccessExpression:
                   case SyntaxKind::CallExpression:
                   case SyntaxKind::ParenthesizedExpression:
                       return true;
                   default:
                       return false;
                   }
               });
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGenArrayLiteral(ts::ArrayLiteralExpression arrayLiteral, const GenContext &genContext)
    {
        auto location = loc(arrayLiteral);

        if (!genContext.arrayLiteralAsTuple && pairLiterals.contains(static_cast<const void *>(arrayLiteral.operator->())))
        {
            GenContext pairGenContext(genContext);
            pairGenContext.clearReceiverTypes();
            receiveOwnTuple(arrayLiteral, pairGenContext);
            auto result = mlirGenArrayLiteral(arrayLiteral, pairGenContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            // (`[1, name]` is a [number, string], not a [1, string])
            auto tupleType = dyn_cast<mlir_ts::TupleType>(V(result).getType());
            if (!tupleType || llvm::none_of(tupleType.getFields(), [](auto &field) { return isa<mlir_ts::LiteralType>(field.type); }))
            {
                return result;
            }

            SmallVector<mlir_ts::FieldInfo> fields(tupleType.getFields());
            for (auto &field : fields)
            {
                field.type = mth.stripLiteralType(field.type);
            }

            CAST_A(pair, location, getTupleType(fields), V(result), genContext);
            return pair;
        }

        // the strings of a tagged template, given to a generic tag
        if (auto raw = templateRawTexts.find(static_cast<const void *>(arrayLiteral.operator->())); raw != templateRawTexts.end())
        {
            SmallVector<mlir::Attribute> texts;
            SmallVector<mlir::Attribute> rawTexts;
            for (auto [element, rawText] : llvm::zip(arrayLiteral->elements, raw->second))
            {
                texts.push_back(getStringAttr(convertWideToUTF8(element.as<ts::StringLiteral>()->text)));
                rawTexts.push_back(getStringAttr(rawText));
            }

            auto strings = templateStringsArray(location, texts, rawTexts, genContext);
            if (auto *castOp = strings.failed_or_no_value() ? nullptr : V(strings).getDefiningOp();
                castOp && compileOptions.tracksOwnership() && !compileOptions.isRefCounted() && mlir::isa<mlir_ts::CastOp>(castOp))
            {
                castOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }

            return strings;
        }

        // given to the library's `Array<X>` (`const pairs: Array<[string, number]> = [["b", 2]]`): made as the X[] it holds,
        // as for `[string, number][]` - made of its own type, `(string | s32)[][]`, it could not be cast (#1863)
        if (auto receiverElement = genContext.receiverType ? libraryArrayElementType(genContext.receiverType) : mlir::Type())
        {
            GenContext arrayGenContext(genContext);
            arrayGenContext.clearReceiverTypes();
            arrayGenContext.receiverType = getArrayType(receiverElement);
            return mlirGen(arrayLiteral, arrayGenContext);
        }

        // `[E.A, E.B]`: an array of E. Each is a constant, the enum's value, and the array was of those: a `string[]`, whose
        // element could not index a `Record<E, T>` (#1601)
        Node pattern = genContext.destructuringPattern;
        if (!genContext.receiverType && !genContext.arrayLiteralAsTuple && !pattern
            && arrayLiteral->elements.size() > 0)
        {
            mlir_ts::EnumType enumType;
            auto allOfOneEnum = true;
            for (auto element : arrayLiteral->elements)
            {
                auto elementEnum = enumOfMemberAccess(element, genContext);
                allOfOneEnum = elementEnum && (!enumType || enumType == elementEnum);
                if (!allOfOneEnum)
                {
                    break;
                }

                enumType = elementEnum;
            }

            if (allOfOneEnum)
            {
                GenContext enumGenContext(genContext);
                enumGenContext.receiverType = getArrayType(enumType);
                return mlirGen(arrayLiteral, enumGenContext);
            }
        }

        // a literal given to a type alias that holds itself, `const j: J = [1, ["a"]]` of `type J = string | number | J[]`:
        // it is the J[] of it, and so is each one in it (it was an array of what is written there, which is no J)
        if (genContext.receiverType)
        {
            mlir_ts::ArrayType recursiveArray;
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(mth.stripOptionalType(genContext.receiverType)))
            {
                for (auto member : unionType.getTypes())
                {
                    if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(member);
                        arrayType && isa<mlir_ts::RecursiveAliasType>(arrayType.getStoredElement()))
                    {
                        recursiveArray = arrayType;
                    }
                }
            }

            if (recursiveArray)
            {
                GenContext recursiveGenContext(genContext);
                recursiveGenContext.receiverType = recursiveArray;
                return mlirGen(arrayLiteral, recursiveGenContext);
            }
        }

        // `const xs = [1, 2]`, given where a `number[]` is expected: that array, not one of integers which is copied there
        // (#2306, collectFieldsNumberAtUse)
        if (!genContext.receiverType && !genContext.arrayLiteralAsTuple && !pattern && isLiteralOfNumbers(arrayLiteral))
        {
            llvm::StringSet<> fields;
            mlir::Type numberArray;
            collectFieldsNumberAtUse(arrayLiteral, fields, genContext, &numberArray);
            if (numberArray)
            {
                GenContext numberGenContext(genContext);
                numberGenContext.clearReceiverTypes();
                numberGenContext.receiverType = numberArray;
                return mlirGen(arrayLiteral, numberGenContext);
            }
        }

        SmallVector<ArrayElement> values;
        struct ArrayInfo arrayInfo{};
        if (mlir::failed(processArrayValues(arrayLiteral->elements, values, arrayInfo, genContext)))
        {
            return mlir::failure();
        }

        return createArrayFromArrayInfo(location, values, arrayInfo, genContext);
    }

    // A record literal whose receiver is a class (`const p: P = { x: i, items: [i] }`, a P
    // parameter, a P result), built as the instance itself from its fields' values (#492). Not
    // for a class with a base (its storage holds the base's fields elsewhere), nor for a literal
    // missing one of the class's fields or holding one it has not, nor for a constant field other
    // than a number, a string or a boolean: those go through the slot and castTupleToClass.
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenObjectLiteralAsClassInstance(mlir::Location location,
        ObjectLiteralInfo &oli, const GenContext &genContext)
    {
        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(oli.receiverType);
        if (!classType)
        {
            return std::nullopt;
        }

        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo || !classInfo->baseClasses.empty())
        {
            return std::nullopt;
        }

        auto classFields = mlir::cast<mlir_ts::ClassStorageType>(classType.getStorageType()).getFields();
        SmallVector<mlir::Value> values;
        auto matched = 0;
        for (auto &classField : classFields)
        {
            auto name = dyn_cast_or_null<mlir::StringAttr>(classField.id);
            if (name && name.getValue().starts_with("."))
            {
                continue;
            }

            auto found = llvm::find_if(oli.fieldInfos, [&](auto &fieldInfo) { return fieldInfo.id == classField.id; });
            if (found == oli.fieldInfos.end())
            {
                return std::nullopt;
            }

            auto index = std::distance(oli.fieldInfos.begin(), found);
            auto toSet = llvm::find_if(oli.fieldsToSet, [&](auto &fieldToSet) { return fieldToSet.first == classField.id; });
            if (toSet != oli.fieldsToSet.end())
            {
                values.push_back(toSet->second);
            }
            else if (isa<mlir::IntegerAttr, mlir::FloatAttr, mlir::StringAttr, mlir::BoolAttr>(oli.values[index]))
            {
                values.push_back(builder.create<mlir_ts::ConstantOp>(location, found->type, oli.values[index]));
            }
            else if (auto arrayAttr = dyn_cast<mlir::ArrayAttr>(oli.values[index]))
            {
                // a constant array (`items: []`, `items: [1, 2]`): a heap array of the instance's own,
                // as in a literal built in a slot (#479)
                auto arrayType = dyn_cast<mlir_ts::ArrayType>(found->type);
                if (!arrayType)
                {
                    return std::nullopt;
                }

                auto literal = builder.create<mlir_ts::ConstantOp>(
                    location, getConstArrayType(arrayType.getElementType(), arrayAttr.size()), arrayAttr);
                auto copied = cast(location, arrayType, literal, genContext);
                if (copied.failed_or_no_value())
                {
                    return ValueOrLogicalResult(mlir::failure());
                }

                values.push_back(V(copied));
            }
            else
            {
                return std::nullopt;
            }

            matched++;
        }

        if (matched != static_cast<int>(oli.fieldInfos.size()))
        {
            return std::nullopt;
        }

        return NewClassInstanceWithSettingFields(location, classType, classFields, values, genContext);
    }

    // `const o = { d: 3 }; (o as { d: number }).d = 8`: d is an s32 (integer-literals-are-s32), so the assertion copied o, and what
    // was written through it was lost - or, of an array of such objects of different shapes, stored as another number (#2315). A
    // field the file asserts to be a number, of an object with the fields the asserted type has, is one.
    void MLIRGenImpl::fieldsAssertedNumbers(ObjectLiteralExpression objectLiteral, llvm::StringSet<> &fields)
    {
        if (!sourceFile)
        {
            return;
        }

        if (assertedShapesOf != sourceFile.operator->())
        {
            assertedShapesOf = sourceFile.operator->();
            assertedShapes.clear();

            llvm::StringMap<Node> declared;
            SmallVector<TypeNode> asserted;
            ts::visitPreorder(sourceFile, [&](Node node) {
                if (node == SyntaxKind::InterfaceDeclaration)
                {
                    declared[MLIRHelper::getName(node.as<InterfaceDeclaration>()->name)] = node;
                }
                else if (node == SyntaxKind::TypeAliasDeclaration)
                {
                    declared[MLIRHelper::getName(node.as<TypeAliasDeclaration>()->name)] = node;
                }
                else if (node == SyntaxKind::AsExpression)
                {
                    asserted.push_back(node.as<AsExpression>()->type);
                }
                else if (node == SyntaxKind::TypeAssertionExpression)
                {
                    asserted.push_back(node.as<TypeAssertion>()->type);
                }

                return true;
            });

            auto addShape = [&](auto members) {
                // (the objects in it are asserted with it: `o as { n: { q: number } }`, #2353)
                for (auto member : members)
                {
                    if (member == SyntaxKind::PropertySignature && member.template as<PropertySignature>()->type)
                    {
                        asserted.push_back(member.template as<PropertySignature>()->type);
                    }
                }

                AssertedShape shape;
                for (auto member : members)
                {
                    if (member != SyntaxKind::PropertySignature)
                    {
                        return;
                    }

                    auto property = member.template as<PropertySignature>();
                    if (property->name != SyntaxKind::Identifier && property->name != SyntaxKind::StringLiteral)
                    {
                        return;
                    }

                    auto fieldName = MLIRHelper::getName(property->name);
                    if (!property->questionToken)
                    {
                        shape.fields.push_back(fieldName);
                    }

                    if (property->type && property->type == SyntaxKind::NumberKeyword)
                    {
                        shape.numbers.push_back(fieldName);
                    }
                }

                if (!shape.numbers.empty())
                {
                    assertedShapes.push_back(shape);
                }
            };
            // (a type names itself in a member: each once)
            llvm::StringSet<> followed;
            for (size_t index = 0; index < asserted.size(); index++)
            {
                auto type = asserted[index];
                while (type && type == SyntaxKind::ParenthesizedType)
                {
                    type = type.as<ParenthesizedTypeNode>()->type;
                }

                if (type && type == SyntaxKind::ArrayType)
                {
                    asserted.push_back(type.as<ArrayTypeNode>()->elementType);
                    continue;
                }

                if (type && type == SyntaxKind::UnionType)
                {
                    for (auto member : type.as<UnionTypeNode>()->types)
                    {
                        asserted.push_back(member);
                    }

                    continue;
                }

                if (type && type == SyntaxKind::TypeReference && !type.as<TypeReferenceNode>()->typeArguments
                    && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier)
                {
                    auto typeName = MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName);
                    auto found = declared.find(typeName);
                    if (found == declared.end() || !followed.insert(typeName).second)
                    {
                        continue;
                    }

                    auto declaration = found->second;
                    if (declaration == SyntaxKind::InterfaceDeclaration)
                    {
                        if (!declaration.as<InterfaceDeclaration>()->heritageClauses)
                        {
                            addShape(declaration.as<InterfaceDeclaration>()->members);
                        }

                        continue;
                    }

                    type = declaration.as<TypeAliasDeclaration>()->type;
                    if (type && type != SyntaxKind::TypeLiteral)
                    {
                        asserted.push_back(type);
                        continue;
                    }
                }

                if (type && type == SyntaxKind::TypeLiteral)
                {
                    addShape(type.as<TypeLiteralNode>()->members);
                }
            }
        }

        if (assertedShapes.empty())
        {
            return;
        }

        llvm::StringSet<> given;
        for (auto property : objectLiteral->properties)
        {
            if (property == SyntaxKind::PropertyAssignment
                && (property.as<PropertyAssignment>()->name == SyntaxKind::Identifier
                    || property.as<PropertyAssignment>()->name == SyntaxKind::StringLiteral))
            {
                given.insert(MLIRHelper::getName(property.as<PropertyAssignment>()->name));
            }
            else if (property == SyntaxKind::ShorthandPropertyAssignment)
            {
                given.insert(MLIRHelper::getName(property.as<ShorthandPropertyAssignment>()->name));
            }
        }

        for (auto &shape : assertedShapes)
        {
            if (llvm::all_of(shape.fields, [&](auto &field) { return given.contains(field); }))
            {
                for (auto &field : shape.numbers)
                {
                    if (given.contains(field))
                    {
                        fields.insert(field);
                    }
                }
            }
        }
    }

    // The member of a union of shapes an object literal's literal fields name: every field of the member typed by a
    // literal (`kind: "a"`) that the object literal gives (`kind: "a"`, or `kind` of `const kind = "a"`) is given that
    // literal, and at least one is given. None, or more than one member: no member.
    // `const a = { hp: 100, x: 0 }; hurt(a)` of `hurt(u: Unit)`, Unit's fields `number` (#1316, USER RULING 2026-12-13
    // "type from first use"): the literal's integer fields are s32 (integer-literals-are-s32), so the call copied it into
    // Unit's layout and `hurt`'s change was lost. A literal declared into an untyped `const` or `let` looks at what its
    // variable is given to in the function (or the file) it is declared in - a call's argument, a typed variable's or
    // property's value, a returned value of a declared result - and a field such a type expects as `number` is typed
    // `number` here, so the variable is that object. Followed too: an alias (`const g = a`), an array it is pushed into
    // (`units.push(a)`), a property it is assigned to (`s.lead = a`), and a literal a function without a written result
    // returns, through the file's calls of that function and the variables declared from them
    // An array literal too: `const xs = [1, 2]; add(xs)` of `add(a: number[])` gave `add` a copy, and what it pushed was
    // lost (#2306)
    // A field an untyped literal makes `null` or `undefined` is of the type expected too (`emptyFields`)
    void MLIRGenImpl::collectFieldsNumberAtUse(Expression objectLiteral, llvm::StringSet<> &fields,
                                               const GenContext &genContext, mlir::Type *numberArray,
                                               llvm::StringMap<mlir::Type> *emptyFields)
    {
        // the names the literal is reached by, and the function a returned literal comes out of
        llvm::StringSet<> names;
        std::string returnedBy;
        // the functions whose calls give the object: that one, and those found on the way that return its variable
        // (`const get = () => shared; const s: S = get();`, #3023)
        llvm::StringSet<> returners;
        // the untyped variables made of a literal it is in (`const list = [shared]`), and the literal
        llvm::StringMap<Expression> holders;
        // the call the literal itself is an argument of
        Node givenTo;
        // the argument it is in, and where it is there, from outside: the property `.c` of an object, or `[]`, an element of an
        // array (`f({ props: { c: 1 } })`, #1594; `sum([{ unit: 12.5, qty: 2 }])`, #1786; `f({ rows: [{ c: 1 }] })`, #2963)
        Expression givenArgument = objectLiteral;
        SmallVector<std::string> givenPlace;

        // (each node of a tree from a work list: a recursion overflowed the stack on a long `a + b + c ...`, #1439)
        auto visitAll = [](Node from, std::function<void(Node)> each) {
            ts::visitPreorder(from, [&](Node node) {
                each(node);
                return true;
            });
        };

        Node parent = objectLiteral->parent;
        while (true)
        {
            // (a literal outside a call has no parent set: what holds it is found in the file)
            if (parent && parent == SyntaxKind::PropertyAssignment && parent.as<PropertyAssignment>()->initializer == givenArgument
                && parent.as<PropertyAssignment>()->name == SyntaxKind::Identifier && parent->parent
                && parent->parent == SyntaxKind::ObjectLiteralExpression)
            {
                givenPlace.insert(givenPlace.begin(), "." + MLIRHelper::getName(parent.as<PropertyAssignment>()->name));
                givenArgument = parent->parent.as<Expression>();
            }
            else if (!parent && sourceFile)
            {
                auto &uses = usesOfSourceFile();
                auto property = uses.propertyOf.lookup(givenArgument.operator->());
                auto list = uses.arrayOf.lookup(givenArgument.operator->());
                if (property.first && property.first.as<PropertyAssignment>()->initializer == givenArgument)
                {
                    givenPlace.insert(givenPlace.begin(), "." + MLIRHelper::getName(property.first.as<PropertyAssignment>()->name));
                    givenArgument = property.second.as<Expression>();
                }
                else if (list && llvm::is_contained(list.as<ArrayLiteralExpression>()->elements, givenArgument))
                {
                    givenPlace.insert(givenPlace.begin(), "[]");
                    givenArgument = list.as<Expression>();
                }
                else
                {
                    break;
                }
            }
            else
            {
                break;
            }

            parent = givenArgument->parent;
        }

        auto numbersOfList = [&]() {
            mlir::Type type = getNumberType();
            for (Node list = objectLiteral; list && list == SyntaxKind::ArrayLiteralExpression;)
            {
                type = getArrayType(type);
                auto elements = list.as<ArrayLiteralExpression>()->elements;
                list = elements.empty() ? Node() : Node(elements.front());
            }

            return type;
        };
        // (`xs.reduce((a, x) => [a[0] + x, a[1] + 1], [0, 0])`, #2992)
        if (Node call = numberArray && givenPlace.empty() && sourceFile ? usesOfSourceFile().argumentOf.lookup(givenArgument.operator->()) : Node();
            call && call == SyntaxKind::CallExpression && startsFold(call.as<CallExpression>(), givenArgument, genContext))
        {
            *numberArray = numbersOfList();
            return;
        }

        auto isInList = llvm::is_contained(givenPlace, "[]");
        if (!givenPlace.empty() && !parent && sourceFile)
        {
            auto &uses = usesOfSourceFile();
            if (auto variable = uses.variableOf.lookup(givenArgument.operator->());
                variable && variable.as<VariableDeclaration>()->initializer == givenArgument)
            {
                parent = variable;
            }
            else if (auto call = uses.argumentOf.lookup(givenArgument.operator->()))
            {
                parent = call;
            }
        }

        // an object a class field is made with, `pos = { x: 0, y: 0 }`: of numbers, as TypeScript has it, where the file gives it as
        // an object (`this.pos = p`, `move(this.pos)`) or others see it (addListsGiven, #2909). Where only its fields are used it
        // stays one of integers
        if (Node node = !numberArray && !parent && sourceFile ? usesOfSourceFile().fieldOf.lookup(givenArgument.operator->()) : Node())
        {
            auto field = node.as<PropertyDeclaration>();
            if (field->type || field->name != SyntaxKind::Identifier)
            {
                return;
            }

            auto &uses = usesOfSourceFile();
            auto name = MLIRHelper::getName(field->name);
            auto isGiven = (uses.exportsNames && !hasModifier(field, SyntaxKind::PrivateKeyword)) || uses.objectsGiven.contains(name)
                || (isInList && (uses.listsGiven.contains(name) || uses.innerListsGiven.contains(name)))
                || llvm::any_of(givenPlace, [&](const std::string &part) { return uses.objectsGiven.contains(StringRef(part).drop_front()); });
            for (auto property : isGiven ? objectLiteral.as<ObjectLiteralExpression>()->properties : NodeArray<ObjectLiteralElementLike>())
            {
                if (property == SyntaxKind::PropertyAssignment)
                {
                    fields.insert(MLIRHelper::getName(property.as<PropertyAssignment>()->name));
                }
                else if (property == SyntaxKind::ShorthandPropertyAssignment)
                {
                    fields.insert(MLIRHelper::getName(property.as<ShorthandPropertyAssignment>()->name));
                }
            }

            return;
        }

        if (parent && parent == SyntaxKind::VariableDeclaration)
        {
            auto declaration = parent.as<VariableDeclaration>();
            auto isGiven = [&](Expression yielded) { return yielded == givenArgument; };
            if (declaration->type || !yieldsExpression(declaration->initializer, isGiven) || declaration->name != SyntaxKind::Identifier)
            {
                return;
            }

            names.insert(MLIRHelper::getName(declaration->name.as<Identifier>()));
        }
        // ...or given itself to a generic function (`test({ n: 2 })`): its type parameter's constraint says what the
        // fields are (#1516). A parameter of a known type is the literal's receiver already.
        else if (parent && parent == SyntaxKind::CallExpression
                 && llvm::any_of(parent.as<CallExpression>()->arguments, [&](Expression argument) { return argument == givenArgument; }))
        {
            givenTo = parent;
        }
        // ...or returned by a function declared without a result type (`function make() { return { hp: 100 }; }`): the
        // calls of it the file makes, and the untyped variables declared from them, are where it goes
        else if (Node body = genContext.functionBody; genContext.funcOp && body && sourceFile)
        {
            // (what a function returns is asked of each literal in it: found once)
            auto [found, isNew] = usesOfSourceFile().returnedIn.try_emplace(body.operator->());
            auto &returned = found->second;
            if (isNew)
            {
                auto add = [&](Expression yielded) {
                    returned.insert(yielded.operator->());
                    return false;
                };
                // (`() => ({ n: 2 })`: the body is the literal)
                if (body != SyntaxKind::Block)
                {
                    yieldsExpression(body.as<Expression>(), add);
                }

                visitAll(body, [&](Node node) {
                    if (node == SyntaxKind::ReturnStatement && node.as<ReturnStatement>()->expression)
                    {
                        yieldsExpression(node.as<ReturnStatement>()->expression, add);
                    }
                });
            }

            if (!returned.contains(givenArgument.operator->()))
            {
                return;
            }

            if (auto node = usesOfSourceFile().functionOf.lookup(body.operator->()))
            {
                if (node == SyntaxKind::FunctionDeclaration)
                {
                    auto function = node.as<FunctionDeclaration>();
                    if (function->body == genContext.functionBody && !function->type && function->name &&
                        function->name == SyntaxKind::Identifier)
                    {
                        returnedBy = MLIRHelper::getName(function->name.as<Identifier>());
                    }
                }
                // ...or by a function a variable holds (`const make = () => ({ hp: 100 })`, #1518)
                else if (node == SyntaxKind::VariableDeclaration)
                {
                    auto variable = node.as<VariableDeclaration>();
                    if (!variable->type && variable->name == SyntaxKind::Identifier && variable->initializer &&
                        (variable->initializer == SyntaxKind::ArrowFunction ||
                         variable->initializer == SyntaxKind::FunctionExpression))
                    {
                        auto function = variable->initializer.as<FunctionLikeDeclarationBase>();
                        if (function->body == genContext.functionBody && !function->type)
                        {
                            returnedBy = MLIRHelper::getName(variable->name.as<Identifier>());
                        }
                    }
                }
            }
            if (returnedBy.empty())
            {
                return;
            }
        }
        else
        {
            return;
        }

        if (!returnedBy.empty())
        {
            returners.insert(returnedBy);
        }

        // the literal's own fields given an integer: only they may change
        llvm::StringSet<> integerFields;
        // (and those given null, true, or undefined)
        llvm::StringMap<bool> emptyGiven;
        if (numberArray)
        {
            integerFields.insert("[]");
        }

        for (auto property : numberArray ? NodeArray<ObjectLiteralElementLike>() : objectLiteral.as<ObjectLiteralExpression>()->properties)
        {
            if (property == SyntaxKind::PropertyAssignment)
            {
                auto assignment = property.as<PropertyAssignment>();
                if (assignment->name == SyntaxKind::Identifier || assignment->name == SyntaxKind::StringLiteral)
                {
                    integerFields.insert(MLIRHelper::getName(assignment->name));
                    auto isUndefined = assignment->initializer == SyntaxKind::Identifier
                                       && MLIRHelper::getName(assignment->initializer.as<Identifier>()) == UNDEFINED_NAME;
                    if (emptyFields && (isUndefined || assignment->initializer == SyntaxKind::NullKeyword))
                    {
                        emptyGiven[MLIRHelper::getName(assignment->name)] = !isUndefined;
                    }
                }
            }
            else if (property == SyntaxKind::ShorthandPropertyAssignment)
            {
                integerFields.insert(MLIRHelper::getName(property.as<ShorthandPropertyAssignment>()->name));
            }
        }

        if (integerFields.empty())
        {
            return;
        }

        // `ps.reduce((a, p) => ({ g: a.g + p.g }), { g: 0 })`: what the callback makes of it is not known to be whole, and was
        // cut to it (#2992)
        auto isStartOfFold = givenTo && startsFold(givenTo.as<CallExpression>(), givenArgument, genContext);
        for (auto &name : names)
        {
            auto &uses = usesOfSourceFile();
            for (auto at : isStartOfFold ? SmallVector<unsigned, 2>() : uses.usesOf.lookup(name.getKey()))
            {
                auto use = uses.uses[at];
                for (auto argument : use == SyntaxKind::CallExpression ? use.as<CallExpression>()->arguments : NodeArray<Expression>())
                {
                    isStartOfFold = isStartOfFold
                        || (argument == SyntaxKind::Identifier && MLIRHelper::getName(argument.as<Identifier>()) == name.getKey()
                            && startsFold(use.as<CallExpression>(), argument, genContext));
                }
            }
        }

        if (isStartOfFold)
        {
            if (numberArray)
            {
                *numberArray = numbersOfList();
                return;
            }

            for (auto &field : integerFields)
            {
                fields.insert(field.getKey());
            }
        }

        // the function (or, for the module's code, the file) the variable is declared in, as constLiteralFieldsWritten; a
        // returned literal's: the file its function's calls are in
        Node scope = genContext.funcOp && returnedBy.empty() ? Node(genContext.functionBody) : Node();
        if (!scope)
        {
            scope = sourceFile;
        }
        if (!scope)
        {
            return;
        }

        // (`xs` given where an `s32[]` is expected too: it stays an array of integers, and is copied where a `number[]` is)
        auto isGivenAsIntegers = false;
        auto keepIntegers = llvm::make_scope_exit([&]() {
            if (isGivenAsIntegers)
            {
                *numberArray = mlir::Type();
            }
        });

        // what is expected of a member of an object of the type: a field's type, a dictionary's value's
        auto memberExpected = [&](mlir::Type type, StringRef name) -> mlir::Type {
            type = type ? mth.stripOptionalType(type) : type;
            if (!isa_and_nonnull<mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ClassType>(type))
            {
                return mlir::Type();
            }

            if (auto valueType = dictionaryValueTypeOf(type, genContext))
            {
                return valueType;
            }

            return mth.getFieldTypeByFieldName(type, MLIRHelper::TupleFieldName(name, builder.getContext()));
        };

        std::function<void(mlir::Type)> expectsShape;
        // (a literal in an array literal: the element type of the array type expected, #1786)
        auto expects = [&](mlir::Type type) {
            for (auto &step : givenPlace)
            {
                if (!type)
                {
                    break;
                }

                if (step == "[]")
                {
                    auto arrayType = dyn_cast<mlir_ts::ArrayType>(mth.stripOptionalType(type));
                    type = arrayType ? arrayType.getElementType() : mlir::Type();
                }
                else
                {
                    type = memberExpected(type, StringRef(step).drop_front());
                }
            }

            expectsShape(type);
        };
        expectsShape = [&](mlir::Type type) {
            // (a type that is not known says nothing)
            if (!type)
            {
                return;
            }

            type = mth.stripOptionalType(type);
            // (`Unit | null`: its object members)
            if (auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(type))
            {
                for (auto member : unionType.getTypes())
                {
                    expectsShape(member);
                }

                return;
            }

            if (numberArray)
            {
                // (an array of arrays of numbers too, `number[][]`)
                auto innermost = type;
                while (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(innermost))
                {
                    innermost = arrayType.getElementType();
                }

                if (innermost != type && isa_and_nonnull<mlir_ts::NumberType>(innermost))
                {
                    *numberArray = type;
                }

                isGivenAsIntegers = isGivenAsIntegers || (innermost != type && isa_and_nonnull<mlir::IntegerType>(innermost));
                return;
            }

            // (put in an `any`: what is written there later may be anything)
            if (isa_and_nonnull<mlir_ts::AnyType, mlir_ts::UnknownType>(type))
            {
                for (auto &field : emptyGiven)
                {
                    emptyFields->try_emplace(field.getKey(), getAnyType());
                }
            }

            if (!type || !isa<mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ConstTupleType,
                              mlir_ts::ClassType>(type))
            {
                return;
            }

            for (auto &field : emptyGiven)
            {
                auto fieldId = MLIRHelper::TupleFieldName(field.getKey().str(), builder.getContext());
                auto fieldType = mth.getFieldTypeByFieldName(type, fieldId);
                // (`next?: N` of an interface is of N, marked as one that may be missing)
                if (auto interfaceType = dyn_cast<mlir_ts::InterfaceType>(type); interfaceType && fieldType)
                {
                    auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
                    auto *interfaceField = interfaceInfo ? interfaceInfo->findField(fieldId) : nullptr;
                    if (interfaceField && interfaceField->isConditional && !mth.isGenericType(fieldType))
                    {
                        fieldType = MLIRTypeHelper::storageTypeOfOptionalMember(fieldType);
                    }
                }

                if (takesEmptyField(fieldType, field.getValue()))
                {
                    emptyFields->try_emplace(field.getKey(), fieldType);
                }
            }

            for (auto &field : integerFields)
            {
                auto fieldId = MLIRHelper::TupleFieldName(field.getKey().str(), builder.getContext());
                auto fieldType = mth.getFieldTypeByFieldName(type, fieldId);
                // (one that an interface does not name as well: the object may be seen as another that does, #2927)
                if (fieldType ? isa<mlir_ts::NumberType>(fieldType) : isa<mlir_ts::InterfaceType>(type))
                {
                    fields.insert(field.getKey());
                }
            }
        };

        // the declarations of a name in the scope (in a function: every node of it)
        auto isWholeFile = sourceFile && scope.operator->() == Node(sourceFile).operator->();
        auto eachDeclared = [&](const std::string &name, std::function<void(Node)> each) {
            if (!isWholeFile)
            {
                visitAll(scope, each);
                return;
            }

            // (a copy: asked about a type, another file may be indexed)
            auto declared = usesOfSourceFile().declared.lookup(name);
            for (auto node : declared)
            {
                each(node);
            }
        };

        // (only a question: what the types it asks about say of themselves is no error of the program's)
        mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
        GenContext evalGenContext(genContext);
        evalGenContext.allowPartialResolve = true;

        // the variable, an alias of it, or (a returned literal) a call of its function
        auto isTheVariable = [&](Node node) {
            if (!node)
            {
                return false;
            }

            if (node == SyntaxKind::Identifier)
            {
                return names.contains(MLIRHelper::getName(node.as<Identifier>()));
            }

            if (!returners.empty() && node == SyntaxKind::CallExpression)
            {
                auto callee = node.as<CallExpression>()->expression;
                return callee == SyntaxKind::Identifier && returners.contains(MLIRHelper::getName(callee.as<Identifier>()));
            }

            return false;
        };

        // the type of an expression at a use: what it evaluates to, or for a name declared after the literal (not known
        // yet), its declaration's written type or its initializer's (`const s = new Squad()`)
        // (declared further down in its block, the name is another one's until then: a function `f` of the file)
        auto declaredLater = [&](Node expr) {
            auto declaration = sourceFile && expr == SyntaxKind::Identifier ? declarationOf(expr) : Node();
            return declaration && declaration == SyntaxKind::VariableDeclaration && (number)declaration->pos > (number)objectLiteral->pos
                ? declaration : Node();
        };

        auto typeOf = [&](Node expr) -> mlir::Type {
            if (auto declaration = declaredLater(expr))
            {
                auto variable = declaration.as<VariableDeclaration>();
                if (variable->type)
                {
                    return getType(variable->type, evalGenContext);
                }

                if (variable->initializer && !isTheVariable(variable->initializer))
                {
                    if (auto type = evaluate(variable->initializer, evalGenContext))
                    {
                        return type;
                    }
                }
            }

            if (auto type = evaluate(expr, evalGenContext))
            {
                return type;
            }

            if (expr != SyntaxKind::Identifier)
            {
                return mlir::Type();
            }

            auto exprName = MLIRHelper::getName(expr.as<Identifier>());
            mlir::Type found;
            eachDeclared(exprName, [&](Node node) {
                if (found || node != SyntaxKind::VariableDeclaration)
                {
                    return;
                }

                auto other = node.as<VariableDeclaration>();
                if (other->name != SyntaxKind::Identifier || MLIRHelper::getName(other->name.as<Identifier>()) != exprName)
                {
                    return;
                }

                if (other->type)
                {
                    found = getType(other->type, evalGenContext);
                }
                else if (other->initializer && !isTheVariable(other->initializer))
                {
                    found = evaluate(other->initializer, evalGenContext);
                }
            });
            return found;
        };

        // the variable given, or in a literal that is: `const h: Holder = { items: xs }`, `rows.push([xs])`
        // the array itself, `f(o.k)` of a `const o = { k: [3, 1, 2] }`
        auto isTheMember = [&](Node node) {
            if (!numberArray || givenPlace.empty() || isInList || givenTo)
            {
                return false;
            }

            for (auto name = givenPlace.rbegin(); name != givenPlace.rend(); ++name)
            {
                if (!node || node != SyntaxKind::PropertyAccessExpression
                    || MLIRHelper::getName(node.as<PropertyAccessExpression>()->name) != StringRef(*name).drop_front())
                {
                    return false;
                }

                node = node.as<PropertyAccessExpression>()->expression;
            }

            return isTheVariable(node);
        };

        std::function<void(Expression, mlir::Type)> expectsOf = [&](Expression given, mlir::Type type) {
            if (isTheMember(given))
            {
                expectsShape(type);
                return;
            }

            if (isTheVariable(given))
            {
                expects(type);
                return;
            }

            if (given && given == SyntaxKind::Identifier)
            {
                // (each once: a literal does not hold itself)
                if (auto holder = holders.lookup(MLIRHelper::getName(given.as<Identifier>())))
                {
                    expectsOf(holder, type);
                }

                return;
            }

            // (a list in it, `f(rows[1])` of a `const rows = [[0, 0], [0, 0]]`)
            if (numberArray && given && given == SyntaxKind::ElementAccessExpression)
            {
                auto listType = type ? mth.stripOptionalType(type) : type;
                if (isa_and_nonnull<mlir_ts::ArrayType>(listType))
                {
                    expectsOf(given.as<ElementAccessExpression>()->expression, getArrayType(listType));
                }

                return;
            }

            type = type ? mth.stripOptionalType(type) : type;
            if (!type || !given)
            {
                return;
            }

            if (given == SyntaxKind::ObjectLiteralExpression
                && isa<mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::TupleType, mlir_ts::ClassType>(type))
            {
                for (auto property : given.as<ObjectLiteralExpression>()->properties)
                {
                    auto isShorthand = property == SyntaxKind::ShorthandPropertyAssignment;
                    if (!isShorthand && property != SyntaxKind::PropertyAssignment)
                    {
                        continue;
                    }

                    auto name = isShorthand ? property.as<ShorthandPropertyAssignment>()->name.as<Node>()
                                            : property.as<PropertyAssignment>()->name.as<Node>();
                    if (name != SyntaxKind::Identifier)
                    {
                        continue;
                    }

                    auto value = isShorthand ? name.as<Expression>() : property.as<PropertyAssignment>()->initializer;
                    if (value == SyntaxKind::Identifier || value == SyntaxKind::ObjectLiteralExpression
                        || value == SyntaxKind::ArrayLiteralExpression)
                    {
                        expectsOf(value, memberExpected(type, MLIRHelper::getName(name)));
                    }
                }
            }
            else if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type); arrayType && given == SyntaxKind::ArrayLiteralExpression)
            {
                for (auto element : given.as<ts::ArrayLiteralExpression>()->elements)
                {
                    expectsOf(element, arrayType.getElementType());
                }
            }
        };

        // the variable, or a list in it
        auto isOfTheVariable = [&](Expression given) {
            while (numberArray && given && given == SyntaxKind::ElementAccessExpression)
            {
                given = given.as<ElementAccessExpression>()->expression;
            }

            return isTheVariable(given) || isTheMember(given);
        };

        auto isLiteralHolder = [](Expression given) {
            return given == SyntaxKind::ObjectLiteralExpression || given == SyntaxKind::ArrayLiteralExpression;
        };
        auto isHolderName = [&](Expression given) {
            return given && given == SyntaxKind::Identifier && holders.count(MLIRHelper::getName(given.as<Identifier>())) > 0;
        };
        auto holdsTheVariable = [&](Expression literal) {
            auto holds = false;
            visitAll(literal, [&](Node child) {
                holds = holds || (child == SyntaxKind::Identifier && isTheVariable(child))
                    || (child == SyntaxKind::ShorthandPropertyAssignment && isTheVariable(child.as<ShorthandPropertyAssignment>()->name));
            });
            return holds;
        };

        // a generic function's parameter typed by a type parameter, or of a type with one in it (`xs: T[]`, #2963): what its
        // constraint says
        auto constraintAt = [&](Expression callee, size_t index) {
            mlir::Type constraintType;
            evaluate(callee, [&](mlir::Value value) {
                         constraintType = constraintOfGenericParameter(value, index, evalGenContext, undefined, nullptr, nullptr,
                                                                        /*ofRest*/ true);
                     },
                     evalGenContext);
            // (none: a type parameter with no constraint, or not a generic function)
            return constraintType;
        };

        if (givenTo)
        {
            auto call = givenTo.as<CallExpression>();
            for (auto [index, argument] : llvm::enumerate(call->arguments))
            {
                if (argument == givenArgument)
                {
                    expects(constraintAt(call->expression, index));
                }
            }

            return;
        }

        // where in the variable the literal is
        std::string literalPlace;
        for (auto &step : givenPlace)
        {
            literalPlace += step;
        }

        // the variable is given, at the place, a value with a `number` at the paths: the literal has it there too
        auto takesNumbers = [&](const std::string &place, const std::set<std::string> &paths) {
            auto holdsNumbers = false;
            for (auto &path : paths)
            {
                auto full = place + path;
                // (nor what a function in it gives, `fs[0] = () => 0.5`)
                if (full.compare(0, literalPlace.size(), literalPlace) != 0 || full.find('(') != std::string::npos)
                {
                    continue;
                }

                auto rest = full.substr(literalPlace.size());
                // (a `number` in a list, not the element of one of integers that is written)
                holdsNumbers = holdsNumbers || (rest.compare(0, 2, "[]") == 0 && !path.empty());
                if (!numberArray && rest.size() > 1 && rest[0] == '.' && integerFields.contains(rest.substr(1)))
                {
                    fields.insert(rest.substr(1));
                }
            }

            if (numberArray && holdsNumbers)
            {
                mlir::Type listType = getNumberType();
                for (Expression list = objectLiteral; list == SyntaxKind::ArrayLiteralExpression;)
                {
                    listType = getArrayType(listType);
                    auto elements = list.as<ts::ArrayLiteralExpression>()->elements;
                    if (elements.size() == 0)
                    {
                        break;
                    }

                    list = elements.front();
                }

                expectsShape(listType);
            }
        };

        auto givenIn = [&](Node node) {
            // given to a call or a `new`: the parameter's type at its place
            if (node == SyntaxKind::CallExpression || node == SyntaxKind::NewExpression)
            {
                auto arguments = node == SyntaxKind::CallExpression ? node.as<CallExpression>()->arguments
                                                                    : node.as<NewExpression>()->arguments;
                auto callee = node == SyntaxKind::CallExpression ? node.as<CallExpression>()->expression
                                                                 : node.as<NewExpression>()->expression;
                // `xs.forEach((v, i, all: number[]) => { all[i] = 0; })`: the function is given the array itself (#2802)
                if (numberArray && node == SyntaxKind::CallExpression && callee == SyntaxKind::PropertyAccessExpression
                    && arguments.size() > 0 && isTheVariable(callee.as<PropertyAccessExpression>()->expression)
                    && (arguments.front() == SyntaxKind::ArrowFunction || arguments.front() == SyntaxKind::FunctionExpression))
                {
                    auto isReduce = MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name).find("reduce") == 0;
                    auto parameters = arguments.front().as<FunctionLikeDeclarationBase>()->parameters;
                    auto at = isReduce ? 3u : 2u;
                    if (parameters.size() > at && parameters[at]->type)
                    {
                        expects(getType(parameters[at]->type, evalGenContext));
                    }

                    // ...and its elements, arrays themselves: `rows.sort((p: number[], q: number[]) => p[0] - q[0])`
                    auto element = isReduce ? 1u : 0u;
                    if (parameters.size() > element && parameters[element]->type)
                    {
                        auto elementType = getType(parameters[element]->type, evalGenContext);
                        if (isa_and_nonnull<mlir_ts::ArrayType>(elementType))
                        {
                            expects(getArrayType(elementType));
                        }
                    }
                }

                for (auto [index, argument] : llvm::enumerate(arguments))
                {
                    auto isHeld = isLiteralHolder(argument);
                    if (!isHeld && !isOfTheVariable(argument) && !isHolderName(argument))
                    {
                        continue;
                    }

                    // (a literal that has it nowhere: nothing to ask)
                    if (isHeld && !holdsTheVariable(argument))
                    {
                        continue;
                    }

                    // the constructor of a class of the file: its parameter's written type (`new Squad(a)`)
                    if (node == SyntaxKind::NewExpression && callee == SyntaxKind::Identifier && sourceFile)
                    {
                        auto className = MLIRHelper::getName(callee.as<Identifier>());
                        auto classes = usesOfSourceFile().declared.lookup(className);
                        for (auto child : classes)
                        {
                            if (child != SyntaxKind::ClassDeclaration)
                            {
                                continue;
                            }

                            auto classDeclaration = child.as<ClassDeclaration>();
                            if (!classDeclaration->name || MLIRHelper::getName(classDeclaration->name) != className
                                || classDeclaration->typeParameters.size() > 0)
                            {
                                continue;
                            }

                            for (auto &member : classDeclaration->members)
                            {
                                if (member != SyntaxKind::Constructor)
                                {
                                    continue;
                                }

                                auto constructor = member.as<ConstructorDeclaration>();
                                if (constructor->body && index < constructor->parameters.size() && constructor->parameters[index]->type
                                    && !constructor->parameters[index]->dotDotDotToken)
                                {
                                    expectsOf(argument, getType(constructor->parameters[index]->type, evalGenContext));
                                }
                            }
                        }
                        continue;
                    }

                    // pushed into a typed array (`units.push(d)` of `units: Unit[]`): its element type
                    if (node == SyntaxKind::CallExpression && callee == SyntaxKind::PropertyAccessExpression)
                    {
                        auto access = callee.as<PropertyAccessExpression>();
                        auto method = MLIRHelper::getName(access->name);
                        if (method == "push" || method == "unshift")
                        {
                            if (auto arrayType = dyn_cast_or_null<mlir_ts::ArrayType>(
                                    mth.stripOptionalType(typeOf(access->expression))))
                            {
                                expectsOf(argument, arrayType.getElementType());
                                continue;
                            }
                        }
                    }

                    // (a function called where it is made that takes this one apart, `(([a, ...r]) => ...)(xs)`: typed by what it
                    // is given, functionTypeOfGivenArguments. Asked here, it was made with no type for it, and kept)
                    auto immediate = stripParentheses(callee.as<Expression>());
                    if (immediate == SyntaxKind::ArrowFunction || immediate == SyntaxKind::FunctionExpression)
                    {
                        auto parameters = immediate.as<FunctionLikeDeclarationBase>()->parameters;
                        if (llvm::any_of(parameters, [](ParameterDeclaration parameter) {
                                return !parameter->type && (parameter->name == SyntaxKind::ArrayBindingPattern
                                                            || parameter->name == SyntaxKind::ObjectBindingPattern); }))
                        {
                            if (index < parameters.size() && parameters[index]->type)
                            {
                                expectsOf(argument, getType(parameters[index]->type, evalGenContext));
                            }

                            continue;
                        }
                    }

                    mlir::Type calleeType;
                    if (node == SyntaxKind::CallExpression)
                    {
                        calleeType = declaredLater(callee) ? mlir::Type() : evaluate(callee, evalGenContext);

                        // (a method of an object made after the literal: `const s = new Store(); s.take(xs)`)
                        if (!calleeType && numberArray && callee == SyntaxKind::PropertyAccessExpression)
                        {
                            auto access = callee.as<PropertyAccessExpression>();
                            auto objectType = access->expression == SyntaxKind::Identifier ? typeOf(access->expression) : mlir::Type();
                            auto classType = objectType ? dyn_cast<mlir_ts::ClassType>(mth.stripOptionalType(objectType)) : mlir_ts::ClassType();
                            auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
                            if (auto *method = classInfo ? classInfo->findMethod(MLIRHelper::getName(access->name)) : nullptr;
                                method && method->funcType && !method->isStatic)
                            {
                                auto inputs = method->funcType.getInputs();
                                if (index + 1 < inputs.size() && !mth.isGenericType(inputs[index + 1]))
                                {
                                    expectsOf(argument, inputs[index + 1]);
                                }

                                continue;
                            }
                        }
                    }

                    if (calleeType && mth.isAnyFunctionType(calleeType))
                    {
                        auto params = mth.getParamsFromFuncRef(calleeType);
                        // (a method's own `this` comes first)
                        auto at = index + (isa<mlir_ts::BoundFunctionType>(calleeType) ? 1 : 0);
                        // (one of the rest, `f(...us: Unit[])`: an element of it)
                        if (mth.getVarArgFromFuncRef(calleeType) && at + 1 >= params.size() && !params.empty())
                        {
                            auto restType = dyn_cast<mlir_ts::ArrayType>(mth.stripOptionalType(params.back()));
                            auto isGeneric = mth.isGenericType(params.back());
                            expectsOf(argument, isGeneric ? constraintAt(callee, index) : restType ? restType.getElementType() : mlir::Type());
                        }
                        else if (at < params.size())
                        {
                            if (isa<mlir_ts::NamedGenericType>(mth.stripOptionalType(params[at])))
                            {
                                expectsOf(argument, constraintAt(callee, index));
                            }
                            // (`set(xs, 1.5)` of `set<T>(a: T[], v: T)`: T is what the other argument is)
                            else if (auto listType = dyn_cast<mlir_ts::ArrayType>(mth.stripOptionalType(params[at]));
                                     numberArray && listType && isa<mlir_ts::NamedGenericType>(listType.getElementType()))
                            {
                                auto first = at - index;
                                for (size_t other = 0; other < arguments.size() && first + other < params.size(); other++)
                                {
                                    if (other != index && params[first + other] == listType.getElementType()
                                        && isa_and_nonnull<mlir_ts::NumberType>(typeOf(arguments[other])))
                                    {
                                        expectsOf(argument, getArrayType(getNumberType()));
                                    }
                                }
                            }
                            else if (mth.isGenericType(params[at]))
                            {
                                expectsOf(argument, constraintAt(callee, index));
                            }
                            else
                            {
                                expectsOf(argument, params[at]);
                            }
                        }
                    }
                    // ...a function value declared after the literal (`const f = (u: Unit) => ...; f(a)`), not known
                    // yet: its parameter's written type
                    else if (callee == SyntaxKind::Identifier)
                    {
                        auto calleeName = MLIRHelper::getName(callee.as<Identifier>());
                        eachDeclared(calleeName, [&](Node child) {
                            // ...or a function declared after the one that returns the literal (#1518)
                            if (child == SyntaxKind::FunctionDeclaration)
                            {
                                auto function = child.as<FunctionDeclaration>();
                                if (function->name && function->name == SyntaxKind::Identifier &&
                                    MLIRHelper::getName(function->name.as<Identifier>()) == calleeName &&
                                    index < function->parameters.size() && function->parameters[index]->type &&
                                    function->typeParameters.size() == 0)
                                {
                                    expectsOf(argument, getType(function->parameters[index]->type, evalGenContext));
                                }
                            }

                            if (child == SyntaxKind::VariableDeclaration)
                            {
                                auto other = child.as<VariableDeclaration>();
                                if (other->name == SyntaxKind::Identifier &&
                                    MLIRHelper::getName(other->name.as<Identifier>()) == calleeName && other->initializer &&
                                    (other->initializer == SyntaxKind::ArrowFunction ||
                                     other->initializer == SyntaxKind::FunctionExpression))
                                {
                                    auto function = other->initializer.as<FunctionLikeDeclarationBase>();
                                    // (not a generic one's: its parameter's type names its type parameters, which mean
                                    // nothing here - asked, the type was a crash, tsc's mappedTypeInferenceAliasSubstitution)
                                    if (index < function->parameters.size() && function->parameters[index]->type &&
                                        function->typeParameters.size() == 0)
                                    {
                                        expectsOf(argument, getType(function->parameters[index]->type, evalGenContext));
                                    }
                                }
                            }
                        });
                    }
                }
            }

            // a typed variable given it: `const u: Unit = a`; an untyped one is an alias, its uses are the literal's too
            if (node == SyntaxKind::VariableDeclaration)
            {
                auto other = node.as<VariableDeclaration>();
                if (isTheVariable(other->initializer))
                {
                    if (other->type)
                    {
                        expects(getType(other->type, genContext));
                    }
                    else if (other->name == SyntaxKind::Identifier)
                    {
                        names.insert(MLIRHelper::getName(other->name.as<Identifier>()));
                    }
                }
                else if (other->type && other->initializer && (isLiteralHolder(other->initializer) || isHolderName(other->initializer)))
                {
                    expectsOf(other->initializer, getType(other->type, evalGenContext));
                }
                // (an untyped one of a literal it is in: where that one is given, it is)
                else if (!other->type && other->initializer && isLiteralHolder(other->initializer) && other->name == SyntaxKind::Identifier
                         && holdsTheVariable(other->initializer))
                {
                    holders.try_emplace(MLIRHelper::getName(other->name.as<Identifier>()), other->initializer);
                }
            }

            // returned as what the function is written to return: `function get(): number[] { return xs; }` (#2904)
            if (node == SyntaxKind::ReturnStatement || node == SyntaxKind::ArrowFunction)
            {
                auto isReturn = node == SyntaxKind::ReturnStatement;
                Expression returned;
                auto function = isReturn ? usesOfSourceFile().returnOf.lookup(node.operator->()) : node;
                if (isReturn)
                {
                    returned = node.as<ReturnStatement>()->expression;
                }
                else if (node.as<ArrowFunction>()->body != SyntaxKind::Block)
                {
                    returned = node.as<ArrowFunction>()->body.as<Expression>();
                }

                if (returned && function && (isLiteralHolder(returned) || isOfTheVariable(returned) || isHolderName(returned)))
                {
                    auto signature = function.as<FunctionLikeDeclarationBase>();
                    // (with no result written, a call of it is the object)
                    if (!signature->type && isTheVariable(returned) && !signature->asteriskToken
                        && !hasModifier(function, SyntaxKind::AsyncKeyword))
                    {
                        auto named = signature->body ? usesOfSourceFile().functionOf.lookup(Node(signature->body).operator->()) : Node();
                        Node name = !named ? Node()
                            : named == SyntaxKind::FunctionDeclaration ? Node(named.as<FunctionDeclaration>()->name)
                            : named == SyntaxKind::VariableDeclaration && !named.as<VariableDeclaration>()->type
                                ? Node(named.as<VariableDeclaration>()->name) : Node();
                        if (name && name == SyntaxKind::Identifier)
                        {
                            returners.insert(MLIRHelper::getName(name.as<Identifier>()));
                        }
                    }

                    if (signature->type && signature->typeParameters.size() == 0 && !signature->asteriskToken
                        && !hasModifier(function, SyntaxKind::AsyncKeyword))
                    {
                        expectsOf(returned, getType(signature->type, evalGenContext));
                    }
                }
            }

            // another list or object assigned to it, `xs = n`, `o.k = n`, `o = { n: 0.5 }`, `c[0] = p`: of numbers where that one is
            // (#2904, #2909). One whose type is not known yet, `xs = g()` of a `g` with no written result, is followed to where the
            // file makes it (#2905). (Only a `number` found there says something: of integers, or not known, the literal is
            // as it is, and the same list or object as the one given)
            if (node == SyntaxKind::BinaryExpression && node.as<BinaryExpression>()->operatorToken == SyntaxKind::EqualsToken)
            {
                auto binary = node.as<BinaryExpression>();
                // (where in the variable is written, and where in it the literal is)
                std::string place;
                Node root = binary->left;
                while (root == SyntaxKind::ElementAccessExpression || root == SyntaxKind::PropertyAccessExpression)
                {
                    auto isElement = root == SyntaxKind::ElementAccessExpression;
                    place = (isElement ? std::string("[]") : "." + MLIRHelper::getName(root.as<PropertyAccessExpression>()->name)) + place;
                    root = isElement ? Node(root.as<ElementAccessExpression>()->expression) : Node(root.as<PropertyAccessExpression>()->expression);
                }

                // (`o.n = v` writes a field, `xs[0] = v` an element: that is warned of. `rows[1] = xs` writes a list)
                auto isWithin = place.compare(0, literalPlace.size(), literalPlace) == 0;
                auto isAround = literalPlace.compare(0, place.size(), place) == 0;
                if (root == SyntaxKind::Identifier && isTheVariable(root) && !isTheVariable(binary->right) && (isAround || (numberArray && isWithin)))
                {
                    auto namesItself = false;
                    visitAll(binary->right, [&](Node child) { namesItself = namesItself || isTheVariable(child); });
                    std::set<std::string> paths;
                    auto assigned = namesItself ? mlir::Type() : typeOf(binary->right);
                    if (assigned && !mth.isNoneType(assigned))
                    {
                        numberPathsOfType(assigned, "", paths, 0);
                    }
                    else
                    {
                        numberPaths(binary->right, evalGenContext, paths, 0);
                    }

                    takesNumbers(place, paths);
                }
            }

            // assigned to a typed property: `s.lead = e` of `lead: Unit | null`
            if (node == SyntaxKind::BinaryExpression)
            {
                auto binary = node.as<BinaryExpression>();
                if (binary->operatorToken == SyntaxKind::EqualsToken && isTheVariable(binary->right) &&
                    binary->left == SyntaxKind::PropertyAccessExpression)
                {
                    auto access = binary->left.as<PropertyAccessExpression>();
                    if (auto objectType = typeOf(access->expression))
                    {
                        auto fieldId = MLIRHelper::TupleFieldName(MLIRHelper::getName(access->name), builder.getContext());
                        if (auto fieldType = mth.getFieldTypeByFieldName(mth.stripOptionalType(objectType), fieldId))
                        {
                            expects(fieldType);
                        }
                    }
                }
                // ...or to a variable or an element: `best = xs` of `let best: number[]`, `rows[i] = xs`
                else if (binary->operatorToken == SyntaxKind::EqualsToken && isTheVariable(binary->right) && !isTheVariable(binary->left)
                         && (binary->left == SyntaxKind::Identifier || binary->left == SyntaxKind::ElementAccessExpression))
                {
                    expects(typeOf(binary->left));

                    // (a variable that is of numbers by another one it is assigned, `o = { n: 0.5 }`: the two are one object)
                    if (binary->left == SyntaxKind::Identifier && sourceFile)
                    {
                        auto name = MLIRHelper::getName(binary->left.as<Identifier>());
                        auto places = usesOfSourceFile().usesOf.lookup(name);
                        for (auto use : places)
                        {
                            Node other = usesOfSourceFile().uses[use];
                            if (other != SyntaxKind::BinaryExpression)
                            {
                                continue;
                            }

                            auto assignment = other.as<BinaryExpression>();
                            if (assignment->left == SyntaxKind::Identifier && MLIRHelper::getName(assignment->left.as<Identifier>()) == name
                                && !isTheVariable(assignment->right))
                            {
                                std::set<std::string> paths;
                                numberPaths(assignment->right, evalGenContext, paths, 0);
                                takesNumbers("", paths);
                            }
                        }
                    }
                }
            }
        };

        // (a work list, not a recursion: #1439)
        if (!isWholeFile)
        {
            visitAll(scope, givenIn);
            // (its function returns the variable: the calls of it are in the file, where the names of the function are others')
            if (returners.empty() || !sourceFile)
            {
                return;
            }

            names.clear();
            holders.clear();
            scope = sourceFile;
            isWholeFile = true;
        }

        // The whole file: only what names the variable, in the file's order; a name found on the way (an alias) adds what
        // names it after there. (What it is asked about may index another file: nothing of the index is held meanwhile.)
        std::set<unsigned> pending;
        llvm::StringSet<> followed;
        auto follow = [&](StringRef name, unsigned from) {
            if (followed.insert(name).second)
            {
                for (auto use : usesOfSourceFile().usesOf.lookup(name))
                {
                    if (use >= from)
                    {
                        pending.insert(use);
                    }
                }
            }
        };
        for (auto &name : returners)
        {
            follow(name.getKey(), 0);
        }

        for (auto &name : names)
        {
            follow(name.getKey(), 0);
        }

        while (!pending.empty())
        {
            auto use = *pending.begin();
            pending.erase(pending.begin());
            Node node = usesOfSourceFile().uses[use];
            givenIn(node);
            for (auto &name : names)
            {
                follow(name.getKey(), use + 1);
            }

            for (auto &name : holders)
            {
                follow(name.getKey(), use + 1);
            }

            for (auto &name : returners)
            {
                follow(name.getKey(), 0);
            }
        }
    }

    void MLIRGenImpl::addAsyncNames(Node node, SourceFileUses &uses)
    {
        auto addHandled = [&](Node value) {
            if (value == SyntaxKind::Identifier)
            {
                uses.handled.insert(MLIRHelper::getName(value.as<Identifier>()));
            }
        };

        if (node == SyntaxKind::FunctionDeclaration)
        {
            auto function = node.as<FunctionDeclaration>();
            if (function->name && !function->asteriskToken && hasModifier(function, SyntaxKind::AsyncKeyword))
            {
                uses.asyncFunctions.insert(MLIRHelper::getName(function->name));
            }
        }
        else if (node == SyntaxKind::VariableDeclaration)
        {
            auto variable = node.as<VariableDeclaration>();
            if (variable->name == SyntaxKind::Identifier && variable->initializer && variable->initializer == SyntaxKind::ArrowFunction
                && hasModifier(variable->initializer.as<ArrowFunction>(), SyntaxKind::AsyncKeyword))
            {
                uses.asyncFunctions.insert(MLIRHelper::getName(variable->name.as<Identifier>()));
            }
        }
        else if (node == SyntaxKind::MethodDeclaration)
        {
            auto method = node.as<MethodDeclaration>();
            if (method->name && method->name == SyntaxKind::Identifier && !method->asteriskToken && hasModifier(method, SyntaxKind::AsyncKeyword))
            {
                uses.asyncMethods.insert(MLIRHelper::getName(method->name));
            }
        }
        else if (node == SyntaxKind::AwaitExpression)
        {
            addHandled(node.as<AwaitExpression>()->expression);
        }
        else if (node == SyntaxKind::PropertyAccessExpression
                 && MLIRHelper::getName(node.as<PropertyAccessExpression>()->name) == "catch")
        {
            addHandled(node.as<PropertyAccessExpression>()->expression);
        }
    }

    // Where in a value of the type a `number` is: "" is the value, "[]" an element of a list, ".n" a field
    void MLIRGenImpl::numberPathsOfType(mlir::Type type, const std::string &path, std::set<std::string> &paths, unsigned depth)
    {
        type = type ? mth.stripOptionalType(type) : type;
        if (!type || depth > 4)
        {
            return;
        }

        if (auto literalType = dyn_cast<mlir_ts::LiteralType>(type))
        {
            type = literalType.getElementType();
        }

        if (isa<mlir_ts::NumberType>(type))
        {
            paths.insert(path);
        }
        else if (auto constArrayType = dyn_cast<mlir_ts::ConstArrayType>(type))
        {
            numberPathsOfType(constArrayType.getElementType(), path + "[]", paths, depth + 1);
        }
        else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            numberPathsOfType(mth.convertConstTupleTypeToTupleType(constTupleType), path, paths, depth + 1);
        }
        else if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            numberPathsOfType(arrayType.getElementType(), path + "[]", paths, depth + 1);
        }
        else if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            for (auto member : unionType.getTypes())
            {
                numberPathsOfType(member, path, paths, depth + 1);
            }
        }
        else
        {
            if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
            {
                type = objectType.getStorageType();
            }

            if (auto tupleType = dyn_cast_or_null<mlir_ts::TupleType>(type))
            {
                for (auto &field : tupleType.getFields())
                {
                    if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id))
                    {
                        numberPathsOfType(field.type, path + "." + name.getValue().str(), paths, depth + 1);
                    }
                }
            }
        }
    }

    // The declaration a name used there is of: the innermost block's that has one
    Node MLIRGenImpl::declarationOf(Node used)
    {
        auto bindings = usesOfSourceFile().bindings.lookup(MLIRHelper::getName(used));
        auto at = (number)used->pos;
        Node found;
        number foundLength = 0;
        for (auto &binding : bindings)
        {
            auto length = binding.end - binding.begin;
            if (binding.begin <= at && at < binding.end && (!found || length < foundLength))
            {
                found = binding.declaration;
                foundLength = length;
            }
        }

        return found;
    }

    // A `number` given for a parameter that is an `int`, written so or by its default (`digits = 0`: the literal 0 is an int),
    // is made one, with a warning (USER RULING 2026-12-31)
    mlir::LogicalResult MLIRGenImpl::warnGivenToIntegers(mlir::Location location, mlir::Value callee, ArrayRef<mlir::Type> inputs,
                                                         ArrayRef<mlir::Value> operands)
    {
        if (isGeneratingDefaultLib() || isInHelperSource(location, GenContext()))
        {
            return mlir::success();
        }

        auto *calleeOp = callee ? callee.getDefiningOp() : nullptr;
        if (auto getMethodOp = dyn_cast_or_null<mlir_ts::GetMethodOp>(calleeOp))
        {
            calleeOp = getMethodOp.getOperand().getDefiningOp();
        }

        auto warnIfGiven = [&](size_t at, StringRef parameter) {
            // a function giving a number, for one giving an integer (`f(k, g = () => 1)`, #2946)
            if (at < operands.size() && at < inputs.size())
            {
                auto asked = resultOfFunctionValue(inputs[at]);
                auto given = resultOfFunctionValue(operands[at].getType());
                if (asked && given && isa<mlir::IntegerType, mlir::IndexType>(asked) && asked != getBooleanType()
                    && isa<mlir_ts::NumberType, mlir::FloatType>(mth.stripLiteralType(given)))
                {
                    emitWarning(location) << TSLANG_CODE(20905) << "a function giving a '" << to_print(mth.stripLiteralType(given))
                                          << "' is given for one giving an integer, so any fraction is dropped. Declare the parameter's type to keep it "
                                             "(e.g. `f: () => number`)";
                    return;
                }
            }

            if (at >= operands.size() || at >= inputs.size() || !isa<mlir::IntegerType, mlir::IndexType>(mth.stripOptionalType(inputs[at]))
                || !isa<mlir_ts::NumberType, mlir::FloatType>(mth.stripLiteralType(operands[at].getType())) || isWholeNumber(operands[at]))
            {
                return;
            }

            auto warning = emitWarning(location);
            warning << TSLANG_CODE(20905) << "a '" << to_print(mth.stripLiteralType(operands[at].getType())) << "' is given for ";
            if (parameter.empty())
            {
                warning << "a parameter that is an integer, so any fraction is dropped. Declare it 'number' to keep it, or give a whole number";
            }
            else
            {
                warning << "the parameter '" << parameter << "', an integer, so any fraction is dropped. Declare it 'number' (e.g. `" << parameter
                        << ": number`) to keep it, or give a whole number";
            }
        };

        // a function or a method by its name: those of the library say nothing, as JavaScript cuts what they are given too
        if (isa_and_nonnull<mlir_ts::SymbolRefOp, mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(calleeOp))
        {
            auto found = integerParameters.find(calleeOp->getAttrOfType<mlir::FlatSymbolRefAttr>("identifier").getValue());
            if (found != integerParameters.end() && inputs.size() >= found->second.first)
            {
                for (auto &[index, parameter] : found->second.second)
                {
                    warnIfGiven(inputs.size() - found->second.first + index, parameter);
                }
            }

            return mlir::success();
        }

        // a function held in a variable, or in an object
        for (size_t at = 0; at < inputs.size(); at++)
        {
            warnIfGiven(at, StringRef());
        }

        return mlir::success();
    }

    // Asks for the instance's type arguments to be numbers in the next generation, and for those of the instances it holds
    bool MLIRGenImpl::noteIntegerInstance(mlir::Type type)
    {
        auto classType = dyn_cast_or_null<mlir_ts::ClassType>(type);
        if (!classType || !wholeNumberPlaces || wholeNumberPlacesAreFinal)
        {
            return false;
        }

        auto noted = false;
        if (integerInstances.contains(classType.getName().getValue()))
        {
            wholeNumberPlaces->insert(integerInstanceKey(classType.getName().getValue()));
            noted = true;
        }

        if (auto classInfo = getClassInfoByFullName(classType.getName().getValue()))
        {
            for (auto &typeArg : classInfo->typeParamsWithArgs)
            {
                auto argument = typeArg.getValue().second;
                // (a class's own instances name it: `Node<Node<..>>` ends, each is a part of the one before)
                noted |= argument && argument != type && noteIntegerInstance(argument);
            }
        }

        return noted;
    }

    // ...when it is given as `type`, another instance of its class, which has a number where it has an integer
    bool MLIRGenImpl::noteIntegerInstanceGivenAs(mlir::Type valueType, mlir::Type type)
    {
        if (integerInstances.empty() || valueType == type)
        {
            return false;
        }

        auto classInfo = getClassInfoByFullName(mlir::cast<mlir_ts::ClassType>(type).getName().getValue());
        auto valueClassInfo = getClassInfoByFullName(mlir::cast<mlir_ts::ClassType>(valueType).getName().getValue());
        for (auto &typeArg : valueClassInfo->typeParamsWithArgs)
        {
            auto given = typeArg.getValue().second;
            auto found = classInfo->typeParamsWithArgs.find(typeArg.getKey());
            auto asked = found != classInfo->typeParamsWithArgs.end() ? found->getValue().second : mlir::Type();
            if (!given || !asked || given == asked)
            {
                continue;
            }

            auto ofInstances = isa<mlir_ts::ClassType>(given) && isa<mlir_ts::ClassType>(asked);
            if (ofInstances || instanceArgumentOfNumbers(given) == instanceArgumentOfNumbers(asked))
            {
                return noteIntegerInstance(valueType);
            }
        }

        return false;
    }

    // ...when it holds a list or an object of one of the types, which is given a `number`
    bool MLIRGenImpl::noteIntegerInstancesHolding(ArrayRef<mlir::Type> types)
    {
        auto noted = false;
        for (auto &instance : integerInstances)
        {
            auto instanceInfo = getClassInfoByFullName(instance.getKey());
            if (instanceInfo && llvm::any_of(instanceInfo->typeParamsWithArgs, [&](auto &typeArg) {
                    auto argument = typeArg.getValue().second;
                    return argument && instanceArgumentOfNumbers(argument) != argument && llvm::is_contained(types, argument);
                }))
            {
                noted |= noteIntegerInstance(instanceInfo->classType);
            }
        }

        return noted;
    }

    // The type argument with numbers for its integers, those of objects too
    mlir::Type MLIRGenImpl::instanceArgumentOfNumbers(mlir::Type type)
    {
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            return isa<mlir_ts::TupleType>(objectType.getStorageType())
                ? mlir::Type(getObjectType(instanceArgumentOfNumbers(objectType.getStorageType()))) : type;
        }

        if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(type))
        {
            return getArrayType(instanceArgumentOfNumbers(arrayType.getElementType()));
        }

        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            SmallVector<mlir_ts::FieldInfo> fields(tupleType.getFields().begin(), tupleType.getFields().end());
            for (auto &field : fields)
            {
                field.type = instanceArgumentOfNumbers(field.type);
            }

            return getTupleType(fields);
        }

        return integersAsNumbers(type);
    }

    // Is the value written here in full, but for plain values: `[["a", { n: 1, of: name }]]`?
    bool MLIRGenImpl::holdsOnlyLiterals(Node value, const GenContext &genContext, int depth)
    {
        if (!value || depth > 16)
        {
            return false;
        }

        if (value == SyntaxKind::ParenthesizedExpression)
        {
            return holdsOnlyLiterals(value.as<ParenthesizedExpression>()->expression, genContext, depth + 1);
        }

        if (value == SyntaxKind::ArrayLiteralExpression)
        {
            return llvm::all_of(value.as<ts::ArrayLiteralExpression>()->elements,
                                [&](auto element) { return holdsOnlyLiterals(element, genContext, depth + 1); });
        }

        if (value == SyntaxKind::ObjectLiteralExpression)
        {
            return llvm::all_of(value.as<ObjectLiteralExpression>()->properties, [&](Node property) {
                return property == SyntaxKind::PropertyAssignment
                           ? holdsOnlyLiterals(property.as<PropertyAssignment>()->initializer, genContext, depth + 1)
                       : property == SyntaxKind::ShorthandPropertyAssignment
                           ? holdsOnlyLiterals(property.as<ShorthandPropertyAssignment>()->name, genContext, depth + 1)
                           : false;
            });
        }

        if (value == SyntaxKind::SpreadElement)
        {
            return false;
        }

        auto type = evaluate(value.as<Expression>(), genContext);
        type = type ? mth.stripLiteralType(type) : type;
        return type && (mth.isNumericType(type) || isa<mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::NullType, mlir_ts::UndefinedType>(type));
    }

    // `m.set(k, v)` of an instance whose type arguments were inferred from whole numbers, by what is written for its arguments:
    // `{ n: 2.5 }` and a rest parameter's are made as the type asked for, and were cut before the call saw them. One that
    // stays so is no place for a `number`, as a variable of a whole number is none (checkStoredInWholeNumber)
    mlir::LogicalResult MLIRGenImpl::checkGivenToIntegerInstance(mlir::Location location, mlir::Value callee, mlir::Type calleeType,
                                                                 NodeArray<Expression> arguments, const GenContext &genContext)
    {
        if ((integerInstances.empty() && keptIntegerInstances.empty()) || !callee || !sourceFile || isGeneratingDefaultLib()
            || isInHelperSource(location, genContext))
        {
            return mlir::success();
        }

        auto *calleeOp = callee.getDefiningOp();
        auto identifier = calleeOp && calleeOp->getNumOperands() > 0 ? calleeOp->getAttrOfType<mlir::FlatSymbolRefAttr>("identifier")
                                                                     : mlir::FlatSymbolRefAttr();
        auto classType = identifier ? dyn_cast<mlir_ts::ClassType>(calleeOp->getOperand(0).getType()) : mlir_ts::ClassType();
        if (!classType)
        {
            return mlir::success();
        }

        auto isKept = !integerInstances.contains(classType.getName().getValue());
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        auto genericClassInfo = classInfo && classInfo->originClassType
            ? getGenericClassInfoByFullName(classInfo->originClassType.getName().getValue()) : GenericClassInfo::TypePtr();
        if ((isKept && !keptIntegerInstances.contains(classType.getName().getValue())) || !genericClassInfo || !genericClassInfo->classDeclaration)
        {
            return mlir::success();
        }

        auto inputs = mth.getParamsFromFuncRef(calleeType);
        auto methodName = identifier.getValue().rsplit('.').second;
        for (auto member : genericClassInfo->classDeclaration->members)
        {
            if (member != SyntaxKind::MethodDeclaration || MLIRHelper::getName(member.as<MethodDeclaration>()->name) != methodName)
            {
                continue;
            }

            auto parameters = member.as<MethodDeclaration>()->parameters;
            auto hidden = inputs.size() > parameters.size() ? inputs.size() - parameters.size() : 0;
            for (auto [index, argument] : llvm::enumerate(arguments))
            {
                if (parameters.empty() || argument == SyntaxKind::SpreadElement)
                {
                    break;
                }

                auto parameterIndex = std::min<size_t>(index, parameters.size() - 1);
                auto isRest = !!parameters[parameterIndex]->dotDotDotToken;
                if ((index > parameterIndex && !isRest) || parameterIndex + hidden >= inputs.size()
                    || !namesTypeParameter(parameters[parameterIndex]->type, classType))
                {
                    continue;
                }

                auto asked = mth.stripOptionalType(inputs[parameterIndex + hidden]);
                if (auto restType = isRest ? dyn_cast<mlir_ts::ArrayType>(asked) : mlir_ts::ArrayType())
                {
                    asked = restType.getElementType();
                }

                std::set<std::string> paths;
                numberPaths(argument, genContext, paths, 0);
                for (auto &path : paths)
                {
                    // the type at the path
                    auto type = asked;
                    StringRef rest(path);
                    while (type && !rest.empty())
                    {
                        type = mth.stripOptionalType(type);
                        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
                        {
                            type = objectType.getStorageType();
                        }

                        auto arrayType = dyn_cast<mlir_ts::ArrayType>(type);
                        auto tupleType = dyn_cast<mlir_ts::TupleType>(type);
                        type = mlir::Type();
                        if (arrayType && rest.consume_front("[]"))
                        {
                            type = arrayType.getElementType();
                        }
                        else if (tupleType && rest.consume_front("."))
                        {
                            auto name = rest.take_until([](char c) { return c == '.' || c == '[' || c == '('; });
                            rest = rest.drop_front(name.size());
                            for (auto &field : tupleType.getFields())
                            {
                                auto fieldName = dyn_cast_or_null<mlir::StringAttr>(field.id);
                                type = fieldName && fieldName.getValue() == name ? field.type : type;
                            }
                        }
                    }

                    type = type ? mth.stripOptionalType(type) : type;
                    if (!type || integersAsNumbers(type) == type)
                    {
                        continue;
                    }

                    if (!isKept)
                    {
                        noteIntegerInstance(classType);
                        return mlir::success();
                    }

                    emitError(location) << TSLANG_CODE(20904) << "a 'number' can't be put into a '" << to_print(classType)
                                        << "': its type arguments came from whole numbers, and it is made where other files can read it. "
                                        << "Write them (e.g. `new Map<string, number>([[\"a\", 0]])`)";
                    return mlir::failure();
                }
            }

            break;
        }

        return mlir::success();
    }

    // ...when a value that may be one, an `any`, is read as `type`: `a as Set<number>`
    void MLIRGenImpl::noteIntegerInstancesReadAs(mlir::Type type)
    {
        auto classType = integerInstances.empty() ? mlir_ts::ClassType() : dyn_cast<mlir_ts::ClassType>(type);
        auto classInfo = classType ? getClassInfoByFullName(classType.getName().getValue()) : ClassInfo::TypePtr();
        if (!classInfo || !classInfo->originClassType)
        {
            return;
        }

        for (auto &instance : integerInstances)
        {
            auto instanceInfo = getClassInfoByFullName(instance.getKey());
            if (instanceInfo && instanceInfo->originClassType == classInfo->originClassType)
            {
                noteIntegerInstanceGivenAs(instanceInfo->classType, type);
            }
        }
    }

    // Is a type parameter of the instance's class named in the type?
    bool MLIRGenImpl::namesTypeParameter(Node type, mlir::Type instanceType)
    {
        auto classInfo = getClassInfoByFullName(mlir::cast<mlir_ts::ClassType>(instanceType).getName().getValue());
        auto found = false;
        if (type && classInfo)
        {
            ts::visitPreorder(type, [&](Node node) {
                found |= node == SyntaxKind::Identifier && classInfo->typeParamsWithArgs.count(MLIRHelper::getName(node));
                return !found;
            });
        }

        return found;
    }

    // ...when a method of it is given a `number` for a parameter of its class's type parameter: `m.set("a", 0.5)`
    bool MLIRGenImpl::noteGivenToIntegerInstance(mlir::Value callee, mlir::Value thisValue, ArrayRef<mlir::Type> inputs, ArrayRef<mlir::Value> operands)
    {
        auto classType = thisValue && !integerInstances.empty() ? dyn_cast<mlir_ts::ClassType>(thisValue.getType()) : mlir_ts::ClassType();
        if (!classType || !integerInstances.contains(classType.getName().getValue()))
        {
            return false;
        }

        auto *calleeOp = callee ? callee.getDefiningOp() : nullptr;
        if (auto getMethodOp = dyn_cast_or_null<mlir_ts::GetMethodOp>(calleeOp))
        {
            calleeOp = getMethodOp.getOperand().getDefiningOp();
        }

        auto identifier = calleeOp ? calleeOp->getAttrOfType<mlir::FlatSymbolRefAttr>("identifier") : mlir::FlatSymbolRefAttr();
        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        auto genericClassInfo = classInfo && classInfo->originClassType
            ? getGenericClassInfoByFullName(classInfo->originClassType.getName().getValue()) : GenericClassInfo::TypePtr();
        if (!identifier || !genericClassInfo || !genericClassInfo->classDeclaration)
        {
            return false;
        }

        auto methodName = identifier.getValue().rsplit('.').second;
        for (auto at = (size_t)0; at < operands.size() && at < inputs.size(); at++)
        {
            auto asked = dyn_cast<mlir::IntegerType>(mth.stripOptionalType(inputs[at]));
            auto givenType = mth.stripLiteralType(mth.stripOptionalType(operands[at].getType()));
            auto givenInteger = dyn_cast<mlir::IntegerType>(givenType);
            auto isWider = givenInteger && asked && givenInteger.getWidth() > asked.getWidth() && operands[at].getDefiningOp<mlir_ts::ConstantOp>();
            if (!asked || (!isWider && (!isa<mlir_ts::NumberType, mlir::FloatType>(givenType) || isWholeNumber(operands[at]))))
            {
                continue;
            }

            for (auto member : genericClassInfo->classDeclaration->members)
            {
                if (member != SyntaxKind::MethodDeclaration || MLIRHelper::getName(member.as<MethodDeclaration>()->name) != methodName)
                {
                    continue;
                }

                // (`this` is before them)
                auto parameters = member.as<MethodDeclaration>()->parameters;
                auto hidden = inputs.size() > parameters.size() ? inputs.size() - parameters.size() : 0;
                if (at >= hidden && at - hidden < parameters.size() && namesTypeParameter(parameters[at - hidden]->type, classType))
                {
                    return noteIntegerInstance(classType);
                }
            }
        }

        return false;
    }

    // The type `new C(..)` makes, its type arguments inferred: of numbers where the generation before this one found that the
    // integers inferred do not do. In a file that exports, only one made in a block, as of a variable (wholeNumberKey)
    mlir_ts::ClassType MLIRGenImpl::instanceOfNumbers(mlir::Location location, NewExpression newExpression, GenericClassInfo::TypePtr genericClassInfo,
                                                      mlir_ts::ClassType classType, const GenContext &genContext)
    {
        // (in a generic's body the types are its type arguments')
        if (!wholeNumberPlaces || !sourceFile || isGeneratingDefaultLib() || !genContext.typeParamsWithArgs.empty()
            || isInHelperSource(location, genContext))
        {
            return classType;
        }

        auto &uses = usesOfSourceFile();
        auto made = uses.instancesMade.find((int64_t)(number)newExpression->pos);
        if (made == uses.instancesMade.end())
        {
            return classType;
        }

        auto isKept = (uses.isModule || convertWideToUTF8(sourceFile->fileName) != wholeNumberFile) && !made->second;

        auto classInfo = getClassInfoByFullName(classType.getName().getValue());
        if (!classInfo)
        {
            return classType;
        }

        auto hasIntegers = false;
        SmallVector<mlir::Type> typeArguments;
        for (auto &typeParam : genericClassInfo->typeParams)
        {
            auto found = classInfo->typeParamsWithArgs.find(typeParam->getName());
            auto argument = found != classInfo->typeParamsWithArgs.end() ? found->getValue().second : mlir::Type();
            if (!argument)
            {
                return classType;
            }

            // (objects made elsewhere are the instance's as they are: another type of them would be a copy)
            auto ofNumbers = integersAsNumbers(argument);
            if (ofNumbers == argument && instanceArgumentOfNumbers(argument) != argument
                && llvm::all_of(newExpression->arguments, [&](auto given) { return holdsOnlyLiterals(given, genContext); }))
            {
                ofNumbers = instanceArgumentOfNumbers(argument);
            }

            typeArguments.push_back(ofNumbers);
            hasIntegers |= ofNumbers != argument;
        }

        if (!hasIntegers)
        {
            return classType;
        }

        if (isKept)
        {
            keptIntegerInstances.insert(classType.getName().getValue());
            return classType;
        }

        if (!wholeNumberPlaces->count(integerInstanceKey(classType.getName().getValue())))
        {
            integerInstances.insert(classType.getName().getValue());
            return classType;
        }

        auto [result, specType] = instantiateSpecializedClassType(location, genericClassInfo->classType, typeArguments, genContext);
        auto ofNumbers = dyn_cast_or_null<mlir_ts::ClassType>(specType);
        return mlir::succeeded(result) && ofNumbers ? ofNumbers : classType;
    }

    std::vector<VariableDeclarationDOM::IntegerPlace> MLIRGenImpl::integerPlacesOfValue(Node value, const std::string &key, bool ofWhole, int depth)
    {
        std::vector<VariableDeclarationDOM::IntegerPlace> places;
        if (!value || depth > 16)
        {
            return places;
        }

        auto add = [&](const std::string &in, const std::vector<VariableDeclarationDOM::IntegerPlace> &added) {
            for (auto &place : added)
            {
                places.push_back({in + place.place, place.key, place.placeOfKey});
            }
        };

        switch ((SyntaxKind)value)
        {
        case SyntaxKind::ParenthesizedExpression:
            return integerPlacesOfValue(value.as<ParenthesizedExpression>()->expression, key, ofWhole, depth + 1);
        case SyntaxKind::NonNullExpression:
            return integerPlacesOfValue(value.as<NonNullExpression>()->expression, key, ofWhole, depth + 1);
        case SyntaxKind::ConditionalExpression:
            add("", integerPlacesOfValue(value.as<ConditionalExpression>()->whenTrue, key, ofWhole, depth + 1));
            add("", integerPlacesOfValue(value.as<ConditionalExpression>()->whenFalse, key, ofWhole, depth + 1));
            return places;
        case SyntaxKind::Identifier:
            if (auto variable = symbolTable.lookup(MLIRHelper::getName(value)); variable.second)
            {
                return variable.second->integerPlaces;
            }

            if (auto global = getGlobalsMap().lookup(MLIRHelper::getName(value)))
            {
                return global->integerPlaces;
            }

            // (a function by its name, `let g = one`: what it gives, #2946. Not one's to change, so an error is given)
            if (getFunctionMap().count(MLIRHelper::getName(value)))
            {
                places.push_back({"()", key, "()"});
            }

            return places;
        case SyntaxKind::ElementAccessExpression:
            return placesWithin(integerPlacesOfValue(value.as<ElementAccessExpression>()->expression, key, ofWhole, depth + 1), "[]");
        case SyntaxKind::PropertyAccessExpression:
        {
            auto access = value.as<PropertyAccessExpression>();
            auto name = MLIRHelper::getName(access->name);
            places = placesWithin(integerPlacesOfValue(access->expression, key, ofWhole, depth + 1), "." + name);
            // (a class's field)
            auto members = sourceFile ? usesOfSourceFile().membersOf.lookup(name) : SmallVector<Node, 1>();
            if (places.empty() && members.size() == 1 && members.front() == SyntaxKind::PropertyDeclaration
                && !members.front().as<PropertyDeclaration>()->type)
            {
                return integerPlacesOfValue(members.front().as<PropertyDeclaration>()->initializer, wholeNumberKey(members.front()), true, depth + 1);
            }

            return places;
        }
        case SyntaxKind::ArrayLiteralExpression:
            for (auto element : value.as<ts::ArrayLiteralExpression>()->elements)
            {
                add("[]", integerPlacesOfValue(element, key, false, depth + 1));
            }
            break;
        case SyntaxKind::ObjectLiteralExpression:
            for (auto property : value.as<ObjectLiteralExpression>()->properties)
            {
                if (property == SyntaxKind::PropertyAssignment)
                {
                    auto assignment = property.as<PropertyAssignment>();
                    add("." + MLIRHelper::getName(assignment->name), integerPlacesOfValue(assignment->initializer, key, false, depth + 1));
                }
                else if (property == SyntaxKind::ShorthandPropertyAssignment)
                {
                    Node name = property.as<ShorthandPropertyAssignment>()->name;
                    add("." + MLIRHelper::getName(name), integerPlacesOfValue(name, key, false, depth + 1));
                }
            }
            break;
        default:
            break;
        }

        // the literals written in it, by their places in the whole
        if (ofWhole)
        {
            std::vector<std::string> literals;
            integerPlacesOf(value.as<Expression>(), std::string(), literals);
            for (auto &literal : literals)
            {
                if (llvm::none_of(places, [&](auto &known) { return known.place == literal; }))
                {
                    places.push_back({literal, key, literal});
                }
            }
        }

        return places;
    }

    // Is the variable declared in a block, a function's or another, and not at the top of its file?
    bool MLIRGenImpl::isInBlock(Node declaration)
    {
        Node name = declaration.as<VariableDeclaration>()->name;
        if (name != SyntaxKind::Identifier)
        {
            return false;
        }

        auto bindings = usesOfSourceFile().bindings.lookup(MLIRHelper::getName(name));
        return llvm::any_of(bindings, [&](auto &binding) {
            return binding.declaration.operator->() == declaration.operator->() && binding.begin > 0;
        });
    }

    // The places of a declaration's whole numbers this file writes a `number` into: "" the variable, the parameter or the class's
    // field itself (`let total = 0; total += v` of a `v: number`, `f(0.5)` of `function f(a = 1)`), "[]" the elements of its
    // list (`t[i] = v`, `t.push(v)`), ".n" a field of its object. They are `number`s then, as in TypeScript. (USER RULING
    // 2026-12-31: values that are known choose the type)
    std::set<std::string> MLIRGenImpl::writtenNumberPlaces(Node declaration, const GenContext &genContext)
    {
        std::set<std::string> places;
        Node name, type;
        Expression initializer;
        if (declaration == SyntaxKind::VariableDeclaration)
        {
            auto variable = declaration.as<VariableDeclaration>();
            name = variable->name;
            type = variable->type;
            initializer = variable->initializer;
        }
        else if (declaration == SyntaxKind::Parameter)
        {
            auto parameter = declaration.as<ParameterDeclaration>();
            name = parameter->name;
            type = parameter->type;
            initializer = parameter->initializer;
        }
        else if (declaration == SyntaxKind::PropertyDeclaration)
        {
            auto field = declaration.as<PropertyDeclaration>();
            name = field->name;
            type = field->type;
            initializer = field->initializer;
        }

        // (a field's may be `#c` or `"c"`, which `this.#c = v` and `o.c = v` name as any other, #2971)
        auto isName = name && (name == SyntaxKind::Identifier
            || (declaration == SyntaxKind::PropertyDeclaration && (name == SyntaxKind::PrivateIdentifier || name == SyntaxKind::StringLiteral)));
        if (!sourceFile || !isName || type || !initializer || isGeneratingDefaultLib())
        {
            return places;
        }

        // (and those the generation before this one found, checkStoredInWholeNumber)
        if (auto key = wholeNumberKey(declaration); !key.empty())
        {
            for (auto &[ofKey, place] : *wholeNumberPlaces)
            {
                if (ofKey == key)
                {
                    places.insert(place);
                }
            }
        }

        std::vector<std::string> integers;
        integerPlacesOf(initializer, std::string(), integers);
        if (namesFunction(initializer))
        {
            integers.push_back("()");
        }

        if (integers.empty() || !writtenNumberAsked.insert(declaration.operator->()).second)
        {
            return places;
        }

        auto done = llvm::make_scope_exit([&]() { writtenNumberAsked.erase(declaration.operator->()); });
        // (a parameter whose default is a whole number is an `int`, whatever is given for it: warnGivenToIntegers)
        auto isParameter = declaration == SyntaxKind::Parameter;
        auto given = [&](Node value, const std::string &place) {
            std::set<std::string> paths;
            numberPaths(value, genContext, paths, 0);
            for (auto &path : paths)
            {
                if (llvm::is_contained(integers, place + path) && !(isParameter && (place + path).empty()))
                {
                    places.insert(place + path);
                }
            }
        };

        if (declaration == SyntaxKind::Parameter)
        {
            forEachArgumentOf(declaration, [&](Node argument) { given(argument, std::string()); });
        }

        // (a field by its name alone: `.n`)
        auto isField = declaration == SyntaxKind::PropertyDeclaration;
        auto writes = usesOfSourceFile().writesOf.lookup((isField ? "." : "") + MLIRHelper::getName(name));
        for (auto &write : writes)
        {
            if (!llvm::is_contained(integers, write.place) && !llvm::any_of(integers, [&](auto &place) { return StringRef(place).starts_with(write.place); }))
            {
                continue;
            }

            if (!isField && declarationOf(write.target).operator->() != declaration.operator->())
            {
                continue;
            }

            switch (write.operatorToken)
            {
            case SyntaxKind::SlashEqualsToken:
            case SyntaxKind::AsteriskAsteriskEqualsToken:
                if (!isParameter || !write.place.empty())
                {
                    places.insert(write.place);
                }
                break;
            case SyntaxKind::EqualsToken:
            case SyntaxKind::PlusEqualsToken:
            case SyntaxKind::MinusEqualsToken:
            case SyntaxKind::AsteriskEqualsToken:
            case SyntaxKind::PercentEqualsToken:
                given(write.value, write.place);
                break;
            default:
                break;
            }
        }

        return places;
    }

    // The arguments given for the parameter, in the calls this file has
    void MLIRGenImpl::forEachArgumentOf(Node parameter, llvm::function_ref<void(Node)> visit)
    {
        auto &uses = usesOfSourceFile();
        auto found = uses.parameterOf.find(parameter.operator->());
        if (found == uses.parameterOf.end())
        {
            return;
        }

        auto [function, index, className] = found->second;
        for (auto call : uses.calls)
        {
            auto isNew = call == SyntaxKind::NewExpression;
            Node callee = isNew ? Node(call.as<NewExpression>()->expression) : Node(call.as<CallExpression>()->expression);
            auto arguments = isNew ? call.as<NewExpression>()->arguments : call.as<CallExpression>()->arguments;
            if (arguments.size() <= index)
            {
                continue;
            }

            auto isCalled = false;
            if (isNew)
            {
                isCalled = function == SyntaxKind::Constructor && callee == SyntaxKind::Identifier && MLIRHelper::getName(callee) == className;
            }
            else if (callee == SyntaxKind::Identifier)
            {
                auto declaration = declarationOf(callee);
                if (declaration && declaration == SyntaxKind::VariableDeclaration)
                {
                    declaration = declaration.as<VariableDeclaration>()->initializer;
                }

                isCalled = declaration && declaration.operator->() == function.operator->();
            }
            else if (callee == SyntaxKind::PropertyAccessExpression)
            {
                auto members = uses.membersOf.lookup(MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name));
                isCalled = llvm::any_of(members, [&](Node member) {
                    return member.operator->() == function.operator->()
                        || (member == SyntaxKind::PropertyDeclaration
                            && Node(member.as<PropertyDeclaration>()->initializer).operator->() == function.operator->());
                });
            }

            if (isCalled)
            {
                visit(arguments[index]);
            }
        }
    }

    // Notes what is written to `target` (`x`, `x.n`, `x.t[i]`) under each name in it, with the place it is of that one's value
    void MLIRGenImpl::addWrite(Node target, Node value, SyntaxKind operatorToken, std::string place, SourceFileUses &uses)
    {
        for (;;)
        {
            if (target == SyntaxKind::ParenthesizedExpression)
            {
                target = target.as<ParenthesizedExpression>()->expression;
            }
            else if (target == SyntaxKind::NonNullExpression)
            {
                target = target.as<NonNullExpression>()->expression;
            }
            else if (target == SyntaxKind::ElementAccessExpression)
            {
                place = "[]" + place;
                target = target.as<ElementAccessExpression>()->expression;
            }
            else if (target == SyntaxKind::PropertyAccessExpression)
            {
                auto field = "." + MLIRHelper::getName(target.as<PropertyAccessExpression>()->name);
                uses.writesOf[field].push_back({target, value, operatorToken, place});
                place = field + place;
                target = target.as<PropertyAccessExpression>()->expression;
            }
            else
            {
                break;
            }
        }

        if (target == SyntaxKind::Identifier)
        {
            uses.writesOf[MLIRHelper::getName(target)].push_back({target, value, operatorToken, place});
        }
    }

    // The same of an expression by how the file writes it, for one whose type is not known yet: a function's result by what it
    // returns, a variable and a field by what they are made with. A place it can't follow, or that is of integers, is not named.
    void MLIRGenImpl::numberPaths(Node value, const GenContext &genContext, std::set<std::string> &paths, unsigned depth)
    {
        if (!value || !sourceFile || depth > 8)
        {
            return;
        }

        auto ofType = [&](Node typeNode) {
            mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
            numberPathsOfType(getType(typeNode, genContext), "", paths, 0);
        };
        auto ofPart = [&](Node object, const std::string &part) {
            std::set<std::string> objectPaths;
            numberPaths(object, genContext, objectPaths, depth + 1);
            for (auto &path : objectPaths)
            {
                if (path.compare(0, part.size(), part) == 0
                    && (path.size() == part.size() || path[part.size()] == '[' || path[part.size()] == '.' || path[part.size()] == '('))
                {
                    paths.insert(path.substr(part.size()));
                }
            }
        };
        auto intoPart = [&](Node member, const std::string &part) {
            std::set<std::string> memberPaths;
            numberPaths(member, genContext, memberPaths, depth + 1);
            for (auto &path : memberPaths)
            {
                paths.insert(part + path);
            }
        };
        std::function<void(Node, std::set<std::string> &)> ofResult = [&](Node function, std::set<std::string> &paths) {
            auto signature = function.as<FunctionLikeDeclarationBase>();
            // (`g(0.5)` of a `g<T>(v: T) { return [v]; }`: T is a number, and so what a list it returns is of)
            if (signature->typeParameters.size() > 0 && !signature->type)
            {
                for (auto [index, argument] : llvm::enumerate(value.as<CallExpression>()->arguments))
                {
                    if (index >= signature->parameters.size() || !signature->parameters[index]->type)
                    {
                        break;
                    }

                    auto namesTypeParameter = false;
                    ts::visitPreorder(signature->parameters[index]->type, [&](Node node) {
                        namesTypeParameter = namesTypeParameter
                            || (node == SyntaxKind::Identifier && llvm::any_of(signature->typeParameters, [&](TypeParameterDeclaration parameter) {
                                    return MLIRHelper::getName(parameter->name) == MLIRHelper::getName(node); }));
                        return true;
                    });
                    std::set<std::string> given;
                    if (namesTypeParameter)
                    {
                        numberPaths(argument, genContext, given, depth + 1);
                    }

                    if (!given.empty())
                    {
                        paths.insert("[]");
                    }
                }

                return;
            }

            // (an interface's method and a function's type have no body to read)
            auto hasBody = function != SyntaxKind::MethodSignature && function != SyntaxKind::FunctionType;
            if (signature->typeParameters.size() > 0 || (hasBody && signature->asteriskToken) || hasModifier(function, SyntaxKind::AsyncKeyword))
            {
                return;
            }

            if (signature->type)
            {
                mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
                numberPathsOfType(getType(signature->type, genContext), "", paths, 0);
                return;
            }

            if (!hasBody || !signature->body)
            {
                return;
            }

            if (signature->body != SyntaxKind::Block)
            {
                numberPaths(signature->body, genContext, paths, depth + 1);
                return;
            }

            SmallVector<Expression> returned;
            auto &returnOf = usesOfSourceFile().returnOf;
            ts::visitPreorder(signature->body, [&](Node node) {
                if (node == SyntaxKind::ReturnStatement && returnOf.lookup(node.operator->()).operator->() == function.operator->())
                {
                    returned.push_back(node.as<ReturnStatement>()->expression);
                }

                return true;
            });
            for (auto &expression : returned)
            {
                numberPaths(expression, genContext, paths, depth + 1);
            }
        };
        auto isFunction = [](Node node) {
            return node && (node == SyntaxKind::ArrowFunction || node == SyntaxKind::FunctionExpression);
        };
        // the one declaration of a name there: a parameter or a variable of the function, or the file's own (of two, none)
        // members of one name: what each gives, where all give the same
        auto ofMembers = [&](const std::string &name, llvm::function_ref<void(Node, std::set<std::string> &)> ofMember) {
            auto members = usesOfSourceFile().membersOf.lookup(name);
            std::set<std::string> first;
            for (size_t index = 0; index < members.size(); index++)
            {
                std::set<std::string> memberPaths;
                ofMember(members[index], memberPaths);
                if (index && memberPaths != first)
                {
                    return;
                }

                first = std::move(memberPaths);
            }

            paths.insert(first.begin(), first.end());
        };

        switch ((SyntaxKind)value)
        {
        // (what a function written here gives)
        case SyntaxKind::ArrowFunction:
        case SyntaxKind::FunctionExpression:
            if (value.as<FunctionLikeDeclarationBase>()->typeParameters.size() == 0)
            {
                std::set<std::string> given;
                ofResult(value, given);
                for (auto &path : given)
                {
                    paths.insert("()" + path);
                }
            }

            break;
        case SyntaxKind::ParenthesizedExpression:
            numberPaths(value.as<ParenthesizedExpression>()->expression, genContext, paths, depth + 1);
            break;
        case SyntaxKind::NonNullExpression:
            numberPaths(value.as<NonNullExpression>()->expression, genContext, paths, depth + 1);
            break;
        case SyntaxKind::AsExpression:
            ofType(value.as<AsExpression>()->type);
            break;
        case SyntaxKind::ConditionalExpression:
            numberPaths(value.as<ConditionalExpression>()->whenTrue, genContext, paths, depth + 1);
            numberPaths(value.as<ConditionalExpression>()->whenFalse, genContext, paths, depth + 1);
            break;
        case SyntaxKind::PrefixUnaryExpression:
            if ((SyntaxKind)value.as<PrefixUnaryExpression>()->_operator == SyntaxKind::MinusToken)
            {
                numberPaths(value.as<PrefixUnaryExpression>()->operand, genContext, paths, depth + 1);
            }
            break;
        case SyntaxKind::BinaryExpression:
        {
            auto binary = value.as<BinaryExpression>();
            switch ((SyntaxKind)binary->operatorToken)
            {
            case SyntaxKind::SlashToken:
            case SyntaxKind::AsteriskAsteriskToken:
                paths.insert("");
                break;
            case SyntaxKind::PlusToken:
            case SyntaxKind::MinusToken:
            case SyntaxKind::AsteriskToken:
            case SyntaxKind::PercentToken:
            {
                std::set<std::string> operands;
                numberPaths(binary->left, genContext, operands, depth + 1);
                numberPaths(binary->right, genContext, operands, depth + 1);
                if (operands.count(""))
                {
                    paths.insert("");
                }
                break;
            }
            case SyntaxKind::BarBarToken:
            case SyntaxKind::AmpersandAmpersandToken:
            case SyntaxKind::QuestionQuestionToken:
                numberPaths(binary->left, genContext, paths, depth + 1);
                numberPaths(binary->right, genContext, paths, depth + 1);
                break;
            case SyntaxKind::CommaToken:
            case SyntaxKind::EqualsToken:
                numberPaths(binary->right, genContext, paths, depth + 1);
                break;
            default:
                break;
            }
            break;
        }
        case SyntaxKind::ArrayLiteralExpression:
            for (auto element : value.as<ts::ArrayLiteralExpression>()->elements)
            {
                if (element == SyntaxKind::SpreadElement)
                {
                    numberPaths(element.as<SpreadElement>()->expression, genContext, paths, depth + 1);
                }
                else
                {
                    intoPart(element, "[]");
                }
            }
            break;
        case SyntaxKind::ObjectLiteralExpression:
            for (auto property : value.as<ObjectLiteralExpression>()->properties)
            {
                if (property == SyntaxKind::PropertyAssignment && property.as<PropertyAssignment>()->name == SyntaxKind::Identifier)
                {
                    intoPart(property.as<PropertyAssignment>()->initializer, "." + MLIRHelper::getName(property.as<PropertyAssignment>()->name));
                }
                else if (property == SyntaxKind::ShorthandPropertyAssignment)
                {
                    intoPart(property.as<ShorthandPropertyAssignment>()->name,
                             "." + MLIRHelper::getName(property.as<ShorthandPropertyAssignment>()->name));
                }
            }
            break;
        case SyntaxKind::ElementAccessExpression:
            ofPart(value.as<ElementAccessExpression>()->expression, "[]");
            break;
        case SyntaxKind::PropertyAccessExpression:
        {
            // a field of a class of the file, by its name: as fieldListType has it
            auto name = MLIRHelper::getName(value.as<PropertyAccessExpression>()->name);
            if (name == LENGTH_FIELD_NAME)
            {
                break;
            }

            ofMembers(name, [&](Node member, std::set<std::string> &paths) {
                if (member == SyntaxKind::PropertySignature)
                {
                    if (auto type = member.as<PropertySignature>()->type)
                    {
                        mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
                        numberPathsOfType(getType(type, genContext), "", paths, 0);
                    }

                    return;
                }

                if (member == SyntaxKind::GetAccessor)
                {
                    ofResult(member, paths);
                    return;
                }

                if (member != SyntaxKind::PropertyDeclaration)
                {
                    return;
                }

                auto field = member.as<PropertyDeclaration>();
                if (field->type)
                {
                    mlir::ScopedDiagnosticHandler quiet(builder.getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
                    numberPathsOfType(getType(field->type, genContext), "", paths, 0);
                }
                else if (auto places = writtenNumberPlaces(member, genContext); !places.empty())
                {
                    paths.insert(places.begin(), places.end());
                }
                else if (auto initializer = field->initializer)
                {
                    numberPaths(initializer, genContext, paths, depth + 1);
                    if (initializer == SyntaxKind::ArrayLiteralExpression && isLiteralOfNumbers(initializer.as<ts::ArrayLiteralExpression>()))
                    {
                        mlir::Type listType = builder.getIntegerType(32, true);
                        for (Expression list = initializer; list == SyntaxKind::ArrayLiteralExpression;
                             list = list.as<ts::ArrayLiteralExpression>()->elements.front())
                        {
                            listType = getArrayType(listType);
                            if (list.as<ts::ArrayLiteralExpression>()->elements.size() == 0)
                            {
                                break;
                            }
                        }

                        numberPathsOfType(fieldListType(listType, field), "", paths, 0);
                    }
                }
            });
            if (usesOfSourceFile().membersOf.lookup(name).empty())
            {
                ofPart(value.as<PropertyAccessExpression>()->expression, "." + name);
            }

            break;
        }
        case SyntaxKind::CallExpression:
        {
            auto callee = value.as<CallExpression>()->expression;
            if (callee == SyntaxKind::Identifier)
            {
                auto declaration = declarationOf(callee);
                if (declaration && declaration == SyntaxKind::FunctionDeclaration)
                {
                    ofResult(declaration, paths);
                }
                else if (declaration && declaration == SyntaxKind::VariableDeclaration
                         && isFunction(declaration.as<VariableDeclaration>()->initializer))
                {
                    ofResult(declaration.as<VariableDeclaration>()->initializer, paths);
                }
            }
            else if (callee == SyntaxKind::PropertyAccessExpression)
            {
                auto method = MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name);
                Node object = callee.as<PropertyAccessExpression>()->expression;
                if (object == SyntaxKind::Identifier && MLIRHelper::getName(object) == "Math" && !declarationOf(object))
                {
                    // (as isWholeNumber has it)
                    if (method == "abs" || method == "min" || method == "max")
                    {
                        for (auto argument : value.as<CallExpression>()->arguments)
                        {
                            numberPaths(argument, genContext, paths, depth + 1);
                        }
                    }
                    else if (method != "floor" && method != "ceil" && method != "round" && method != "trunc" && method != "sign"
                             && method != "imul" && method != "clz32")
                    {
                        paths.insert("");
                    }

                    break;
                }

                ofMembers(method, [&](Node member, std::set<std::string> &paths) {
                    if (member == SyntaxKind::MethodDeclaration || member == SyntaxKind::MethodSignature)
                    {
                        ofResult(member, paths);
                    }
                    else if (member == SyntaxKind::PropertyDeclaration && isFunction(member.as<PropertyDeclaration>()->initializer))
                    {
                        ofResult(member.as<PropertyDeclaration>()->initializer, paths);
                    }
                });
            }

            break;
        }
        case SyntaxKind::Identifier:
        {
            auto declaration = declarationOf(value);
            if (!declaration)
            {
                break;
            }

            auto isParameter = declaration == SyntaxKind::Parameter;
            Node type = isParameter ? Node(declaration.as<ParameterDeclaration>()->type)
                : declaration == SyntaxKind::VariableDeclaration ? Node(declaration.as<VariableDeclaration>()->type) : Node();
            if (type)
            {
                ofType(type);
            }
            // (`for (const e of all)`, `all.forEach((e) => ...)`: an element of the list)
            else if (auto list = usesOfSourceFile().elementOf.lookup(declaration.operator->()))
            {
                ofPart(list, "[]");
            }
            else if (auto places = writtenNumberPlaces(declaration, genContext); !places.empty())
            {
                paths.insert(places.begin(), places.end());
                if (declaration == SyntaxKind::VariableDeclaration)
                {
                    numberPaths(declaration.as<VariableDeclaration>()->initializer, genContext, paths, depth + 1);
                }
            }
            else if (declaration == SyntaxKind::VariableDeclaration)
            {
                numberPaths(declaration.as<VariableDeclaration>()->initializer, genContext, paths, depth + 1);
            }

            break;
        }
        default:
            if (mayBeFraction(value, usesOfSourceFile()))
            {
                paths.insert("");
            }
            break;
        }
    }

    // `v: number`, `xs: number[]`: a name that may give a fraction
    void MLIRGenImpl::addNumberName(Node name, Node type, SourceFileUses &uses)
    {
        if (!name || !type || name != SyntaxKind::Identifier)
        {
            return;
        }

        ts::visitPreorder(type, [&](Node part) {
            if (part == SyntaxKind::NumberKeyword)
            {
                uses.numberNames.insert(MLIRHelper::getName(name));
            }

            return true;
        });
    }

    // Is a value a `number`, by how it is written, and not a whole one: `0.5`, `a / 2`, `f()`, `v` of a `v: number`? (One this does
    // not see, and that a list of integers is given, is warned of.)
    bool MLIRGenImpl::mayBeFraction(Node value, const SourceFileUses &uses)
    {
        if (!value)
        {
            return false;
        }

        switch ((SyntaxKind)value)
        {
        case SyntaxKind::NumericLiteral:
            return value.as<NumericLiteral>()->text.find_first_of(S(".eE")) != string::npos;
        case SyntaxKind::Identifier:
            return uses.numberNames.contains(MLIRHelper::getName(value));
        case SyntaxKind::PropertyAccessExpression:
            return uses.numberNames.contains(MLIRHelper::getName(value.as<PropertyAccessExpression>()->name));
        case SyntaxKind::ElementAccessExpression:
            return mayBeFraction(value.as<ElementAccessExpression>()->expression, uses);
        case SyntaxKind::CallExpression:
            return true;
        case SyntaxKind::ParenthesizedExpression:
            return mayBeFraction(value.as<ParenthesizedExpression>()->expression, uses);
        case SyntaxKind::AsExpression:
            return mayBeFraction(value.as<AsExpression>()->expression, uses);
        case SyntaxKind::NonNullExpression:
            return mayBeFraction(value.as<NonNullExpression>()->expression, uses);
        case SyntaxKind::PrefixUnaryExpression:
            return (SyntaxKind)value.as<PrefixUnaryExpression>()->_operator != SyntaxKind::TildeToken
                && mayBeFraction(value.as<PrefixUnaryExpression>()->operand, uses);
        case SyntaxKind::ConditionalExpression:
            return mayBeFraction(value.as<ConditionalExpression>()->whenTrue, uses)
                || mayBeFraction(value.as<ConditionalExpression>()->whenFalse, uses);
        case SyntaxKind::BinaryExpression:
        {
            auto binary = value.as<BinaryExpression>();
            switch ((SyntaxKind)binary->operatorToken)
            {
            case SyntaxKind::AmpersandToken:
            case SyntaxKind::BarToken:
            case SyntaxKind::CaretToken:
            case SyntaxKind::LessThanLessThanToken:
            case SyntaxKind::GreaterThanGreaterThanToken:
            case SyntaxKind::GreaterThanGreaterThanGreaterThanToken:
                return false;
            case SyntaxKind::SlashToken:
            case SyntaxKind::AsteriskAsteriskToken:
            case SyntaxKind::SlashEqualsToken:
            case SyntaxKind::AsteriskAsteriskEqualsToken:
                return true;
            default:
                return mayBeFraction(binary->left, uses) || mayBeFraction(binary->right, uses);
            }
        }
        default:
            return false;
        }
    }

    // The fields whose lists are used as such, by name (whatever object they are read of). `onlyElements`: the reads met in
    // a node around them, which takes elements or the length only.
    void MLIRGenImpl::addListsGiven(Node node, llvm::DenseSet<const void *> &onlyElements, SourceFileUses &uses)
    {
        auto takesElements = [&](Node list) { onlyElements.insert(list.operator->()); };
        auto fieldOf = [](Node expression) -> std::string {
            while (expression == SyntaxKind::ElementAccessExpression)
            {
                expression = expression.as<ElementAccessExpression>()->expression;
            }

            return expression == SyntaxKind::PropertyAccessExpression ? MLIRHelper::getName(expression.as<PropertyAccessExpression>()->name)
                                                                     : std::string();
        };
        auto given = [&](const std::string &name) {
            uses.listsGiven.insert(name);
            uses.objectsGiven.insert(name);
        };
        switch ((SyntaxKind)node)
        {
        case SyntaxKind::PropertyAccessExpression:
        {
            auto access = node.as<PropertyAccessExpression>();
            auto name = MLIRHelper::getName(access->name);
            // (`this.pos.x`: a field of the object, not the object)
            uses.onlyMembers.insert(access->expression.operator->());
            if (!uses.onlyMembers.contains(node.operator->()))
            {
                uses.objectsGiven.insert(name);
            }

            if (name == LENGTH_FIELD_NAME)
            {
                takesElements(access->expression);
            }

            if (!onlyElements.contains(node.operator->()))
            {
                uses.listsGiven.insert(name);
            }

            break;
        }
        case SyntaxKind::ElementAccessExpression:
        {
            auto access = node.as<ElementAccessExpression>();
            takesElements(access->expression);
            if (!onlyElements.contains(node.operator->()) && access->expression == SyntaxKind::PropertyAccessExpression)
            {
                uses.innerListsGiven.insert(fieldOf(node));
            }

            // (`o["cells"]`)
            if (access->argumentExpression == SyntaxKind::StringLiteral)
            {
                given(MLIRHelper::getName(access->argumentExpression.as<Node>()));
            }

            break;
        }
        case SyntaxKind::BinaryExpression:
        {
            // an element written: whether by a `number` is looked at once the file's names are known (mayBeFraction)
            auto binary = node.as<BinaryExpression>();
            auto opCode = (SyntaxKind)binary->operatorToken;
            if (binary->left == SyntaxKind::ElementAccessExpression && opCode >= SyntaxKind::FirstAssignment && opCode <= SyntaxKind::LastAssignment)
            {
                if (auto field = fieldOf(binary->left); !field.empty())
                {
                    uses.elementsWritten.push_back({field, node});
                }
            }

            break;
        }
        case SyntaxKind::Parameter:
            addNumberName(node.as<ParameterDeclaration>()->name, node.as<ParameterDeclaration>()->type, uses);
            break;
        case SyntaxKind::VariableDeclaration:
            addNumberName(node.as<VariableDeclaration>()->name, node.as<VariableDeclaration>()->type, uses);
            uses.variablesMade.push_back(node);
            break;
        // taken out of the object: `const { cells } = o`, `{ cells: c }`
        case SyntaxKind::BindingElement:
        {
            auto element = node.as<BindingElement>();
            Node name = element->propertyName ? Node(element->propertyName) : Node(element->name);
            if (name == SyntaxKind::Identifier || name == SyntaxKind::StringLiteral)
            {
                given(MLIRHelper::getName(name));
            }

            break;
        }
        // an object of the class may be given for one of these, whose field is what it says
        case SyntaxKind::PropertySignature:
            if (auto name = node.as<PropertySignature>()->name; name == SyntaxKind::Identifier || name == SyntaxKind::StringLiteral)
            {
                given(MLIRHelper::getName(name));
            }
            break;
        // what others see of a class, or what its base or its interface has of the name
        case SyntaxKind::ClassDeclaration:
        case SyntaxKind::ClassExpression:
        {
            auto classLike = node.as<ClassLikeDeclaration>();
            if (!hasModifier(classLike, SyntaxKind::ExportKeyword) && classLike->heritageClauses.size() == 0)
            {
                break;
            }

            for (auto &member : classLike->members)
            {
                if (member == SyntaxKind::PropertyDeclaration && member.as<PropertyDeclaration>()->name == SyntaxKind::Identifier
                    && !hasModifier(member, SyntaxKind::PrivateKeyword))
                {
                    given(MLIRHelper::getName(member.as<PropertyDeclaration>()->name));
                }
            }

            break;
        }
        case SyntaxKind::ExportDeclaration:
        case SyntaxKind::ExportAssignment:
            uses.exportsNames = true;
            break;
        case SyntaxKind::ForOfStatement:
        {
            // (its elements: lists themselves in a list of lists)
            auto list = node.as<ForOfStatement>()->expression;
            takesElements(list);
            if (list == SyntaxKind::PropertyAccessExpression)
            {
                uses.innerListsGiven.insert(fieldOf(list));
            }

            break;
        }
        case SyntaxKind::PropertyDeclaration:
            if (auto field = node.as<PropertyDeclaration>(); field->type && field->name == SyntaxKind::Identifier)
            {
                given(MLIRHelper::getName(field->name));
                addNumberName(field->name, field->type, uses);
            }
            break;
        default:
            break;
        }
    }

    const MLIRGenImpl::SourceFileUses &MLIRGenImpl::usesOfSourceFile()
    {
        auto &cached = sourceFileUses[sourceFile.operator->()];
        if (cached)
        {
            return *cached;
        }

        cached = std::make_shared<SourceFileUses>();
        auto &uses = *cached;
        uses.file = sourceFile;

        // what a value given there may be known by: a variable, a called function, or either in a literal
        auto use = [&](Node node, unsigned at) {
            auto named = [&](Node name) {
                if (name && name == SyntaxKind::Identifier)
                {
                    auto &places = uses.usesOf[MLIRHelper::getName(name.as<Identifier>())];
                    if (places.empty() || places.back() != at)
                    {
                        places.push_back(at);
                    }
                }
            };
            if (!node)
            {
                return;
            }

            named(node);
            if (node == SyntaxKind::PropertyAccessExpression || node == SyntaxKind::ElementAccessExpression)
            {
                Node object = node;
                while (object == SyntaxKind::PropertyAccessExpression || object == SyntaxKind::ElementAccessExpression)
                {
                    object = object == SyntaxKind::PropertyAccessExpression ? object.as<PropertyAccessExpression>()->expression
                                                                            : object.as<ElementAccessExpression>()->expression;
                }

                named(object);
            }
            else if (node == SyntaxKind::CallExpression)
            {
                named(node.as<CallExpression>()->expression);
            }
            else if (node == SyntaxKind::ObjectLiteralExpression || node == SyntaxKind::ArrayLiteralExpression)
            {
                ts::visitPreorder(node, [&](Node inner) {
                    named(inner);
                    if (inner == SyntaxKind::ShorthandPropertyAssignment)
                    {
                        named(inner.as<ShorthandPropertyAssignment>()->name);
                    }

                    return true;
                });
            }
        };
        auto declares = [&](Node name, Node node) {
            if (name && name == SyntaxKind::Identifier)
            {
                uses.declared[MLIRHelper::getName(name.as<Identifier>())].push_back(node);
            }
        };

        // the blocks around the node, as [begin, end)
        for (auto statement : sourceFile->statements)
        {
            uses.isModule = uses.isModule || statement == SyntaxKind::ExportDeclaration || statement == SyntaxKind::ExportAssignment
                || hasModifier(statement, SyntaxKind::ExportKeyword);
        }

        auto parametersOf = [&](Node function, const std::string &className) {
            size_t index = 0;
            for (auto parameter : function.as<SignatureDeclarationBase>()->parameters)
            {
                // (`this: T` is none of the arguments)
                if (parameter->name == SyntaxKind::Identifier && MLIRHelper::getName(parameter->name) == THIS_NAME)
                {
                    continue;
                }

                uses.parameterOf[parameter.operator->()] = {function, index++, className};
            }
        };

        SmallVector<std::pair<number, number>> blocks{{0, std::numeric_limits<number>::max()}};
        llvm::DenseSet<const void *> onlyElements;
        ts::visitPreorder(sourceFile, [&](Node node) {
            // (a node's own block is around it; one that has ended is not)
            while (blocks.size() > 1 && (number)node->pos >= blocks.back().second)
            {
                blocks.pop_back();
            }

            if (node == SyntaxKind::NewExpression)
            {
                uses.instancesMade[(int64_t)(number)node->pos] = blocks.back().first > 0;
            }

            if (node == SyntaxKind::BindingElement)
            {
                uses.declarations.insert(node.operator->());
                if (blocks.back().first > 0)
                {
                    uses.elementsInBlock.insert(node.operator->());
                }
            }

            auto binds = [&](Node name) {
                if (name && name == SyntaxKind::Identifier)
                {
                    uses.bindings[MLIRHelper::getName(name)].push_back({node, blocks.back().first, blocks.back().second});
                }
            };
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::VariableDeclaration:
                binds(node.as<VariableDeclaration>()->name);
                break;
            case SyntaxKind::Parameter:
                binds(node.as<ParameterDeclaration>()->name);
                break;
            case SyntaxKind::FunctionDeclaration:
                binds(node.as<FunctionDeclaration>()->name);
                break;
            default:
                break;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Block:
            case SyntaxKind::CaseBlock:
            case SyntaxKind::CatchClause:
            case SyntaxKind::ForStatement:
            case SyntaxKind::ForOfStatement:
            case SyntaxKind::ForInStatement:
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::Constructor:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
                blocks.push_back({(number)node->pos, node->_end});
                break;
            default:
                break;
            }

            if (node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::FunctionExpression || node == SyntaxKind::ArrowFunction
                || node == SyntaxKind::MethodDeclaration)
            {
                parametersOf(node, std::string());
            }
            else if (node == SyntaxKind::ClassDeclaration && node.as<ClassDeclaration>()->name)
            {
                for (auto member : node.as<ClassDeclaration>()->members)
                {
                    if (member == SyntaxKind::Constructor)
                    {
                        parametersOf(member, MLIRHelper::getName(node.as<ClassDeclaration>()->name));
                    }
                }
            }

            if (node == SyntaxKind::VariableDeclaration || node == SyntaxKind::Parameter || node == SyntaxKind::PropertyDeclaration)
            {
                uses.declarations.insert(node.operator->());
            }

            addListsGiven(node, onlyElements, uses);
            addNamesWritten(node, uses.written, uses.assigned);
            addAsyncNames(node, uses);
            unsigned at = uses.uses.size();
            if (node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::FunctionExpression || node == SyntaxKind::ArrowFunction
                || node == SyntaxKind::MethodDeclaration || node == SyntaxKind::GetAccessor)
            {
                auto body = node.as<FunctionLikeDeclarationBase>()->body;
                if (node == SyntaxKind::ArrowFunction && body && body != SyntaxKind::Block)
                {
                    uses.uses.push_back(node);
                    use(body, at);
                }
                else if (body)
                {
                    // (the innermost function's, met last)
                    ts::visitPreorder(body, [&](Node inner) {
                        if (inner == SyntaxKind::ReturnStatement)
                        {
                            uses.returnOf[inner.operator->()] = node;
                        }

                        return inner != SyntaxKind::FunctionDeclaration && inner != SyntaxKind::FunctionExpression
                            && inner != SyntaxKind::ArrowFunction && inner != SyntaxKind::ClassDeclaration
                            && inner != SyntaxKind::ClassExpression && inner != SyntaxKind::ObjectLiteralExpression;
                    });
                }
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::ArrayLiteralExpression:
                for (auto element : node.as<ArrayLiteralExpression>()->elements)
                {
                    uses.arrayOf.try_emplace(element.operator->(), node);
                }
                break;
            case SyntaxKind::ObjectLiteralExpression:
                for (auto property : node.as<ObjectLiteralExpression>()->properties)
                {
                    if (property == SyntaxKind::PropertyAssignment
                        && property.as<PropertyAssignment>()->name == SyntaxKind::Identifier)
                    {
                        uses.propertyOf.try_emplace(property.as<PropertyAssignment>()->initializer.operator->(), std::make_pair(Node(property), node));
                    }
                }
                break;
            case SyntaxKind::ForOfStatement:
                if (auto loop = node.as<ForOfStatement>(); loop->initializer == SyntaxKind::VariableDeclarationList)
                {
                    for (auto declaration : loop->initializer.as<VariableDeclarationList>()->declarations)
                    {
                        uses.elementOf[declaration.operator->()] = loop->expression;
                    }
                }
                break;
            case SyntaxKind::PropertySignature:
            case SyntaxKind::MethodSignature:
            case SyntaxKind::GetAccessor:
                if (Node name = node == SyntaxKind::PropertySignature ? Node(node.as<PropertySignature>()->name)
                        : node == SyntaxKind::MethodSignature ? Node(node.as<MethodSignature>()->name) : Node(node.as<GetAccessorDeclaration>()->name);
                    name == SyntaxKind::Identifier)
                {
                    uses.membersOf[MLIRHelper::getName(name)].push_back(node);
                }
                break;
            case SyntaxKind::PropertyDeclaration:
            case SyntaxKind::MethodDeclaration:
            {
                if (node == SyntaxKind::PropertyDeclaration && node.as<PropertyDeclaration>()->initializer)
                {
                    uses.fieldOf.try_emplace(node.as<PropertyDeclaration>()->initializer.operator->(), node);
                }

                Node name = node == SyntaxKind::PropertyDeclaration ? Node(node.as<PropertyDeclaration>()->name)
                                                                    : Node(node.as<MethodDeclaration>()->name);
                if (name == SyntaxKind::Identifier)
                {
                    uses.membersOf[MLIRHelper::getName(name)].push_back(node);
                }
                break;
            }
            case SyntaxKind::ClassDeclaration:
                declares(node.as<ClassDeclaration>()->name, node);
                break;
            case SyntaxKind::FunctionDeclaration:
                declares(node.as<FunctionDeclaration>()->name, node);
                if (auto body = node.as<FunctionDeclaration>()->body)
                {
                    uses.functionOf[body.operator->()] = node;
                }
                break;
            case SyntaxKind::VariableDeclaration:
            {
                auto variable = node.as<VariableDeclaration>();
                declares(variable->name, node);
                if (variable->initializer)
                {
                    uses.variableOf.try_emplace(variable->initializer.operator->(), node);
                    if (variable->initializer == SyntaxKind::ArrowFunction || variable->initializer == SyntaxKind::FunctionExpression)
                    {
                        if (auto body = variable->initializer.as<FunctionLikeDeclarationBase>()->body)
                        {
                            uses.functionOf[body.operator->()] = node;
                        }
                    }

                    uses.uses.push_back(node);
                    use(variable->initializer, at);
                }
                break;
            }
            case SyntaxKind::CallExpression:
                uses.uses.push_back(node);
                uses.calls.push_back(node);
                for (auto argument : node.as<CallExpression>()->arguments)
                {
                    uses.argumentOf.try_emplace(argument.operator->(), node);
                }

                // (`xs.push(v)`, `xs.fill(v)`)
                if (Node callee = node.as<CallExpression>()->expression; callee == SyntaxKind::PropertyAccessExpression)
                {
                    auto method = MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name);
                    if (method == "push" || method == "unshift" || method == "fill")
                    {
                        for (auto argument : node.as<CallExpression>()->arguments)
                        {
                            addWrite(callee.as<PropertyAccessExpression>()->expression, argument, SyntaxKind::EqualsToken, "[]", uses);
                            if (method == "fill")
                            {
                                break;
                            }
                        }
                    }
                }

                for (auto argument : node.as<CallExpression>()->arguments)
                {
                    use(argument, at);
                }

                if (auto call = node.as<CallExpression>(); call->expression == SyntaxKind::PropertyAccessExpression && call->arguments.size() > 0
                    && (call->arguments.front() == SyntaxKind::ArrowFunction || call->arguments.front() == SyntaxKind::FunctionExpression))
                {
                    auto method = MLIRHelper::getName(call->expression.as<PropertyAccessExpression>()->name);
                    auto parameters = call->arguments.front().as<FunctionLikeDeclarationBase>()->parameters;
                    if (parameters.size() > 0
                        && (method == "forEach" || method == "map" || method == "filter" || method == "some" || method == "every" || method == "find"))
                    {
                        uses.elementOf[parameters.front().operator->()] = call->expression.as<PropertyAccessExpression>()->expression;
                    }
                }

                // (`xs.forEach((v, i, all: number[]) => ...)`: the function is given xs)
                if (node.as<CallExpression>()->expression == SyntaxKind::PropertyAccessExpression
                    && node.as<CallExpression>()->arguments.size() > 0
                    && (node.as<CallExpression>()->arguments.front() == SyntaxKind::ArrowFunction
                        || node.as<CallExpression>()->arguments.front() == SyntaxKind::FunctionExpression))
                {
                    use(node.as<CallExpression>()->expression.as<PropertyAccessExpression>()->expression, at);
                }
                break;
            case SyntaxKind::ReturnStatement:
                if (node.as<ReturnStatement>()->expression)
                {
                    uses.uses.push_back(node);
                    use(node.as<ReturnStatement>()->expression, at);
                }
                break;
            case SyntaxKind::NewExpression:
                uses.uses.push_back(node);
                uses.calls.push_back(node);
                for (auto argument : node.as<NewExpression>()->arguments)
                {
                    use(argument, at);
                }
                break;
            case SyntaxKind::BinaryExpression:
                if (auto binary = node.as<BinaryExpression>(); (SyntaxKind)binary->operatorToken >= SyntaxKind::FirstAssignment
                    && (SyntaxKind)binary->operatorToken <= SyntaxKind::LastAssignment)
                {
                    addWrite(binary->left, binary->right, (SyntaxKind)binary->operatorToken, std::string(), uses);
                }

                if (node.as<BinaryExpression>()->operatorToken == SyntaxKind::EqualsToken)
                {
                    uses.uses.push_back(node);
                    use(node.as<BinaryExpression>()->left, at);
                    use(node.as<BinaryExpression>()->right, at);
                }
                break;
            default:
                break;
            }

            return true;
        });

        // (a variable by what it is made with, in the order of the file)
        for (auto &variable : uses.variablesMade)
        {
            auto declaration = variable.as<VariableDeclaration>();
            if (!declaration->type && declaration->name == SyntaxKind::Identifier && mayBeFraction(declaration->initializer, uses))
            {
                uses.numberNames.insert(MLIRHelper::getName(declaration->name));
            }
        }

        for (auto &[field, assignment] : uses.elementsWritten)
        {
            auto binary = assignment.as<BinaryExpression>();
            auto opCode = (SyntaxKind)binary->operatorToken;
            if (opCode == SyntaxKind::SlashEqualsToken || opCode == SyntaxKind::AsteriskAsteriskEqualsToken || mayBeFraction(binary->right, uses))
            {
                uses.listsGiven.insert(field);
            }
        }

        return uses;
    }

    mlir::Type MLIRGenImpl::unionMemberNamedByLiteral(mlir_ts::UnionType unionType, ObjectLiteralExpression objectLiteral,
                                                      const GenContext &genContext)
    {
        // the literal's fields whose values are literals: their names and their literal types (none: `undefined`)
        llvm::SmallVector<std::pair<mlir::Attribute, llvm::SmallVector<mlir_ts::LiteralType>>> givenLiterals;
        // the names of all the fields it gives, and whether it may give more (a spread)
        llvm::SmallVector<mlir::Attribute> givenNames;
        auto hasSpread = false;
        for (auto &item : objectLiteral->properties)
        {
            Node name;
            Expression value;
            if (item == SyntaxKind::SpreadAssignment)
            {
                hasSpread = true;
                continue;
            }

            if (item == SyntaxKind::MethodDeclaration || item == SyntaxKind::GetAccessor || item == SyntaxKind::SetAccessor)
            {
                if (auto fieldId = TupleFieldName(item.as<NamedDeclaration>()->name, genContext))
                {
                    givenNames.push_back(fieldId);
                }

                continue;
            }

            if (item == SyntaxKind::PropertyAssignment)
            {
                name = item.as<PropertyAssignment>()->name;
                value = item.as<PropertyAssignment>()->initializer;
            }
            else if (item == SyntaxKind::ShorthandPropertyAssignment)
            {
                name = item.as<ShorthandPropertyAssignment>()->name;
                value = item.as<ShorthandPropertyAssignment>()->name;
            }
            else
            {
                continue;
            }

            auto fieldId = TupleFieldName(name, genContext);
            if (!fieldId)
            {
                continue;
            }

            givenNames.push_back(fieldId);

            // `undefined`: the member whose field may be left out (`disc: undefined` for `{ disc?: false; ... }`)
            if (value == SyntaxKind::Identifier && value.as<Identifier>()->escapedText == S(UNDEFINED_NAME))
            {
                givenLiterals.push_back({fieldId, {}});
                continue;
            }

            // a template of literals only (`${"s"}`) is the text it makes, as TypeScript evaluates it
            if (value == SyntaxKind::TemplateExpression)
            {
                auto templateExpr = value.as<TemplateExpression>();
                auto text = convertWideToUTF8(templateExpr->head->text);
                auto allLiterals = true;
                for (auto &span : templateExpr->templateSpans)
                {
                    if (span->expression != SyntaxKind::StringLiteral)
                    {
                        allLiterals = false;
                        break;
                    }

                    text += convertWideToUTF8(span->expression.as<ts::StringLiteral>()->text);
                    text += convertWideToUTF8(span->literal->text);
                }

                if (allLiterals)
                {
                    givenLiterals.push_back({fieldId, {mlir_ts::LiteralType::get(builder.getStringAttr(text), getStringType())}});
                }

                continue;
            }

            if (value != SyntaxKind::StringLiteral && value != SyntaxKind::NumericLiteral && value != SyntaxKind::TrueKeyword
                && value != SyntaxKind::FalseKeyword && value != SyntaxKind::Identifier
                && value != SyntaxKind::NoSubstitutionTemplateLiteral)
            {
                continue;
            }

            // (a value of several, `op: "add" | "mul"`, names the member that takes each, #2749)
            SmallVector<mlir_ts::LiteralType> literals;
            if (auto valueType = evaluate(value, genContext); valueType && isOneOfLiterals(valueType, literals))
            {
                givenLiterals.push_back({fieldId, literals});
            }
        }

        mlir::Type found;
        for (auto member : unionType.getTypes())
        {
            // (a shape that names its own union is an interface: `{ k: "neg"; e: Expr }` of Expr, #2749)
            if (!isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::InterfaceType>(member))
            {
                continue;
            }

            llvm::SmallVector<mlir_ts::FieldInfo> fields;
            if (mlir::failed(mth.getFields(member, fields)))
            {
                continue;
            }

            auto named = false;
            auto conflicts = false;
            for (auto &field : fields)
            {
                SmallVector<mlir_ts::LiteralType> fieldLiterals;
                if (!isOneOfLiterals(mth.stripOptionalType(field.type), fieldLiterals))
                {
                    continue;
                }

                auto isOptional = isa<mlir_ts::OptionalType>(field.type);
                auto given = false;
                for (auto &[id, literals] : givenLiterals)
                {
                    if (id != field.id)
                    {
                        continue;
                    }

                    given = true;
                    if (literals.empty() ? isOptional : eachIsAmong(literals, fieldLiterals))
                    {
                        named = true;
                    }
                    else
                    {
                        conflicts = true;
                    }
                }

                // a literal field the object literal leaves out: the member, when the field may be left out (`{ cb }` for
                // `{ disc: true; cb } | { disc?: false; cb }`); never a member it must be given to
                if (!given && !hasSpread && !llvm::is_contained(givenNames, field.id))
                {
                    // (and only when the member has every field the object literal gives: `{ b: "s" }` is not a
                    // `{ mode?: "x"; a: number }` beside a `{ b: string }`)
                    if (isOptional)
                    {
                        named = named || llvm::all_of(givenNames, [&](mlir::Attribute givenName) {
                            return llvm::any_of(fields, [&](auto &memberField) { return memberField.id == givenName; });
                        });
                    }
                    else
                    {
                        conflicts = true;
                    }
                }
            }

            if (named && !conflicts)
            {
                if (found)
                {
                    return mlir::Type();
                }

                found = member;
            }
        }

        // no literal names one: a field the object literal gives that a member has as `never` rules that member out
        // (`{ href: "..." }` for `{ href: string; ... } | { href?: never; ... }`); the one member left, if one is
        if (!found)
        {
            mlir::Type left;
            auto leftCount = 0;
            auto ruledOut = 0;
            for (auto member : unionType.getTypes())
            {
                llvm::SmallVector<mlir_ts::FieldInfo> fields;
                if (!isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(member) || mlir::failed(mth.getFields(member, fields)))
                {
                    return mlir::Type();
                }

                auto givesNever = llvm::any_of(fields, [&](auto &field) {
                    return mth.isNeverField(field.type) && llvm::is_contained(givenNames, field.id);
                });
                if (givesNever)
                {
                    ruledOut++;
                    continue;
                }

                left = member;
                leftCount++;
            }

            if (leftCount == 1 && ruledOut > 0)
            {
                return left;
            }
        }

        return found;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ts::ObjectLiteralExpression objectLiteral, const GenContext &genContext)
    {
        // `const other: typeof cfg = { rate: 0.5 }` of a `const cfg = { rate: 1 }` (checkStoredInWholeNumber)
        if (genContext.receiverType && !typeQueriedPlaces.empty() && wholeNumberPlaces && !wholeNumberPlacesAreFinal)
        {
            if (auto places = typeQueriedPlaces.lookup(mth.stripOptionalType(genContext.receiverType)); !places.empty())
            {
                std::set<std::string> paths;
                numberPaths(objectLiteral, genContext, paths, 0);
                for (auto &place : places)
                {
                    if (paths.count(place.place) && !place.key.empty())
                    {
                        wholeNumberPlaces->insert({place.key, place.placeOfKey});
                    }
                }
            }
        }

        objectLiteral = withTestedLiterals(objectLiteral, genContext);
        llvm::SaveAndRestore<bool> literalElements(castsLiteralElements, true);
        auto location = loc(objectLiteral);

        // -mm=own: `{ ...{ s: "q" + i }, k: i }` is `{ s: "q" + i, k: i }`. The literal spread was a value of its own, read
        // field by field into this one, and a new string in it was never given back (4M rounds 129 MB against 33). Only
        // a literal of plain fields, none of whose names is another property's here
        if (compileOptions.memoryModel == MemoryModelOwn)
        {
            auto names = [](ObjectLiteralExpression literal, llvm::StringMap<int> &counts) {
                for (auto property : literal->properties)
                {
                    if (property == SyntaxKind::PropertyAssignment || property == SyntaxKind::ShorthandPropertyAssignment)
                    {
                        counts[MLIRHelper::getName(property.as<PropertyAssignment>()->name)]++;
                    }
                }
            };

            auto plainLiteral = [](Node node) -> ObjectLiteralExpression {
                if (node != SyntaxKind::ObjectLiteralExpression)
                {
                    return ObjectLiteralExpression();
                }

                auto literal = node.as<ObjectLiteralExpression>();
                for (auto property : literal->properties)
                {
                    if ((property != SyntaxKind::PropertyAssignment && property != SyntaxKind::ShorthandPropertyAssignment)
                        || property.as<PropertyAssignment>()->name != SyntaxKind::Identifier)
                    {
                        return ObjectLiteralExpression();
                    }
                }

                return literal;
            };

            auto flattened = false;
            llvm::StringMap<int> counts;
            names(objectLiteral, counts);
            for (auto property : objectLiteral->properties)
            {
                if (property == SyntaxKind::SpreadAssignment)
                {
                    if (auto inner = plainLiteral(stripParentheses(property.as<SpreadAssignment>()->expression)))
                    {
                        names(inner, counts);
                        flattened = true;
                    }
                }
            }

            if (flattened && llvm::all_of(counts, [](auto &entry) { return entry.getValue() == 1; }))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<ObjectLiteralElementLike> properties;
                for (auto property : objectLiteral->properties)
                {
                    auto inner = property == SyntaxKind::SpreadAssignment
                                     ? plainLiteral(stripParentheses(property.as<SpreadAssignment>()->expression))
                                     : ObjectLiteralExpression();
                    if (!inner)
                    {
                        properties.push_back(property);
                        continue;
                    }

                    for (auto innerProperty : inner->properties)
                    {
                        properties.push_back(innerProperty);
                    }
                }

                auto literal = nf.createObjectLiteralExpression(properties, false);
                literal->pos = objectLiteral->pos;
                literal->_end = objectLiteral->_end;
                literal->parent = objectLiteral->parent;
                return mlirGen(literal, genContext);
            }
        }

        // Given to an interface (`const c: Config = { name: "" }` of a Config with `retries?: number`): a place, holding
        // undefined, for each optional field of the interface the literal does not write, as JavaScript's object takes
        // any field later - `c.retries ??= 3` threw, the object had no place for it (#1799). Only a literal of
        // named fields: a spread may bring the field.
        if (auto interfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(
                genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type()))
        {
            auto interfaceInfo = getInterfaceInfoByFullName(interfaceType.getName().getValue());
            llvm::StringSet<> written;
            auto plain = !!interfaceInfo && !interfaceInfo->isValue;
            for (auto property : objectLiteral->properties)
            {
                Node name = property == SyntaxKind::PropertyAssignment ? property.as<PropertyAssignment>()->name.as<Node>()
                            : property == SyntaxKind::ShorthandPropertyAssignment ? property.as<ShorthandPropertyAssignment>()->name.as<Node>()
                            : property == SyntaxKind::MethodDeclaration ? property.as<MethodDeclaration>()->name.as<Node>()
                            : property == SyntaxKind::GetAccessor ? property.as<GetAccessorDeclaration>()->name.as<Node>()
                            : property == SyntaxKind::SetAccessor ? property.as<SetAccessorDeclaration>()->name.as<Node>()
                                                                   : Node();
                if (!name || (name != SyntaxKind::Identifier && name != SyntaxKind::StringLiteral))
                {
                    plain = false;
                    break;
                }

                written.insert(name == SyntaxKind::Identifier ? MLIRHelper::getName(name.as<Identifier>())
                                                              : convertWideToUTF8(name.as<ts::StringLiteral>()->text));
            }

            SmallVector<std::pair<std::string, mlir::Type>> missing;
            // (an optional function has a place too where the program writes one through an interface, and one the literal
            // gives an arrow is stored as such, #2954)
            auto placesForFunctions = interfaceFunctionFieldsWritten && compileOptions.memoryModel != MemoryModelOwn;
            llvm::StringMap<mlir::Type> optionalFunctions;
            std::function<void(InterfaceInfo::TypePtr)> collect = [&](InterfaceInfo::TypePtr info) {
                for (auto &field : info->fields)
                {
                    auto id = dyn_cast_or_null<mlir::StringAttr>(field.id);
                    auto fieldType = field.type;
                    if (auto funcType = dyn_cast_or_null<mlir_ts::FunctionType>(fieldType);
                        funcType && placesForFunctions && field.isConditional && id)
                    {
                        fieldType = mth.getInterfaceFieldFunctionAsHybrid(funcType);
                        optionalFunctions.try_emplace(id.getValue(), mlir_ts::OptionalType::get(fieldType));
                    }

                    if (!field.isConditional || !id || written.contains(id.getValue()) || !fieldType
                        || isa<mlir_ts::FunctionType, mlir_ts::BoundFunctionType>(fieldType)
                        || (isa<mlir_ts::HybridFunctionType>(fieldType) && !placesForFunctions))
                    {
                        continue;
                    }

                    written.insert(id.getValue());
                    missing.push_back({id.getValue().str(), fieldType});
                }

                for (auto &extent : info->extends)
                {
                    collect(std::get<1>(extent));
                }
            };

            if (plain)
            {
                collect(interfaceInfo);
            }

            // (not one that says `this`, the literal's: a method)
            auto givesFunction = [&](ObjectLiteralElementLike property) {
                return property == SyntaxKind::ShorthandPropertyAssignment
                    ? optionalFunctions.contains(MLIRHelper::getName(property.as<ShorthandPropertyAssignment>()->name.as<Identifier>()))
                    : property == SyntaxKind::PropertyAssignment
                          && stripParentheses(property.as<PropertyAssignment>()->initializer) != SyntaxKind::FunctionExpression
                          && !isPlaceOfOptionalField(property.as<PropertyAssignment>()->initializer)
                          && property.as<PropertyAssignment>()->name == SyntaxKind::Identifier
                          && optionalFunctions.contains(MLIRHelper::getName(property.as<PropertyAssignment>()->name.as<Identifier>()));
            };
            if (!missing.empty() || llvm::any_of(objectLiteral->properties, givesFunction))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                GenContext placesGenContext(genContext);
                NodeArray<ObjectLiteralElementLike> properties;
                auto index = 0;
                for (auto property : objectLiteral->properties)
                {
                    if (givesFunction(property))
                    {
                        auto shorthand = property == SyntaxKind::ShorthandPropertyAssignment;
                        auto name = shorthand ? property.as<ShorthandPropertyAssignment>()->name.as<Identifier>()
                                              : property.as<PropertyAssignment>()->name.as<Identifier>();
                        auto given = shorthand ? name.as<Expression>() : property.as<PropertyAssignment>()->initializer;
                        auto alias = ".OPTIONAL_FIELD_" + std::to_string(index++);
                        placesGenContext.typeAliasMap.insert_or_assign(alias, optionalFunctions.lookup(MLIRHelper::getName(name)));
                        auto value = nf.createAsExpression(given, nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
                        value->pos = given->pos;
                        value->_end = given->_end;
                        auto assignment = nf.createPropertyAssignment(name, value);
                        assignment->pos = property->pos;
                        assignment->_end = property->_end;
                        property = assignment;
                    }

                    properties.push_back(property);
                }

                for (auto &[name, type] : missing)
                {
                    auto alias = ".OPTIONAL_FIELD_" + std::to_string(index++);
                    auto fieldType = isa<mlir_ts::OptionalType>(type) ? type : mlir::Type(mlir_ts::OptionalType::get(type));
                    placesGenContext.typeAliasMap.insert_or_assign(alias, fieldType);
                    auto typeNode = nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>());
                    auto value = nf.createAsExpression(nf.createIdentifier(S("undefined")), typeNode);
                    value->pos = objectLiteral->pos;
                    value->_end = objectLiteral->_end;
                    auto assignment = nf.createPropertyAssignment(nf.createIdentifier(stows(name)), value);
                    assignment->pos = objectLiteral->pos;
                    assignment->_end = objectLiteral->_end;
                    properties.push_back(assignment);
                }

                auto literal = nf.createObjectLiteralExpression(properties, false);
                literal->pos = objectLiteral->pos;
                literal->_end = objectLiteral->_end;
                literal->parent = objectLiteral->parent;
                return mlirGen(literal, placesGenContext);
            }
        }

        // A literal of a @value type is built as its storage tuple - its fields reordered to the
        // declaration's, as for a type literal - and that tuple is the value. It is never boxed.
        // Received as one that may be missing (`T | null`), the literal is the T: so is each branch of
        // `c ? { d: 1 } : null`, which then makes the missing type of T and null.
        if (genContext.receiverType)
        {
            auto valueType = dyn_cast<mlir_ts::ValueType>(mth.stripOptionalType(genContext.receiverType));
            if (!valueType)
            {
                valueType = MLIRTypeHelper::getMissingValueElement(genContext.receiverType);
            }

            if (valueType)
            {
                GenContext storageGenContext(genContext);
                storageGenContext.receiverType = valueType.getStorageType();
                auto result = mlirGen(objectLiteral, storageGenContext);
                EXIT_IF_FAILED_OR_NO_VALUE(result)
                return cast(location, valueType, V(result), genContext);
            }
        }

        // `{ [m]: i }` with a key known only at run time: a dictionary
        if (auto dictionary = mlirGenObjectLiteralAsDictionary(location, objectLiteral, genContext))
        {
            return *dictionary;
        }

        ObjectLiteralInfo oli{};
        oli.objectLiteral = objectLiteral;
        // (methods: their `this` is the literal's layout - ObjectLiteralInfo::widenIntegers)
        for (auto property : objectLiteral->properties)
        {
            if (property == SyntaxKind::MethodDeclaration || property == SyntaxKind::GetAccessor
                || property == SyntaxKind::SetAccessor
                || (property == SyntaxKind::PropertyAssignment
                    && property.as<PropertyAssignment>()->initializer == SyntaxKind::FunctionExpression))
            {
                oli.widenIntegers = true;
                break;
            }
        }

        // (of the function values named for the methods that call them, functionValuesAsMethods)
        SymbolTableScopeT functionValuesScope(symbolTable);

        // (-mm=own too: there the variable is that object as well, so a holder that keeps it moves it, as a class object -
        // `k.keep(u); u.name` is a use after a move, where the copy it was before let own accept it)
        if (!oli.widenIntegers && !genContext.receiverType)
        {
            collectFieldsNumberAtUse(objectLiteral, oli.widenFields, genContext, nullptr, &oli.emptyFields);
        }

        // (one put in an `any` too: `(xs[0] as { d: number }).d = 8` of an `any[]`)
        if (!oli.widenIntegers && (!genContext.receiverType || isa<mlir_ts::AnyType, mlir_ts::UnknownType>(genContext.receiverType)))
        {
            fieldsAssertedNumbers(objectLiteral, oli.widenFields);
        }

        // an object type (object-literal references) types the literal as its fields' tuple: the literal is built as
        // that tuple, and given to the object type it is cast to it (a union of them: tupleMemberFitting)
        auto writtenProperties = objectLiteral->properties;
        NodeArray<ObjectLiteralElementLike> givenProperties;
        auto restoreProperties = llvm::make_scope_exit([&]() {
            putBackWritten(objectLiteral->properties, writtenProperties, givenProperties); });
        oli.receiverType = objectTypesAsTuples(genContext.receiverType);
        if (!oli.receiverType && genContext.receiverFuncType && !mth.isAnyFunctionType(genContext.receiverFuncType))
        {
            oli.memberReceiverType = objectTypesAsTuples(mth.stripOptionalType(genContext.receiverFuncType));
        }

        // (once with the type, the literal may be made again with none)
        auto valuesNamed = false;
        SmallVector<std::pair<mlir::Attribute, mlir::Value>> mayBeEmpty;
        auto nameFunctionValues = [&]() {
            valuesNamed = true;
            return functionValuesAsMethods(objectLiteral, oli.receiverType, mayBeEmpty, genContext);
        };

        if (oli.receiverType)
        {
            oli.receiverType = mth.stripOptionalType(oli.receiverType);

            // a union of shapes told apart by a literal field (`{ kind: "a"; method(x: string): number } | { kind: "b"; ... }`):
            // the literal is typed by the member its own literal fields name (`{ kind: "a", method(a) {...} }`), as
            // TypeScript's discriminated contextual type is - its method's parameter had no type (Opaque)
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(oli.receiverType))
            {
                if (auto memberType = unionMemberNamedByLiteral(unionType, objectLiteral, genContext))
                {
                    oli.receiverType = memberType;
                }
                // ...and a shape that may be missing (`T | null`, `T | undefined`): typed by the shape, as TypeScript's
                // contextual type is (it was built untyped and then copied into the shape's layout: under -mm=own a
                // nested literal's copy took a second reference). So is one beside types no object literal is (`number | P`,
                // P an interface too): its nested literals were typed by what is written in them (#1662)
                else
                {
                    mlir::Type only;
                    auto count = 0;
                    for (auto member : unionType.getTypes())
                    {
                        if (!isa<mlir_ts::NullType, mlir_ts::UndefinedType, mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType,
                                 mlir_ts::LiteralType, mlir_ts::BigIntType, mlir_ts::CharType, mlir_ts::ArrayType, mlir::IntegerType,
                                 mlir::FloatType, mlir::IndexType>(member)
                            // (nor a function, `Observer | ((v: T) => void)`: its methods' parameters had no types, #2332)
                            && !mth.isAnyFunctionType(member))
                        {
                            only = member;
                            count++;
                        }
                    }

                    if (count == 1 && isa<mlir_ts::TupleType, mlir_ts::InterfaceType>(only))
                    {
                        oli.receiverType = only;
                    }
                }
            }

            LLVM_DEBUG(llvm::dbgs() << "\n!! Receiver type: " << oli.receiverType << "\n";);

            // (`{ l: t }` of a tuple t and a field `l: readonly T[]`: `{ l: [...t] }`, while this literal is made)
            SmallVector<mlir_ts::FieldInfo> wantedFields;
            if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::InterfaceType>(oli.receiverType)
                && llvm::any_of(writtenProperties, [&](auto property) {
                       return (property == SyntaxKind::PropertyAssignment || property == SyntaxKind::ShorthandPropertyAssignment)
                           && isReadonlyArrayMember(MLIRHelper::getName(property.template as<NamedDeclaration>()->name)); })
                && mlir::succeeded(mth.getFields(oli.receiverType, wantedFields, true)))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                NodeArray<ObjectLiteralElementLike> properties;
                for (auto property : writtenProperties)
                {
                    auto isShorthand = property == SyntaxKind::ShorthandPropertyAssignment;
                    auto name = isShorthand || property == SyntaxKind::PropertyAssignment ? property.as<NamedDeclaration>()->name : undefined;
                    auto id = name && isReadonlyArrayMember(MLIRHelper::getName(name)) ? TupleFieldName(name, genContext) : mlir::Attribute();
                    auto isArray = id && llvm::any_of(wantedFields, [&](auto &field) {
                        return field.id == id && isa<mlir_ts::ArrayType>(mth.stripOptionalType(field.type)); });
                    auto value = isShorthand ? name.template as<Expression>()
                        : property == SyntaxKind::PropertyAssignment ? property.as<PropertyAssignment>()->initializer : Expression();
                    auto given = isArray ? tupleAsReadonlyArray(value, genContext) : value;
                    if (given.operator->() != value.operator->())
                    {
                        auto assignment = nf.createPropertyAssignment(name.template as<PropertyName>(), given);
                        assignment->pos = property->pos;
                        assignment->_end = property->_end;
                        assignment->parent = objectLiteral;
                        property = assignment;
                    }

                    properties.push_back(property);
                }

                properties.pos = writtenProperties.pos;
                properties._end = writtenProperties._end;
                givenProperties = properties;
                objectLiteral->properties = properties;
            }


            EXIT_IF_FAILED(nameFunctionValues())

            if ((isa<mlir_ts::TupleType>(oli.receiverType) || isa<mlir_ts::ConstTupleType>(oli.receiverType) || isa<mlir_ts::InterfaceType>(oli.receiverType))
                 && objectLiteral->properties.size() == 0)
            {
                // return undef tuple
                llvm::SmallVector<mlir_ts::FieldInfo> destTupleFields;
                if (mlir::succeeded(mth.getFields(oli.receiverType, destTupleFields)))
                {
                    // `{}` does not have an optional member: an interface's `?` member is left out (an absent
                    // member reads as undefined), and a tuple with a field that admits undefined is built by the
                    // cast of the empty literal below, which gives such a field undefined rather than undef
                    auto isInterface = isa<mlir_ts::InterfaceType>(oli.receiverType);
                    if (isInterface)
                    {
                        llvm::erase_if(destTupleFields, [](const mlir_ts::FieldInfo &fieldInfo) { return fieldInfo.isConditional; });
                    }

                    auto hasAbsentableField = !isInterface && llvm::any_of(destTupleFields, [](const mlir_ts::FieldInfo &fieldInfo) {
                        return isa<mlir_ts::OptionalType>(fieldInfo.type) || isa<mlir_ts::AnyType>(fieldInfo.type);
                    });

                    // `{} as { x?: number; d: number }`: TypeScript takes it (not `const o: { ... } = {}`). x is undefined, and
                    // d has no value: empty, as every field is where none may be absent (#1581)
                    auto hasNever = llvm::any_of(destTupleFields, [](const mlir_ts::FieldInfo &field) { return isa<mlir_ts::NeverType>(field.type); });
                    if (literalIsAsserted && (hasAbsentableField || !isInterface) && !hasNever)
                    {
                        SmallVector<mlir::Value> values;
                        for (auto &field : destTupleFields)
                        {
                            values.push_back(emptyFieldValue(location, field.type, genContext));
                        }

                        return V(builder.create<mlir_ts::CreateTupleOp>(location, getTupleType(destTupleFields), values));
                    }

                    if (!hasAbsentableField)
                    {
                        auto tupleType = getTupleType(destTupleFields);
                        return V(builder.create<mlir_ts::UndefOp>(location, tupleType));
                    }
                }
            }
        }

        if (!valuesNamed)
        {
            EXIT_IF_FAILED(nameFunctionValues())
        }

        // an arrow given to a method's field (`{ describe: () => c.describe() }` for `{ describe(): string }`, #1962): a
        // method, as it is called with the object first, where an arrow's closure has its captures (it read garbage
        // or crashed). Only one that reads no `this`, `arguments` or `super`, for which the two are the same
        if (auto receiverTuple = dyn_cast_or_null<mlir_ts::TupleType>(oli.receiverType))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            for (auto &property : objectLiteral->properties)
            {
                if (property != SyntaxKind::PropertyAssignment || property.as<PropertyAssignment>()->initializer != SyntaxKind::ArrowFunction
                    || property.as<PropertyAssignment>()->name != SyntaxKind::Identifier)
                {
                    continue;
                }

                auto assignment = property.as<PropertyAssignment>();
                auto fieldIndex = receiverTuple.getIndex(TupleFieldName(assignment->name, genContext));
                if (fieldIndex < 0)
                {
                    continue;
                }

                auto fieldFuncType = dyn_cast<mlir_ts::FunctionType>(receiverTuple.getFieldInfo(fieldIndex).type);
                if (!fieldFuncType || fieldFuncType.getNumInputs() == 0 || !isa<mlir_ts::OpaqueType>(fieldFuncType.getInput(0)))
                {
                    continue;
                }

                auto arrow = assignment->initializer.as<ArrowFunction>();
                auto lexical = false;
                FilterVisitorSkipFuncsAST<Node> thisReads(SyntaxKind::ThisKeyword, [&](auto) { lexical = true; });
                thisReads.visit(arrow->body);
                FilterVisitorSkipFuncsAST<Node> superReads(SyntaxKind::SuperKeyword, [&](auto) { lexical = true; });
                superReads.visit(arrow->body);
                FilterVisitorSkipFuncsAST<Identifier> argumentsReads(SyntaxKind::Identifier, [&](auto identifier) {
                    lexical |= MLIRHelper::getName(identifier) == "arguments";
                });
                argumentsReads.visit(arrow->body);
                if (lexical || arrow->modifiers.size() > 0 || arrow->asteriskToken)
                {
                    continue;
                }

                ts::Block body;
                if (arrow->body == SyntaxKind::Block)
                {
                    body = arrow->body.as<ts::Block>();
                }
                else
                {
                    NodeArray<Statement> statements;
                    // (`next: v => v + k` for a `next(v: number): void`: its value is dropped)
                    auto slotResults = fieldFuncType.getResults();
                    if (slotResults.empty() || isa<mlir_ts::VoidType>(slotResults.front()))
                    {
                        auto dropped = nf.createExpressionStatement(arrow->body.as<Expression>());
                        dropped->pos = arrow->body->pos;
                        dropped->_end = arrow->body->_end;
                        statements.push_back(dropped);
                    }
                    else
                    {
                        statements.push_back(nf.createReturnStatement(arrow->body.as<Expression>()));
                    }

                    body = nf.createBlock(statements, false);
                    body->pos = arrow->body->pos;
                    body->_end = arrow->body->_end;
                }

                auto method = nf.createMethodDeclaration(undefined, undefined, assignment->name, undefined, undefined,
                                                         arrow->parameters, arrow->type, body);
                method->pos = assignment->pos;
                method->_end = assignment->_end;
                method->parent = objectLiteral;
                property = method;
            }
        }

        // Object This Type
        auto name = MLIRHelper::getAnonymousName(loc_check(objectLiteral), ".obj", getFullNamespaceName());
        auto objectNameSymbol = mlir::FlatSymbolRefAttr::get(builder.getContext(), name);
        auto objectStorageType = getObjectStorageType(objectNameSymbol);
        oli.objThis = getObjectType(objectStorageType);
        markClosureMembers(oli, genContext);
        // (an arrow that is a method reads what it captured through its `this`: laid out as the literal is, too)
        for (auto [index, property] : llvm::enumerate(objectLiteral->properties))
        {
            if (property != SyntaxKind::PropertyAssignment || isClosureMember(oli, index)
                || property.as<PropertyAssignment>()->initializer != SyntaxKind::ArrowFunction)
            {
                continue;
            }

            FilterVisitorAST<Node> localVisitor(SyntaxKind::Identifier, [&](auto identifier) {
                oli.widenIntegers |= symbolTable.count(MLIRHelper::getName(identifier.template as<Identifier>())) > 0;
            });
            localVisitor.visit(property.as<PropertyAssignment>()->initializer);
        }


        // add all fields
        if (auto earlyResult = mlirGenObjectLiteralFields(location, oli, genContext))
        {
            return *earlyResult;
        }

        // A tuple receiver's optional fields the literal leaves out (`const o: { disc?: false; cb: Cb } = { cb }`) are
        // its own, undefined, when it has every other one: it is then laid out as the receiver below and is the value.
        // Built without them, it was converted by reading its fields out of its slot into a new tuple - under -mm=own
        // a borrow of the slot, which can't be stored ("a value that borrows a field cannot be stored").
        // (its methods are its own too, though they are added below: taken for missing, `{ run() { } }` for `{ run?: () =>
        // void }` had an undefined `run` in front of its own, and the call found no function, #1585)
        auto methodIds = objectLiteralMethodIds(oli, genContext);
        auto hasField = [&](mlir::Attribute id) {
            return llvm::is_contained(methodIds, id)
                   || llvm::any_of(oli.fieldInfos, [&](const mlir_ts::FieldInfo &fieldInfo) { return fieldInfo.id == id; });
        };

        // `{ x: 1 } as { x: number; y: number }`, `{ x: 1 } as I`: TypeScript takes a literal that lacks members when the type
        // is asserted. They have no value: empty, as those of `{} as T` (#1588)
        // (not a method of an interface: no value stands for it)
        if (literalIsAsserted && isa_and_nonnull<mlir_ts::TupleType, mlir_ts::InterfaceType>(oli.receiverType))
        {
            SmallVector<mlir_ts::FieldInfo> wantedFields;
            if (mlir::succeeded(mth.getFields(oli.receiverType, wantedFields, true)))
            {
                auto isMethod = [](mlir::Type type) { return isa<mlir_ts::FunctionType>(type); };
                for (auto &field : wantedFields)
                {
                    if (!field.id || hasField(field.id) || field.isConditional || isMethod(field.type)
                        || isa<mlir_ts::OptionalType, mlir_ts::NeverType>(field.type))
                    {
                        continue;
                    }

                    auto emptyValue = emptyFieldValue(location, field.type, genContext);
                    if (mlir::failed(addObjectFieldInfo(location, oli, field.id, emptyValue, field.type, genContext)))
                    {
                        return mlir::failure();
                    }
                }
            }
        }

        if (auto receiverTuple = dyn_cast_or_null<mlir_ts::TupleType>(oli.receiverType))
        {

            auto missingOnlyOptional = llvm::all_of(receiverTuple.getFields(), [&](const mlir_ts::FieldInfo &field) {
                return hasField(field.id) || isa<mlir_ts::OptionalType>(field.type);
            });
            auto anyMissing = llvm::any_of(receiverTuple.getFields(), [&](const mlir_ts::FieldInfo &field) { return !hasField(field.id); });
            if (missingOnlyOptional && anyMissing)
            {
                for (auto &field : receiverTuple.getFields())
                {
                    if (!hasField(field.id))
                    {
                        auto undefinedValue = builder.create<mlir_ts::OptionalUndefOp>(location, field.type);
                        if (mlir::failed(addObjectFieldInfo(location, oli, field.id, undefinedValue, field.type, genContext)))
                        {
                            return mlir::failure();
                        }
                    }
                }
            }
        }

        // update after processing all fields
        objectStorageType.setFields(oli.fieldInfos);

        {
            // (its methods are added one by one: `this` given as an interface in one of them has not the others yet, #2312)
            literalsBeingMade.push_back(oli.objThis);
            auto made = llvm::make_scope_exit([&]() { literalsBeingMade.pop_back(); });
            if (mlir::failed(mlirGenObjectLiteralMethodPrototypes(oli, genContext)))
            {
                return mlir::failure();
            }

            if (mlir::failed(mlirGenObjectLiteralCaptures(location, oli, genContext)))
            {
                return mlir::failure();
            }
        }

        // If the destination has a known field order (e.g. a type-literal
        // annotation on the receiving var/let), re-lay-out this literal's own
        // storage to match it BEFORE method bodies are generated. Without
        // this, the literal's storage stays in "all fields, then all
        // methods" order (mlirGenObjectLiteralFields/-MethodPrototypes run as
        // two separate passes over the properties, by design - methods may
        // need every field already registered), which only coincidentally
        // matches a declared type whose members interleave fields and
        // methods in a different order. Method bodies compiled against the
        // MISMATCHED order silently read/write the wrong byte offset when
        // later invoked against the (differently laid out) destination
        // memory - no crash, no error, just corrupted data: a `this.field`
        // write can land on a neighboring method's function-pointer slot.
        // Field position resolution inside method bodies is by NAME against
        // objectStorageType's CURRENT field list (TupleFieldType/getIndex,
        // MLIRCodeLogic.h), so reordering here - before
        // mlirGenObjectLiteralMethodBodies runs - is sufficient; no
        // per-method index patching needed. Must run after
        // mlirGenObjectLiteralCaptures (methodInfosWithCaptures already holds
        // pre-reorder indices consumed there) and before the final
        // setFields/method-bodies pass below.
        llvm::SmallVector<mlir_ts::FieldInfo> receiverFields;
        auto laidOutAsReceiver = false;
        // (the variables around it its methods use are a field of its own, after the type's: not laid out as the type for it,
        // the literal was copied, and the copy's methods had lost them)
        auto ofCompiler = [&](const mlir_ts::FieldInfo &fieldInfo) {
            auto name = dyn_cast_or_null<mlir::StringAttr>(fieldInfo.id);
            return name && name.getValue() == CAPTURED_NAME;
        };
        if (oli.receiverType && mlir::succeeded(mth.getFields(oli.receiverType, receiverFields, true)) &&
            receiverFields.size() + llvm::count_if(oli.fieldInfos, ofCompiler) == oli.fieldInfos.size())
        {
            llvm::SmallVector<mlir::Attribute> reorderedValues;
            llvm::SmallVector<mlir_ts::FieldInfo> reorderedFieldInfos;
            reorderedValues.reserve(oli.fieldInfos.size());
            reorderedFieldInfos.reserve(oli.fieldInfos.size());

            auto allMatched = true;
            for (auto &receiverField : receiverFields)
            {
                auto foundIt = llvm::find_if(oli.fieldInfos,
                    [&](const mlir_ts::FieldInfo &fieldInfo) { return fieldInfo.id == receiverField.id; });
                if (foundIt == oli.fieldInfos.end())
                {
                    allMatched = false;
                    break;
                }

                auto index = std::distance(oli.fieldInfos.begin(), foundIt);
                reorderedFieldInfos.push_back(*foundIt);
                reorderedValues.push_back(oli.values[index]);
            }

            for (auto [fieldInfo, value] : llvm::zip(oli.fieldInfos, oli.values))
            {
                if (ofCompiler(fieldInfo))
                {
                    reorderedFieldInfos.push_back(fieldInfo);
                    reorderedValues.push_back(value);
                }
            }

            if (allMatched)
            {
                holdMethodsAsValues(oli, receiverFields, reorderedFieldInfos, reorderedValues);
                oli.fieldInfos = std::move(reorderedFieldInfos);
                oli.values = std::move(reorderedValues);
                laidOutAsReceiver = true;
            }
        }

        // ...and one no type lays out: its members in the order they are written, an accessor or a method among the fields
        // (`{ get size() {...}, k: 1 }`): its keys - JSON.stringify, for...in, Object.keys - are in that order, as in
        // JavaScript; they were the fields', then the methods' and accessors' (#2035). Not one with a spread or a computed
        // name, whose members are not each one written; a member the list does not name (a capture) keeps its place after
        if (!laidOutAsReceiver)
        {
            // (named as mlirGenObjectLiteralFields and -MethodPrototypes name them; a plain-data literal is in order already)
            SmallVector<mlir::Attribute> writtenIds;
            auto known = true;
            auto hasMember = false;
            for (auto &item : oli.objectLiteral->properties)
            {
                mlir::Attribute id;
                if (item == SyntaxKind::PropertyAssignment)
                {
                    id = TupleFieldName(item.as<PropertyAssignment>()->name, genContext);
                }
                else if (item == SyntaxKind::ShorthandPropertyAssignment)
                {
                    id = TupleFieldName(item.as<ShorthandPropertyAssignment>()->name, genContext);
                }
                else if (item == SyntaxKind::MethodDeclaration || item == SyntaxKind::GetAccessor || item == SyntaxKind::SetAccessor)
                {
                    hasMember = true;
                    id = TupleFieldName(item.as<FunctionLikeDeclarationBase>()->name, genContext);
                    if (id && item != SyntaxKind::MethodDeclaration)
                    {
                        auto stringAttr = dyn_cast<mlir::StringAttr>(id);
                        id = stringAttr ? mlir::StringAttr::get(builder.getContext(),
                                                                (llvm::Twine(item == SyntaxKind::GetAccessor ? "get_" : "set_")
                                                                 + stringAttr.getValue()).str())
                                        : mlir::Attribute();
                    }
                }

                // (a spread, a computed name: not each member written; a name the layout does not have)
                if (!id || !llvm::any_of(oli.fieldInfos, [&](const mlir_ts::FieldInfo &fieldInfo) { return fieldInfo.id == id; }))
                {
                    known = false;
                    break;
                }

                writtenIds.push_back(id);
            }

            if (known && hasMember)
            {
                llvm::SmallVector<mlir::Attribute> orderedValues;
                llvm::SmallVector<mlir_ts::FieldInfo> orderedFieldInfos;
                llvm::SmallVector<bool> taken(oli.fieldInfos.size(), false);
                for (auto id : writtenIds)
                {
                    for (auto [index, fieldInfo] : llvm::enumerate(oli.fieldInfos))
                    {
                        if (!taken[index] && fieldInfo.id == id)
                        {
                            taken[index] = true;
                            orderedFieldInfos.push_back(fieldInfo);
                            orderedValues.push_back(oli.values[index]);
                            break;
                        }
                    }
                }

                for (auto [index, fieldInfo] : llvm::enumerate(oli.fieldInfos))
                {
                    if (!taken[index])
                    {
                        orderedFieldInfos.push_back(fieldInfo);
                        orderedValues.push_back(oli.values[index]);
                    }
                }

                oli.fieldInfos = std::move(orderedFieldInfos);
                oli.values = std::move(orderedValues);
            }
        }

        // final type, update
        objectStorageType.setFields(oli.fieldInfos);
        recordObjectLiteralThisFields(oli, getTupleType(oli.fieldInfos));

        if (mlir::failed(mlirGenObjectLiteralMethodBodies(oli, genContext)))
        {
            return mlir::failure();
        }

        // box any literal with a method/accessor as a reference-typed ObjectType, not just
        // synthetic wrappers carrying the explicit flag (see docs/object-literal-boxing-design.md
        // §3 gap 4): a method can only mutate its object through `this`, and predicting which
        // methods actually do so is interprocedural/undecidable, so the sound structural
        // approximation -- "has any bound-method field" -- is used instead. Keep the flag check
        // too: it still documents intent for synthetic wrappers (e.g. the generator wrapper) and
        // is redundant-but-harmless once such wrappers also have methods.
        auto boxAsObject =
            (objectLiteral->internalFlags & InternalFlags::BoxAsObject) == InternalFlags::BoxAsObject ||
            !oli.methodInfos.empty() || !oli.methodInfosWithCaptures.empty();

        // A literal made into a class instance (`const p: P = { x: i, items: [i] }`) is the instance:
        // each field's value is stored into a new P as it is, where it was stored into a slot the
        // cast to P then read again - a read -mm=own takes for a borrow of the slot, which cannot
        // be stored (#492). Only a literal whose fields are exactly the class's, and whose constant
        // fields are plain values; any other goes through the slot and the cast (castTupleToClass).
        if (!boxAsObject)
        {
            if (auto classInstance = mlirGenObjectLiteralAsClassInstance(location, oli, genContext))
            {
                return *classInstance;
            }
        }

        // Object-literal references, stage 3 (#1205): every literal is an object, as in JavaScript - `o === o`, a Map
        // or Set key, an alias that writes - unless what takes it holds a value: a tuple, a class, an interface (its
        // own casts), the iterator result `{ value, done }` (USER RULING: a tuple, for speed), and -mm=own, whose
        // object types stay values until its inference does them (stage 4)
        if (!boxAsObject && objectTypesAreReferences && !isIteratorResultShape(oli.fieldInfos))
        {
            auto receiver = genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type();
            // (and, under -mm=own, one given for `any`: its nested literals are objects, which a tuple cannot own there - not in a
            // global's initializer, whose `any` keeps the literal's tuple: `let o: any = { x: 1 }`)
            // (given for an `any`, too: `const o: any = { d: 1 }; o.d = 2` and a write through `(o as { d: number }).d` changed a
            // copy, the box's, or were refused, #2330)
            if (!receiver || isa<mlir_ts::ObjectType>(receiver)
                || (compileOptions.memoryModel != MemoryModelOwn && isa<mlir_ts::AnyType>(receiver))
                || (compileOptions.memoryModel == MemoryModelOwn && isa<mlir_ts::AnyType>(receiver) && !ownGlobalBoxTakesFields()
                    // (one of plain data stays a tuple in its box, which own copies as a value: `[{ a: 1 }]` as `any[]`)
                    && mth.ownsHeapMemory(location, getTupleType(oli.fieldInfos))))
            {
                boxAsObject = true;
            }
        }

        // A literal built in a slot (a field known only at run time, or boxed) starts from the
        // constant below, and an array kept in it would be a static header over constant data,
        // which `push`, `pop` and element writes change (#479): such a field is set in the slot as a
        // heap copy instead. A literal that stays a constant is copied where it is widened to a
        // tuple (copyArraysOfConstTuple).
        if (!oli.fieldsToSet.empty() || boxAsObject)
        {
            for (auto [index, fieldInfo] : enumerate(oli.fieldInfos))
            {
                auto fieldAttr = dyn_cast<mlir::ArrayAttr>(oli.values[index]);
                if (!fieldAttr)
                {
                    continue;
                }

                mlir::Value literal;
                if (auto arrayType = dyn_cast<mlir_ts::ArrayType>(fieldInfo.type))
                {
                    literal = builder.create<mlir_ts::ConstantOp>(
                        location, getConstArrayType(arrayType.getElementType(), fieldAttr.size()), fieldAttr);
                }
                else if (MLIRTypeHelper::constTupleHoldsArray(fieldInfo.type))
                {
                    literal = builder.create<mlir_ts::ConstantOp>(
                        location, mth.convertTupleTypeToConstTupleType(fieldInfo.type), fieldAttr);
                }
                else
                {
                    continue;
                }

                CAST_A(copied, location, fieldInfo.type, literal, genContext);
                oli.fieldsToSet.push_back({fieldInfo.id, copied});
                oli.values[index] = builder.getUnitAttr();
            }
        }

        emptyHeldMethods(location, oli);

        auto constTupleTypeWithReplacedThis = getConstTupleType(oli.fieldInfos);

        auto arrayAttr = mlir::ArrayAttr::get(builder.getContext(), oli.values);
        auto constantVal =
            builder.create<mlir_ts::ConstantOp>(location, constTupleTypeWithReplacedThis, arrayAttr);

        if (oli.fieldsToSet.empty() && !boxAsObject)
        {
            return V(constantVal);
        }

        auto tupleType = mth.convertConstTupleTypeToTupleType(constantVal.getType());

        // this branch is only reached when boxAsObject is true (see the early return above),
        // so route it through mlirGenCreateTuple even with an empty fieldsToSet: it allocates
        // storage and initializes it directly from constantVal, unlike the generic cast()
        // pipeline (CAST_A) which re-reads every field individually -- for a method field that
        // means reading a this-bound BoundFunctionType off the source const-tuple then casting
        // it down to plain FunctionType, losing the binding ("losing this reference" warning)
        // for a value that gets discarded anyway once boxed (the real `this` at call time comes
        // from the boxed ObjectType pointer, not from this seed value).
        mlir::Value tupleValue = mlirGenCreateTuple(location, tupleType, constantVal, oli.fieldsToSet, genContext, mayBeEmpty);
        if (!tupleValue)
        {
            return mlir::failure();
        }

        if (!boxAsObject)
        {
            return V(tupleValue);
        }

        auto object = boxTupleAsObject(location, tupleValue);
        setHeldMethods(location, oli, object);
        return V(object);
    }

    // A tuple value made an object (object-literal references): a block of its own on the heap that every alias shares
    // (the boxing of an object literal, and a tuple given for an object type)
    mlir::Value MLIRGenImpl::boxTupleAsObject(mlir::Location location, mlir::Value tupleValue)
    {
        auto tupleType = mlir::cast<mlir_ts::TupleType>(tupleValue.getType());
        // this literal has mutable identity (e.g. a generator wrapper whose `step`
        // is advanced by next()) -- box it on the GC heap and hand out a
        // reference-typed ObjectType so every alias (const binding, parameter,
        // closure capture) shares the same state; same recipe as castTupleToInterface
        auto objType = mlir_ts::ObjectType::get(tupleType);
        auto valueAddr =
            builder.create<mlir_ts::NewOp>(location, mlir_ts::ValueRefType::get(tupleType), builder.getBoolAttr(false));

        // this block releases what its fields hold when it dies, so it has to take a reference
        // to each of them - the same debt an array literal's data block carries, and for the
        // same reason there is no assignment on this path to carry it (§9.21)
        // (not under -mm=own in a global's initializer: the block takes the fields over, as the global took the tuple's -
        // claimGlobalInitializers gives it what the literal's fields were given)
        if (!ownGlobalBoxTakesFields())
        {
            mlirGenRetainCaptured(location, mlir::ValueRange{tupleValue});
        }

        auto *parentOp = builder.getInsertionBlock()->getParentOp();
        auto inGlobal = isa<mlir_ts::GlobalOp>(parentOp) || parentOp->getParentOfType<mlir_ts::GlobalOp>();

        builder.create<mlir_ts::StoreOp>(location, tupleValue, valueAddr);
        auto objValue = builder.create<mlir_ts::CastOp>(location, objType, valueAddr);

        // the block is fresh and carries its one reference to whoever takes it, as `new C()`'s does
        // (markFreshBlockOwned): a `const` holding it took none, so the block was counted 0 and freed by the
        // first retain and release another holder made (`takeAny(user)`, a box of it; TSLANG 169). (Under own the box
        // is given back by nothing yet: owned here, inference refused the programs that hand it on - a call keeping
        // it, an interface view of it - as a second reference.)
        // (under own as a `new C()` is: marked, no count to take. A literal whose arrows' `.captured` box borrows,
        // spec 67, has that box emptied before its end: OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME)
        // (nor one a global's initializer makes, which the global holds for the program's life)
        if (compileOptions.isRefCounted() || (compileOptions.tracksOwnership() && !inGlobal))
        {
            if (compileOptions.isRefCounted())
            {
                builder.create<mlir_ts::RetainOp>(location, objValue);
            }

            objValue->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        }

        return objValue;
    }

    mlir::LogicalResult MLIRGenImpl::emitReturnedOfOtherType(mlir::Location location)
    {
        emitError(location) << TSLANG_CODE(20707) << "next() of a generator typed Generator<T, TReturn> that returns a value of a TReturn other "
                               "than T: next() gives `{ value: T }`, which has no place for it - return it as a T, or yield it";
        return mlir::failure();
    }

    // `g.next()` of a generator that returns what is not one of its values (#3007)
    mlir::LogicalResult MLIRGenImpl::checkNextCallOfGenerator(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = stripParentheses(callExpression->expression);
        if (callee != SyntaxKind::PropertyAccessExpression || isGeneratingDefaultLib()
            || MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name) != ITERATOR_NEXT)
        {
            return mlir::success();
        }

        // (the call a loop makes is none of the program's)
        Node nextName = callee.as<PropertyAccessExpression>()->name;
        if (nextName->_end <= nextName->pos)
        {
            return mlir::success();
        }

        return checkNextOfGenerator(loc(callExpression), callee.as<PropertyAccessExpression>()->expression, genContext);
    }

    // `generator`, whose next() is called at `location`, or whose returned value is what a `yield*` is
    mlir::LogicalResult MLIRGenImpl::checkNextOfGenerator(mlir::Location location, Expression generator, const GenContext &genContext)
    {
        GenContext objectGenContext(genContext);
        objectGenContext.clearReceiverTypes();
        auto type = evaluate(generator, objectGenContext);
        auto interfaceType = type ? dyn_cast<mlir_ts::InterfaceType>(mth.stripOptionalType(type)) : mlir_ts::InterfaceType();
        auto name = interfaceType ? interfaceType.getName().getValue() : StringRef();
        if (!name.starts_with("Generator<"))
        {
            return mlir::success();
        }

        if (generatorsReturningOther.contains(name))
        {
            return emitReturnedOfOtherType(location);
        }

        // (one made later)
        nextCallsOfGenerators.insert({name, location});
        return mlir::success();
    }

    // `o.map(f)` of an interface whose `map` has type parameters of its own (dispatchGenericMethods): the function that asks
    // what the object is, `Opt__map(o, f)`
    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenCallOfGenericInterfaceMethod(CallExpression callExpression, const GenContext &genContext)
    {
        auto callee = stripParentheses(callExpression->expression);
        if (genericInterfaceMethods.empty() || callee != SyntaxKind::PropertyAccessExpression || callExpression->questionDotToken
            || callee.as<PropertyAccessExpression>()->questionDotToken)
        {
            return std::nullopt;
        }

        auto access = callee.as<PropertyAccessExpression>();
        auto methodName = "." + MLIRHelper::getName(access->name);
        if (llvm::none_of(genericInterfaceMethods, [&](auto &method) { return method.getKey().ends_with(methodName); }))
        {
            return std::nullopt;
        }

        GenContext objectGenContext(genContext);
        objectGenContext.clearReceiverTypes();
        auto objectType = evaluate(access->expression, objectGenContext);
        auto interfaceType = dyn_cast_or_null<mlir_ts::InterfaceType>(objectType);
        auto interfaceInfo = interfaceType ? getInterfaceInfoByFullName(interfaceType.getName().getValue()) : InterfaceInfo::TypePtr();
        auto found = genericInterfaceMethods.end();
        // (an interface it extends may be the one that has the method)
        std::function<InterfaceInfo::TypePtr(InterfaceInfo::TypePtr)> declaring = [&](InterfaceInfo::TypePtr info) -> InterfaceInfo::TypePtr {
            if (!info)
            {
                return info;
            }

            auto name = info->originInterfaceType ? info->originInterfaceType.getName().getValue()
                                                  : info->fullName.take_until([](char c) { return c == '<'; });
            found = genericInterfaceMethods.find((name.substr(name.rfind('.') + 1) + methodName).str());
            if (found != genericInterfaceMethods.end())
            {
                return info;
            }

            for (auto &extended : info->extends)
            {
                if (auto base = declaring(std::get<1>(extended)))
                {
                    return base;
                }
            }

            return InterfaceInfo::TypePtr();
        };
        auto declaringInfo = declaring(interfaceInfo);
        if (!declaringInfo)
        {
            return std::nullopt;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<Expression> arguments;
        GenContext callGenContext(genContext);
        if (declaringInfo == interfaceInfo)
        {
            arguments.push_back(access->expression);
        }
        else
        {
            callGenContext.typeAliasMap.insert_or_assign(".INTERFACE_OF_METHOD", declaringInfo->interfaceType);
            auto cast = nf.createAsExpression(access->expression, nf.createTypeReferenceNode(nf.createIdentifier(S(".INTERFACE_OF_METHOD"))));
            cast->pos = access->pos;
            cast->_end = access->_end;
            arguments.push_back(cast);
        }

        for (auto argument : callExpression->arguments)
        {
            arguments.push_back(argument);
        }

        NodeArray<TypeNode> typeArguments;
        if (callExpression->typeArguments.size() > 0)
        {
            for (auto [index, typeArgument] : llvm::enumerate(declaringInfo->typeArgs))
            {
                auto alias = ".INTERFACE_ARG" + std::to_string(index);
                callGenContext.typeAliasMap.insert_or_assign(alias, typeArgument);
                typeArguments.push_back(nf.createTypeReferenceNode(nf.createIdentifier(stows(alias)).as<Node>()));
            }

            for (auto typeArgument : callExpression->typeArguments)
            {
                typeArguments.push_back(typeArgument);
            }
        }

        auto function = nf.createIdentifier(stows(found->getValue()));
        function->pos = access->pos;
        function->_end = access->_end;
        auto call = nf.createCallExpression(function, typeArguments.size() > 0 ? typeArguments : NodeArray<TypeNode>(undefined), arguments);
        call->pos = callExpression->pos;
        call->_end = callExpression->_end;
        call->parent = callExpression->parent;
        return mlirGen(call, callGenContext);
    }

    // The type arguments of a class written without any, `new Some(2)`, for a receiver of `Opt<number>`: where the class, a
    // base of it or an interface gives its own parameter to the receiver's class or interface
    void MLIRGenImpl::typeArgumentsForReceiver(StringRef name, NodeArray<HeritageClause> heritageClauses, StringRef receiverOrigin,
                                               ArrayRef<mlir::Type> receiverArgs, llvm::StringMap<mlir::Type> &typeArguments, unsigned depth)
    {
        if (depth > 20)
        {
            return;
        }

        auto namespaceName = name.substr(0, name.rfind('.') == StringRef::npos ? 0 : name.rfind('.') + 1);
        for (auto &heritageClause : heritageClauses)
        {
            for (auto &type : heritageClause->types)
            {
                if (type->expression != SyntaxKind::Identifier || type->typeArguments.size() == 0)
                {
                    continue;
                }

                auto baseName = MLIRHelper::getName(type->expression.as<Identifier>());
                SmallVector<mlir::Type> baseArgs;
                if (receiverOrigin == baseName || receiverOrigin.ends_with("." + baseName))
                {
                    baseArgs.assign(receiverArgs.begin(), receiverArgs.end());
                }
                else
                {
                    llvm::StringMap<mlir::Type> given;
                    auto find = [&](auto &info, auto heritageOfBase) {
                        typeArgumentsForReceiver(info->name, heritageOfBase, receiverOrigin, receiverArgs, given, depth + 1);
                        for (auto &typeParam : info->typeParams)
                        {
                            baseArgs.push_back(given.lookup(typeParam->getName()));
                        }
                    };
                    auto fullName = (namespaceName + baseName).str();
                    auto baseInfo = getGenericClassInfoByFullName(fullName);
                    baseInfo = baseInfo ? baseInfo : getGenericClassInfoByFullName(baseName);
                    auto baseInterfaceInfo = baseInfo ? GenericInterfaceInfo::TypePtr() : getGenericInterfaceInfoByFullName(fullName);
                    baseInterfaceInfo = baseInfo || baseInterfaceInfo ? baseInterfaceInfo : getGenericInterfaceInfoByFullName(baseName);
                    if (baseInfo && baseInfo->classDeclaration)
                    {
                        find(baseInfo, baseInfo->classDeclaration->heritageClauses);
                    }
                    else if (baseInterfaceInfo && baseInterfaceInfo->interfaceDeclaration)
                    {
                        find(baseInterfaceInfo, baseInterfaceInfo->interfaceDeclaration->heritageClauses);
                    }
                }

                for (auto [index, typeArgument] : llvm::enumerate(type->typeArguments))
                {
                    if (index < baseArgs.size() && baseArgs[index] && typeArgument == SyntaxKind::TypeReference
                        && typeArgument.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier)
                    {
                        typeArguments[MLIRHelper::getName(typeArgument.as<TypeReferenceNode>()->typeName.as<Identifier>())] = baseArgs[index];
                    }
                }
            }
        }
    }

    bool MLIRGenImpl::startsFold(CallExpression call, Expression start, const GenContext &genContext)
    {
        auto isCallback = [&](Expression argument) {
            auto callback = stripParentheses(argument);
            return callback == SyntaxKind::ArrowFunction || callback == SyntaxKind::FunctionExpression || callback == SyntaxKind::Identifier;
        };
        auto callee = stripParentheses(call->expression);
        if (call->typeArguments.size() > 0)
        {
            return false;
        }

        if (callee == SyntaxKind::PropertyAccessExpression)
        {
            return llvm::is_contained({"reduce", "reduceRight"}, MLIRHelper::getName(callee.as<PropertyAccessExpression>()->name))
                && call->arguments.size() == 2 && call->arguments[1] == start && isCallback(call->arguments[0]);
        }

        if (callee != SyntaxKind::Identifier)
        {
            return false;
        }

        // `fold<T, U>(xs: T[], f: (a: U, x: T) => U, start: U): U`
        auto declared = usesOfSourceFile().declared.lookup(MLIRHelper::getName(callee.as<Identifier>()));
        auto nameOf = [](TypeNode type) {
            return type && type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                ? MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>()) : std::string();
        };
        for (auto node : declared)
        {
            if (node != SyntaxKind::FunctionDeclaration || node.as<FunctionDeclaration>()->typeParameters.size() == 0)
            {
                continue;
            }

            auto &parameters = node.as<FunctionDeclaration>()->parameters;
            for (size_t index = 0; index < call->arguments.size() && index < parameters.size(); index++)
            {
                auto name = call->arguments[index] == start ? nameOf(parameters[index]->type) : std::string();
                auto isTypeParameter = !name.empty()
                    && llvm::any_of(node.as<FunctionDeclaration>()->typeParameters, [&](auto parameter) { return MLIRHelper::getName(parameter->name) == name; });
                if (isTypeParameter && llvm::any_of(parameters, [&](auto parameter) {
                        return parameter->type && parameter->type == SyntaxKind::FunctionType
                            && nameOf(parameter->type.template as<FunctionTypeNode>()->type) == name; }))
                {
                    return true;
                }
            }
        }

        return false;
    }

    std::optional<ValueOrLogicalResult> MLIRGenImpl::mlirGenCallGivingExpected(CallExpression callExpression, const GenContext &genContext)
    {
        auto arrayType = genContext.receiverType ? dyn_cast<mlir_ts::ArrayType>(mth.stripOptionalType(genContext.receiverType)) : mlir_ts::ArrayType();
        if (!arrayType || callExpression->typeArguments.size() > 0 || mth.isGenericType(arrayType))
        {
            return std::nullopt;
        }

        // one a literal alone is not made for: its fields don't say which member it is, or what else a field may hold
        auto elementType = mth.stripOptionalType(arrayType.getElementType());
        auto unionType = dyn_cast<mlir_ts::UnionType>(elementType);
        auto isObject = llvm::IsaPred<mlir_ts::ObjectType, mlir_ts::InterfaceType, mlir_ts::TupleType>;
        if (unionType ? llvm::none_of(unionType.getTypes(), isObject) : !isObject(elementType))
        {
            return std::nullopt;
        }

        auto givesLiteral = [&](Node node) {
            auto value = stripParentheses(node.as<Expression>());
            while (value == SyntaxKind::ConditionalExpression)
            {
                value = stripParentheses(value.as<ConditionalExpression>()->whenTrue);
            }

            return value == SyntaxKind::ObjectLiteralExpression || (isa<mlir_ts::TupleType>(elementType) && value == SyntaxKind::ArrayLiteralExpression);
        };
        auto isUntypedCallback = [&](Expression argument) {
            auto callback = stripParentheses(argument);
            if ((callback != SyntaxKind::ArrowFunction && callback != SyntaxKind::FunctionExpression)
                || callback.as<FunctionLikeDeclarationBase>()->type || callback.as<FunctionLikeDeclarationBase>()->asteriskToken
                || hasModifier(callback, SyntaxKind::AsyncKeyword))
            {
                return false;
            }

            Node body = callback.as<FunctionLikeDeclarationBase>()->body;
            if (body != SyntaxKind::Block)
            {
                return givesLiteral(body);
            }

            auto gives = false;
            ts::visitPreorder(body, [&](Node node) {
                if (node == SyntaxKind::ReturnStatement)
                {
                    gives = gives || (node.as<ReturnStatement>()->expression && givesLiteral(node.as<ReturnStatement>()->expression));
                }

                return node != SyntaxKind::ArrowFunction && node != SyntaxKind::FunctionExpression && node != SyntaxKind::FunctionDeclaration
                    && node != SyntaxKind::MethodDeclaration && node != SyntaxKind::ClassDeclaration && node != SyntaxKind::ClassExpression;
            });
            return gives;
        };

        // the callback whose result the elements are
        Expression callback;
        auto callee = stripParentheses(callExpression->expression);
        if (callee == SyntaxKind::PropertyAccessExpression)
        {
            auto access = callee.as<PropertyAccessExpression>();
            auto name = MLIRHelper::getName(access->name);
            auto isFrom = name == "from" && access->expression == SyntaxKind::Identifier
                && MLIRHelper::getName(access->expression.as<Identifier>()) == "Array";
            auto index = isFrom ? 1 : 0;
            if ((name != "map" && !isFrom) || (int)callExpression->arguments.size() != index + 1
                || !isUntypedCallback(callExpression->arguments[index]))
            {
                return std::nullopt;
            }

            if (!isFrom && !isa_and_nonnull<mlir_ts::ArrayType, mlir_ts::ConstArrayType>(evaluate(access->expression, genContext)))
            {
                return std::nullopt;
            }

            callback = stripParentheses(callExpression->arguments[index]);
        }
        else if (callee == SyntaxKind::Identifier && llvm::any_of(callExpression->arguments, isUntypedCallback))
        {
            // `mapOf<T, U>(xs: T[], f: (x: T) => U): U[]`
            auto calleeValue = mlirGen(callee, genContext);
            auto info = calleeValue.failed_or_no_value() ? GenericFunctionInfo::TypePtr() : genericFunctionOf(V(calleeValue));
            auto declaration = info ? info->functionDeclaration : FunctionLikeDeclarationBase();
            if (!declaration || !declaration->type || declaration->type != SyntaxKind::ArrayType)
            {
                return std::nullopt;
            }

            auto nameOf = [](TypeNode type) {
                return type && type == SyntaxKind::TypeReference && type.as<TypeReferenceNode>()->typeName == SyntaxKind::Identifier
                        && type.as<TypeReferenceNode>()->typeArguments.size() == 0
                    ? MLIRHelper::getName(type.as<TypeReferenceNode>()->typeName.as<Identifier>()) : std::string();
            };
            auto given = nameOf(declaration->type.as<ArrayTypeNode>()->elementType);
            if (given.empty() || llvm::none_of(declaration->typeParameters, [&](auto parameter) { return MLIRHelper::getName(parameter->name) == given; }))
            {
                return std::nullopt;
            }

            for (size_t index = 0; index < callExpression->arguments.size() && index < declaration->parameters.size(); index++)
            {
                auto type = declaration->parameters[index]->type;
                if (type && type == SyntaxKind::FunctionType && nameOf(type.as<FunctionTypeNode>()->type) == given
                    && isUntypedCallback(callExpression->arguments[index]))
                {
                    callback = stripParentheses(callExpression->arguments[index]);
                    break;
                }
            }
        }

        if (!callback)
        {
            return std::nullopt;
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto name = MLIRHelper::getAnonymousName(loc(callExpression), ".gives_", getNamespaceName());
        GenContext typedGenContext(genContext);
        typedGenContext.typeAliasMap.erase(name);
        typedGenContext.typeAliasMap.insert({name, arrayType.getElementType()});

        // (while the call is made only: it may be made again, for another type)
        auto function = callback.as<FunctionLikeDeclarationBase>();
        function->type = nf.createTypeReferenceNode(nf.createIdentifier(convertUTF8toWide(name)).as<Node>()).as<TypeNode>();
        // (its names are from its place: another than the one it was made for where what it gives was not asked)
        function->pos = function->pos + 1;
        auto result = mlirGen(callExpression.as<Expression>(), typedGenContext);
        function->pos = function->pos - 1;
        function->type = undefined;
        return result;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(Identifier identifier, const GenContext &genContext)
    {
        auto location = loc(identifier);

        // a name in the body of a `with`: a property of its object
        if (genContext.withScope)
        {
            auto withValue = mlirGenWithScopeName(identifier, genContext);
            if (withValue.failed())
            {
                return mlir::failure();
            }

            if (withValue.value)
            {
                return withValue;
            }
        }

        // resolve name
        auto name = MLIRHelper::getName(identifier);

        // `const p = Promise.reject(e); p.catch(f)`: p holds e, and is rejected where it is read (#2305)
        if (isRejectedPromise(name))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto placed = [&](auto node) {
                node->pos = identifier->pos;
                node->_end = identifier->_end;
                return node;
            };
            MLIRValueGuard<bool> readingGuard(readingRejectionReason, true);
            // (how a call ended, keepRejectedCall: its value, or its exception)
            if (auto type = evaluate(identifier, genContext); type && mth.isAnyFunctionType(type))
            {
                return mlirGen(placed(nf.createCallExpression(identifier, undefined, NodeArray<Expression>{})).template as<Expression>(), genContext);
            }

            auto reject = placed(nf.createPropertyAccessExpression(placed(nf.createIdentifier(S("Promise"))), placed(nf.createIdentifier(S("reject")))));
            return mlirGen(placed(nf.createCallExpression(reject, undefined, NodeArray<Expression>{identifier})).template as<Expression>(), genContext);
        }

        if (name == "arguments" && !resolveIdentifier(location, name, genContext))
        {
            return mlirGenArguments(location, identifier, genContext);
        }

        // `const log: (m: string) => void = print`: a function that prints (#1639)
        if (auto printing = printFunctionAsCallback(identifier, genContext.receiverFuncType ? genContext.receiverFuncType : genContext.receiverType,
                                                    genContext))
        {
            return mlirGen(printing, genContext);
        }

        // info: can't validate it here, in case of "print" etc
        MLIRValueGuard<Node> readingGuard(readingName, identifier);
        MLIRValueGuard<StringRef> readingFieldGuard(readingNameField, std::exchange(testedField, StringRef()));
        MLIRValueGuard<bool> readingFieldIsAskedGuard(readingNameFieldIsAsked, std::exchange(testedFieldIsAsked, false));
        auto result = mlirGen(location, name, genContext);
        return result.failed_or_no_value() ? result : valueAsTested(location, identifier, V(result), genContext);
    }

    // `arguments` in a function: an `any[]` of the values of its parameters. An arrow has none of its own: it
    // would be the function's around it, which the arrow would have to capture.
    ValueOrLogicalResult MLIRGenImpl::mlirGenArguments(mlir::Location location, Identifier identifier, const GenContext &genContext)
    {
        if (genContext.bodyIsArrow)
        {
            emitError(location) << TSLANG_CODE(20503) << "'arguments' in an arrow function is not supported: use a rest parameter, "
                                << "`(...args) => ...`";
            return mlir::failure();
        }

        if (!genContext.bodyFuncProto)
        {
            emitError(location) << TSLANG_CODE(20504) << "'arguments' can only be used in a function";
            return mlir::failure();
        }

        SmallVector<mlir::Value, 4> values;
        mlir::Value restArguments;
        // what the caller gave for each optional parameter, the optional the parameter is made of (ts.ParamOpt):
        // `h(1)` of `h(a, b?)` gave one argument, not two (TSLANG 114, 183)
        SmallVector<mlir::Value, 4> givenOptional;
        auto anyOptional = false;
        for (auto &param : genContext.bodyFuncProto->getParams())
        {
            // a method's object is not one of its arguments
            if (param->getName() == THIS_NAME)
            {
                continue;
            }

            // a destructured parameter is the argument under the name the compiler gave it; a rest parameter's
            // elements are the arguments after the others (TSLANG 114)
            auto result = mlirGen(location, param->getName(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto value = V(result);

            // (`b?: number` is held as the optional it is given; `b = 7` as its value, made of that optional)
            mlir::Value given;
            if (isa<mlir_ts::OptionalType>(value.getType()) && !param->getIsMultiArgsParam())
            {
                given = value;
                anyOptional = true;
            }
            else if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
            {
                if (auto paramOpt = loadOp.getReference().getDefiningOp<mlir_ts::ParamOptionalOp>())
                {
                    given = paramOpt->getOperand(0);
                    anyOptional = true;
                }
            }

            if (!param->getIsMultiArgsParam())
            {
                givenOptional.push_back(given);
            }
            if (param->getIsMultiArgsParam())
            {
                if (!isa<mlir_ts::ArrayType>(value.getType()))
                {
                    emitError(location) << TSLANG_CODE(20505) << "'arguments' of a function whose rest parameter is not an array is not supported";
                    return mlir::failure();
                }

                restArguments = value;
                continue;
            }

            if (!isa<mlir_ts::AnyType>(value.getType()))
            {
                CAST(value, location, getAnyType(), value, genContext);
            }

            values.push_back(value);
        }

        mlir::Value argumentsArray;
        mlir::Value argumentsCount;
        if (restArguments)
        {
            // [...the others, ...rest], as an array literal with a spread is made: each element of the rest is
            // pushed, boxed as it goes in (a copy of the rest as an `any[]` first was never given back)
            SmallVector<ArrayElement> elements;
            for (auto value : values)
            {
                elements.push_back({value, false, false});
            }

            elements.push_back({restArguments, true, true});

            struct ArrayInfo arrayInfo{};
            arrayInfo.arrayElementType = getAnyType();
            auto result = createDynamicArrayFromArrayLiteral(location, elements, arrayInfo, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            argumentsArray = V(result);
        }
        else
        {
            // the array releases what it holds when it dies (as a rest parameter's array does)
            mlirGenRetainCaptured(location, values);
            argumentsArray = builder.create<mlir_ts::CreateArrayOp>(location, getArrayType(getAnyType()), values);

            // the number of the parameters, less one for each optional one that is undefined - given so or left out,
            // which the function can't tell apart: `h(1)` and `h(1, undefined)` of `h(a, b?)` are 1, by its name or
            // through a function value alike (USER RULING, #1199; a count a call by name passed was what a call
            // through a function value could not, TSLANG 186)
            if (anyOptional)
            {
                auto i32Type = builder.getI32Type();
                mlir::Value count = builder.create<mlir_ts::ConstantOp>(
                    location, getNumberType(), builder.getF64FloatAttr((double)givenOptional.size()));
                auto one = builder.create<mlir_ts::ConstantOp>(location, getNumberType(), builder.getF64FloatAttr(1.0));
                for (auto given : givenOptional)
                {
                    if (!given)
                    {
                        continue;
                    }

                    auto less = mlirGenBinaryValues(location, SyntaxKind::MinusToken, count, one, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(less)
                    auto hasValue = builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), given);
                    auto ifOp = builder.create<mlir_ts::IfOp>(location, mlir::TypeRange{getNumberType()}, hasValue, true);
                    builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{count});
                    builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                    builder.create<mlir_ts::ResultOp>(location, mlir::ValueRange{V(less)});
                    builder.setInsertionPointAfter(ifOp);
                    count = ifOp.getResult(0);
                }

                count = builder.create<mlir_ts::CastOp>(location, i32Type, count);
                // (set on the array's place: the local below, or a place of its own for a temporary)
                argumentsCount = builder.create<mlir_ts::CastOp>(location, builder.getIndexType(), count);
            }
        }

        // held by a local of its own: read as a temporary (`for (const v of arguments)`), a spread literal was
        // never given back under rc, and the array under -mm=own; one a local holds is
        // ...but not in a region of a loop itself (`i < arguments.length`): that has no scope of its own, and the
        // local would be given back by the function's, which the region does not dominate. There it stays a
        // temporary, as it was
        auto *regionOwner = builder.getInsertionBlock() ? builder.getInsertionBlock()->getParentOp() : nullptr;
        if (mlir::isa_and_nonnull<mlir_ts::ForOp, mlir_ts::WhileOp, mlir_ts::DoWhileOp>(regionOwner))
        {
            mlir::Value temporary = argumentsArray;
            if (argumentsCount)
            {
                auto arrayRef = builder.create<mlir_ts::VariableOp>(location, mlir_ts::RefType::get(argumentsArray.getType()),
                                                                    argumentsArray, builder.getBoolAttr(false),
                                                                    builder.getIndexAttr(0));
                builder.create<mlir_ts::SetLengthOfOp>(location, arrayRef, argumentsCount);
                temporary = builder.create<mlir_ts::LoadOp>(location, argumentsArray.getType(), arrayRef);
            }

            // ...a temporary nothing gave back (each test of `i < arguments.length`, each `arguments[i]` leaked the
            // array and the values boxed into it, rc and own): marked as arriving with a reference, it is given
            // back at the end of its block (releaseDiscardedTemporaries), as a discarded `new C()` is. Under rc it
            // is born at count 0, so the reference is taken here. (The array holds the boxes it was made of, and
            // gives them back with it; one with a rest parameter's elements pushed in is left as it was.)
            if (!restArguments && compileOptions.tracksOwnership())
            {
                if (compileOptions.isRefCounted())
                {
                    builder.create<mlir_ts::RetainOp>(location, temporary);
                }

                temporary.getDefiningOp()->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
            }

            return temporary;
        }

        auto name = ".arguments" + std::to_string(argumentsLocals++);
        GenContext localGenContext(genContext);
        localGenContext.allocateVarsOutsideOfOperation = false;
        localGenContext.allocateScopeOwnedVarsOutsideOfOperation = false;
        if (!registerVariable(
                location, name, false, VariableType::Const,
                [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                    return {argumentsArray.getType(), argumentsArray, TypeProvided::Yes};
                },
                localGenContext, /*showWarnings=*/false, /*forceLocalVar=*/true))
        {
            return mlir::failure();
        }

        auto local = resolveIdentifier(location, name, genContext);
        if (local && argumentsCount)
        {
            MLIRCodeLogic mcl(builder, compileOptions);
            if (auto localRef = mcl.GetReferenceFromValue(location, local))
            {
                builder.create<mlir_ts::SetLengthOfOp>(location, localRef, argumentsCount);
                return V(builder.create<mlir_ts::LoadOp>(location, local.getType(), localRef));
            }
        }

        return local;
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(mlir::Location location, StringRef name, const GenContext &genContext)
    {
        auto value = resolveIdentifier(location, name, genContext);
        if (value)
        {
            return value;
        }

        // the memory model the module is compiled for, as a string literal ("gc", "rc", "own",
        // "none"): `if (__MEMORY_MODEL__ === "gc")` is decided here, and the branch not taken is
        // never generated (foldLiteralCompare), so code another model needs - the collector's API,
        // a reference only gc has to keep - costs this one nothing, not even its facts under own
        // (a name that starts with `__` arrives escaped, with one more `_`, as TypeScript escapes it)
        // ...and the target's OS and architecture, named as Node's process.platform and
        // process.arch name them
        auto builtinName = name.starts_with("___") ? name.drop_front() : name;
        std::optional<std::string> constantText;
        llvm::Triple triple(compileOptions.moduleTargetTriple);
        if (builtinName == MEMORY_MODEL_IDENTIFIER)
        {
            constantText = memoryModelName(compileOptions.memoryModel);
        }
        else if (builtinName == TARGET_OS_IDENTIFIER)
        {
            constantText = targetOSName(triple);
        }
        else if (builtinName == TARGET_ARCH_IDENTIFIER)
        {
            constantText = targetArchName(triple);
        }

        if (constantText)
        {
            auto constant = mlirGenStringValue(location, *constantText);
            V(constant).getDefiningOp()->setAttr(COMPILE_TIME_CONSTANT_ATTR_NAME, builder.getUnitAttr());
            return constant;
        }

        if (MLIRCustomMethods::isInternalFunctionName(compileOptions, name))
        {
            auto symbOp = builder.create<mlir_ts::SymbolRefOp>(
                location, builder.getNoneType(), mlir::FlatSymbolRefAttr::get(builder.getContext(), name));
            symbOp->setAttr(BUILTIN_FUNC_ATTR_NAME, mlir::BoolAttr::get(builder.getContext(), true));
            return V(symbOp);
        }

        if (MLIRCustomMethods::isInternalObjectName(name))
        {
            mlir::Type type;

            if (name == "Symbol")
            {
                type = getSymbolType();
            }
            else
            {
                type = builder.getNoneType();
            }

            // set correct type
            auto symbOp = builder.create<mlir_ts::SymbolRefOp>(
                location, type, mlir::FlatSymbolRefAttr::get(builder.getContext(), name));            
            return V(symbOp);
        }

        // `this` where nothing gives it one - the module's top level, an arrow there, a plain function - is
        // `undefined`, as in an ES module and in strict mode
        if (name == THIS_NAME && !genContext.thisType && !genContext.thisClassType)
        {
            return V(builder.create<mlir_ts::UndefOp>(location, getUndefinedType()));
        }

        // `globalThis` itself, where the program declares none (`typeof globalThis`): an object, empty - its members are
        // the globals, which `globalThis.x` reads (globalThisMember). It was "can't resolve name: globalThis" (#1914)
        if (name == "globalThis")
        {
            NodeFactory nf(NodeFactoryFlags::None);
            NodeArray<ObjectLiteralElementLike> noProperties;
            auto emptyObject = nf.createObjectLiteralExpression(noProperties, false);
            return mlirGen(emptyObject.as<Expression>(), genContext);
        }

        // TODO: error, when we use  function_name(index: index) and index value is not provided in call function_name(index), index will be mistakenly tearted
        // as embeded type "index"
        if (!isEmbededType(name) && !circularTypeAliases.contains(name) && !valueTypesHoldingThemselves.contains(name))
        {
            emitError(location) << TSLANG_CODE(20506) << "can't resolve name: " << name;
        }
        else if (isEmbededType(name) && !genContext.allowPartialResolve)
        {
            // a caller that tries a type next (`new Array<number>()`) succeeds and the module shows no
            // diagnostics; one that doesn't said only "failed statement" (`Object.freeze(...)`, `x = Object`)
            // (not while a type is inferred, `evaluate`: `Object.keys` evaluated as a callee is the name as a value, and
            // where the call then failed - Object.keys of an `any` under -mm=own - the line came before its error, #2048)
            emitError(location) << TSLANG_CODE(20507) << "'" << name << "' is a type here, not a value";
        }

        return mlir::failure();
    }

    ValueOrLogicalResult MLIRGenImpl::mlirGen(ClassExpression classExpressionAST, const GenContext &genContext)
    {
        std::string fullName;

        // a class expression in the module's code (`for (let i...) array.push(class { f = i; })`): its members read the
        // code's locals as a class declared in a block of it does (InternalFlags::InModuleBlock)
        if (!genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp)
        {
            classExpressionAST->internalFlags |= InternalFlags::InModuleBlock;
        }

        // go to root
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(theModule.getBody());

            auto [result, fullNameRet] = mlirGen(classExpressionAST.as<ClassLikeDeclaration>(), genContext);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            fullName = fullNameRet;
        }

        auto location = loc(classExpressionAST);

        auto classInfo = getClassInfoByFullName(fullName);
        if (classInfo)
        {
            if (classInfo->isDeclaration)
            {
                auto undefClass = builder.create<mlir_ts::UndefOp>(location, classInfo->classType);
                return V(undefClass);
            }
            else
            {
                // A class expression's value only has to carry the class (its type and vtable), so
                // that `new X(...)`, casts to an interface and the like work on it. Allocate it and
                // set the vtable, but do not run the constructor: that would execute user code at
                // the class definition, with no arguments for its parameters.
                // It is a new object as `new C()`'s is, and arrives owned the same way (NewClassInstanceAsMethodCallOp):
                // unmarked, nothing gave it back (rc and own leaked one at each evaluation of the expression).
                // With the locals of the function around it that its members read (#2364)
                return mlirGenClassStandIn(location, classExpressionAST.as<ClassLikeDeclaration>(), classInfo, genContext);
            }
        }

        // a generic class is made for each list of type arguments it is used with; without them it has no value (the
        // statement failed without an error)
        if (classExpressionAST->typeParameters.size() > 0)
        {
            emitError(location) << TSLANG_CODE(20508) << "a generic class expression is not a value: declare it as a class (`class "
                                << (classExpressionAST->name ? MLIRHelper::getName(classExpressionAST->name) : std::string("C"))
                                << "<T> { ... }`) and use it with its type arguments";
        }

        return mlir::failure();
    }

} // namespace mlirgen
} // namespace typescript
