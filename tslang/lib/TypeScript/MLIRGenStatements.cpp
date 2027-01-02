// Statement-level code generation methods of MLIRGenImpl (see MLIRGenImpl.h).

#include "MLIRGenImpl.h"

#include "TypeScript/MLIRLogic/MLIRRTTIHelperVC.h"

#include "mlir/Dialect/Async/IR/Async.h"

#include "llvm/ADT/ScopeExit.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "mlir"

namespace typescript
{
namespace mlirgen
{

    // TypeScript's definite assignment (TS2454) for one `let` declared without a value: the reads of its name that a
    // path reaches before any assignment, over what follows the declaration in its block. Reads in a nested function
    // are not its (tsc reports none there), an assignment in a loop's body, under `&&`, `||`, `??`, `?:` or `?.` is
    // not one after it, and `v += x` reads. Where it can't tell - a label's break, a `for (;;)`, a switch with a
    // default, a do-while that breaks, a destructuring - it takes the name as assigned: it misses an error rather than
    // reports a wrong one (the slot holds its type's default either way, adjustLocalVariableType).
    class UnassignedReads
    {
        std::string name;
        llvm::SmallVector<Node> &reads;
        // whether the name is assigned on every path that reaches here (true where nothing does: after a return)
        bool assigned = false;

        bool isName(Node node)
        {
            return node == SyntaxKind::Identifier && MLIRHelper::getName(node.as<Identifier>()) == name;
        }

        static bool isFunctionLike(Node node)
        {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::ClassExpression:
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::Constructor:
                return true;
            default:
                return false;
            }
        }

        static bool isTypeNode(Node node)
        {
            auto kind = (SyntaxKind)node;
            return kind >= SyntaxKind::FirstTypeNode && kind <= SyntaxKind::LastTypeNode;
        }

        // whether `node` mentions the name anywhere (a destructuring target, say)
        bool mentions(Node node)
        {
            // (the visitor visits what is under the node, not the node)
            auto found = node && isName(node);
            ts::VisitorAST visitor([&](Node child) { found = found || isName(child); });
            visitor.visit(node);
            return found;
        }

        // whether a statement has a break or continue of its own (not a nested function's)
        static bool breaksOrContinues(Node node)
        {
            // (a work list, not a recursion: a long `a + b + c ...` in the statement overflowed the stack, GitHub #1439)
            llvm::SmallVector<Node> work{node};
            ts::FuncT<> pushNode = [&](Node child) -> Node {
                if (child)
                {
                    work.push_back(child);
                }

                return undefined;
            };
            ts::ArrayFuncT<> pushArray = [&](NodeArray<Node> children) -> Node {
                for (auto child : children)
                {
                    if (child)
                    {
                        work.push_back(child);
                    }
                }

                return undefined;
            };

            while (!work.empty())
            {
                auto child = work.pop_back_val();
                if (!child || isFunctionLike(child))
                {
                    continue;
                }

                if (child == SyntaxKind::BreakStatement || child == SyntaxKind::ContinueStatement)
                {
                    return true;
                }

                ts::forEachChild(child, pushNode, pushArray);
            }

            return false;
        }

        // the reads and assignments of an expression, in the order they run
        void expression(Node node)
        {
            if (!node || isFunctionLike(node) || isTypeNode(node))
            {
                return;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Identifier:
                if (!assigned && isName(node))
                {
                    reads.push_back(node);
                }

                return;
            case SyntaxKind::BinaryExpression: {
                auto binaryExpression = node.as<BinaryExpression>();
                auto left = binaryExpression->left;
                auto right = binaryExpression->right;
                auto op = (SyntaxKind)binaryExpression->operatorToken;

                // a chain of operators that neither assign nor may skip their right side (`a + b + c ...`): its
                // innermost left first, then each right in turn, as they run - a loop, not one level of recursion per
                // operator, which overflowed the stack at about 556 terms (GitHub #1439)
                auto plain = [](SyntaxKind kind) {
                    return !ts::isAssignmentOperator(kind) && kind != SyntaxKind::AmpersandAmpersandToken &&
                           kind != SyntaxKind::BarBarToken && kind != SyntaxKind::QuestionQuestionToken;
                };
                if (plain(op) && left == SyntaxKind::BinaryExpression)
                {
                    llvm::SmallVector<Node> rights;
                    Node current = node;
                    while (current == SyntaxKind::BinaryExpression &&
                           plain((SyntaxKind)current.as<BinaryExpression>()->operatorToken))
                    {
                        rights.push_back(current.as<BinaryExpression>()->right);
                        current = current.as<BinaryExpression>()->left;
                    }

                    expression(current);
                    for (auto it = rights.rbegin(); it != rights.rend(); ++it)
                    {
                        expression(*it);
                    }

                    return;
                }

                if (op == SyntaxKind::EqualsToken)
                {
                    if (isName(left))
                    {
                        expression(right);
                        assigned = true;
                        return;
                    }

                    // a destructuring that names it: taken as assigned (its defaults are not looked at)
                    if ((left == SyntaxKind::ArrayLiteralExpression || left == SyntaxKind::ObjectLiteralExpression) &&
                        mentions(left))
                    {
                        expression(right);
                        assigned = true;
                        return;
                    }

                    expression(left);
                    expression(right);
                    return;
                }

                if (op == SyntaxKind::AmpersandAmpersandToken || op == SyntaxKind::BarBarToken ||
                    op == SyntaxKind::QuestionQuestionToken || ts::isLogicalOrCoalescingAssignmentOperator(op))
                {
                    expression(left);
                    auto before = assigned;
                    expression(right);
                    assigned = before;
                    return;
                }

                expression(left);
                expression(right);
                // `v += x` read it first
                if (ts::isAssignmentOperator(op) && isName(left))
                {
                    assigned = true;
                }

                return;
            }
            case SyntaxKind::ConditionalExpression: {
                auto conditional = node.as<ConditionalExpression>();
                expression(conditional->condition);
                auto before = assigned;
                expression(conditional->whenTrue);
                auto whenTrue = assigned;
                assigned = before;
                expression(conditional->whenFalse);
                assigned = assigned && whenTrue;
                return;
            }
            case SyntaxKind::PropertyAccessExpression:
                // (`o.v` names a property)
                expression(node.as<PropertyAccessExpression>()->expression);
                return;
            case SyntaxKind::ElementAccessExpression: {
                auto elementAccess = node.as<ElementAccessExpression>();
                expression(elementAccess->expression);
                auto before = assigned;
                expression(elementAccess->argumentExpression);
                if (elementAccess->questionDotToken)
                {
                    assigned = before;
                }

                return;
            }
            case SyntaxKind::CallExpression: {
                auto callExpression = node.as<CallExpression>();
                expression(callExpression->expression);
                auto before = assigned;
                for (auto argument : callExpression->arguments)
                {
                    expression(argument);
                }

                if (callExpression->questionDotToken)
                {
                    assigned = before;
                }

                return;
            }
            case SyntaxKind::PropertyAssignment: {
                // (`{ v: 1 }` names a property; a computed one reads)
                auto propertyAssignment = node.as<PropertyAssignment>();
                if (propertyAssignment->name == SyntaxKind::ComputedPropertyName)
                {
                    expression(propertyAssignment->name);
                }

                expression(propertyAssignment->initializer);
                return;
            }
            case SyntaxKind::ShorthandPropertyAssignment: {
                auto shorthand = node.as<ShorthandPropertyAssignment>();
                expression(shorthand->name);
                expression(shorthand->objectAssignmentInitializer);
                return;
            }
            case SyntaxKind::JsxAttribute:
                expression(node.as<JsxAttribute>()->initializer);
                return;
            case SyntaxKind::NonNullExpression:
                // (`v!` says it is assigned: tsc reports none)
                if (isName(node.as<NonNullExpression>()->expression))
                {
                    return;
                }

                break;
            default:
                break;
            }

            ts::FuncT<> visitNode;
            ts::ArrayFuncT<> visitArray;
            visitNode = [&](Node child) -> Node {
                expression(child);
                return undefined;
            };
            visitArray = [&](NodeArray<Node> array) -> Node {
                for (auto child : array)
                {
                    expression(child);
                }

                return undefined;
            };
            ts::forEachChild(node, visitNode, visitArray);
        }

        void declarations(Node declarationList)
        {
            for (auto declaration : declarationList.as<VariableDeclarationList>()->declarations)
            {
                expression(declaration->initializer);
            }
        }

        void statements(NodeArray<Statement> list)
        {
            for (auto item : list)
            {
                statement(item);
            }
        }

        void statement(Node node)
        {
            if (!node)
            {
                return;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::Block:
                statements(node.as<ts::Block>()->statements);
                return;
            case SyntaxKind::ExpressionStatement:
                expression(node.as<ExpressionStatement>()->expression);
                return;
            case SyntaxKind::VariableStatement:
                declarations(node.as<VariableStatement>()->declarationList);
                return;
            case SyntaxKind::IfStatement: {
                auto ifStatement = node.as<IfStatement>();
                expression(ifStatement->expression);
                auto before = assigned;
                statement(ifStatement->thenStatement);
                auto thenAssigned = assigned;
                assigned = before;
                statement(ifStatement->elseStatement);
                assigned = assigned && thenAssigned;
                return;
            }
            case SyntaxKind::ReturnStatement:
                expression(node.as<ReturnStatement>()->expression);
                assigned = true;
                return;
            case SyntaxKind::ThrowStatement:
                expression(node.as<ThrowStatement>()->expression);
                assigned = true;
                return;
            case SyntaxKind::BreakStatement:
            case SyntaxKind::ContinueStatement:
                assigned = true;
                return;
            case SyntaxKind::WhileStatement: {
                auto whileStatement = node.as<WhileStatement>();
                expression(whileStatement->expression);
                auto afterCondition = assigned;
                statement(whileStatement->statement);
                // (`while (true)` leaves only by a break)
                assigned = afterCondition || whileStatement->expression == SyntaxKind::TrueKeyword;
                return;
            }
            case SyntaxKind::DoStatement: {
                auto doStatement = node.as<DoStatement>();
                statement(doStatement->statement);
                expression(doStatement->expression);
                assigned = assigned || breaksOrContinues(doStatement->statement);
                return;
            }
            case SyntaxKind::ForStatement: {
                auto forStatement = node.as<ForStatement>();
                if (forStatement->initializer == SyntaxKind::VariableDeclarationList)
                {
                    declarations(forStatement->initializer);
                }
                else
                {
                    expression(forStatement->initializer);
                }

                expression(forStatement->condition);
                auto afterCondition = assigned;
                statement(forStatement->statement);
                expression(forStatement->incrementor);
                assigned = afterCondition || !forStatement->condition ||
                           forStatement->condition == SyntaxKind::TrueKeyword;
                return;
            }
            case SyntaxKind::ForOfStatement:
            case SyntaxKind::ForInStatement: {
                auto initializer = node == SyntaxKind::ForOfStatement ? node.as<ForOfStatement>()->initializer
                                                                       : node.as<ForInStatement>()->initializer;
                auto iterationStatement = node.as<IterationStatement>();
                expression(iterationStatement->expression);
                auto beforeLoop = assigned;
                if (initializer != SyntaxKind::VariableDeclarationList && mentions(initializer))
                {
                    assigned = true;
                }

                statement(iterationStatement->statement);
                // (none may run)
                assigned = beforeLoop;
                return;
            }
            case SyntaxKind::SwitchStatement: {
                auto switchStatement = node.as<SwitchStatement>();
                expression(switchStatement->expression);
                auto afterExpression = assigned;
                auto hasDefault = false;
                for (auto clause : switchStatement->caseBlock->clauses)
                {
                    // a case may be where the switch goes first
                    assigned = afterExpression;
                    if (clause == SyntaxKind::CaseClause)
                    {
                        expression(clause.as<CaseClause>()->expression);
                    }
                    else
                    {
                        hasDefault = true;
                    }

                    statements(clause->statements);
                }

                // with a default one case runs, but which one breaks before assigning is not followed; without one,
                // the cases may cover every value (tsc's exhaustive switch over a union of literals), which types
                // tell, not this walk: taken as assigned when a case assigns it, else as before the switch
                assigned = afterExpression || hasDefault || mentions(switchStatement->caseBlock);
                return;
            }
            case SyntaxKind::TryStatement: {
                auto tryStatement = node.as<TryStatement>();
                auto beforeTry = assigned;
                statement(tryStatement->tryBlock);
                auto afterTry = assigned;
                auto afterCatch = true;
                if (tryStatement->catchClause)
                {
                    // (what threw may have been before the assignment)
                    assigned = beforeTry;
                    statement(tryStatement->catchClause->block);
                    afterCatch = assigned;
                }

                auto afterBoth = afterTry && afterCatch;
                if (tryStatement->finallyBlock)
                {
                    assigned = beforeTry;
                    statement(tryStatement->finallyBlock);
                    afterBoth = afterBoth || assigned;
                }

                assigned = afterBoth;
                return;
            }
            case SyntaxKind::LabeledStatement:
                statement(node.as<LabeledStatement>()->statement);
                return;
            default:
                // a declaration (a function, a class: its reads are not this one's), an empty statement
                return;
            }
        }

      public:
        UnassignedReads(std::string name, llvm::SmallVector<Node> &reads) : name(std::move(name)), reads(reads)
        {
        }

        // the declarations after the one in its list, then the statements after it
        void run(NodeArray<VariableDeclaration> restOfList, NodeArray<Statement> following)
        {
            // another declaration of the name there (a nested block's, a closure's parameter) would need scopes told
            // apart: none is reported then
            auto shadowed = false;
            auto check = [&](Node child) {
                if (child == SyntaxKind::VariableDeclaration || child == SyntaxKind::Parameter ||
                    child == SyntaxKind::BindingElement)
                {
                    shadowed = shadowed || mentions(child.as<NamedDeclaration>()->name);
                }
                else if (child == SyntaxKind::FunctionDeclaration || child == SyntaxKind::ClassDeclaration)
                {
                    auto declared = child.as<NamedDeclaration>()->name;
                    shadowed = shadowed || (declared && isName(declared));
                }
            };
            // (the visitor visits what is under a node, not the node)
            ts::VisitorAST visitor(check);
            for (auto item : restOfList)
            {
                check(item);
                visitor.visit(item);
            }

            for (auto item : following)
            {
                check(item);
                visitor.visit(item);
            }

            if (shadowed)
            {
                return;
            }

            for (auto item : restOfList)
            {
                expression(item->initializer);
            }

            statements(following);
        }
    };

    // Of each `let v: T;` a statement of this list declares without a value: the reads of `v` before it is definitely
    // assigned, for mlirGen(VariableDeclaration) to report once the type is known to be a union that owns heap
    // memory (checkUnionLetReadsBeforeAssignment). Only with strict null checks; a `let v!: T;` says it is assigned.
    void MLIRGenImpl::noteUnassignedLetReads(NodeArray<Statement> statements)
    {
        for (size_t index = 0; index < statements.size(); index++)
        {
            auto statement = statements[index];
            if (statement != SyntaxKind::VariableStatement)
            {
                continue;
            }

            auto declarationList = statement.as<VariableStatement>()->declarationList;
            if ((declarationList->flags & NodeFlags::Let) != NodeFlags::Let)
            {
                continue;
            }

            auto &declarations = declarationList->declarations;
            for (size_t position = 0; position < declarations.size(); position++)
            {
                auto declaration = declarations[position];
                if (declaration->initializer || !declaration->type || declaration->name != SyntaxKind::Identifier)
                {
                    continue;
                }

                NodeArray<VariableDeclaration> restOfList;
                for (auto next = position + 1; next < declarations.size(); next++)
                {
                    restOfList.push_back(declarations[next]);
                }

                NodeArray<Statement> following;
                for (auto next = index + 1; next < statements.size(); next++)
                {
                    following.push_back(statements[next]);
                }

                auto name = MLIRHelper::getName(declaration->name.as<Identifier>());
                UnassignedLet noted{declaration};
                if (compileOptions.strictNullChecks && !declaration->exclamationToken)
                {
                    UnassignedReads(name, noted.reads).run(restOfList, following);
                }

                // (a loop head naming it: `for (v of xs)`, `for ([v] of xs)`)
                auto checkHead = [&](Node node) {
                    if (node != SyntaxKind::ForOfStatement && node != SyntaxKind::ForInStatement)
                    {
                        return;
                    }

                    auto initializer = node == SyntaxKind::ForOfStatement ? node.as<ForOfStatement>()->initializer
                                                                           : node.as<ForInStatement>()->initializer;
                    if (initializer == SyntaxKind::VariableDeclarationList)
                    {
                        return;
                    }

                    auto found = initializer == SyntaxKind::Identifier &&
                                 MLIRHelper::getName(initializer.as<Identifier>()) == name;
                    ts::VisitorAST names([&](Node child) {
                        found = found || (child == SyntaxKind::Identifier && MLIRHelper::getName(child.as<Identifier>()) == name);
                    });
                    names.visit(initializer);
                    noted.assignedByLoopHead = noted.assignedByLoopHead || found;
                };
                // (the visitor visits what is under a node, not the node)
                ts::VisitorAST loopHeads(checkHead);
                for (auto item : following)
                {
                    checkHead(item);
                    loopHeads.visit(item);
                }

                unassignedLetReads[static_cast<void *>(declaration.instance.get())] = std::move(noted);
            }
        }
    }

    // Does a `return` of this value return nothing: a `never` in a function with no result, or an `undefined` in one
    // declared `void`? (In a discovery pass a `never` is still the return type being found.)
    bool MLIRGenImpl::returnsNoValue(mlir::Value value, mlir::Type explicitReturnType, const GenContext &genContext)
    {
        // (this function's own: in one nested in a function that returns a value, the name is the outer one's - "using
        // value defined outside the region")
        auto returnVariable = symbolTable.lookup(RETURN_VARIABLE_NAME);
        if (returnVariable.second && returnVariable.first)
        {
            mlir_ts::FuncOp funcOp = genContext.funcOp;
            auto *region = returnVariable.first.getParentRegion();
            if (!funcOp || !region || funcOp->isAncestor(region->getParentOp()))
            {
                return false;
            }
        }

        if (isa<mlir_ts::NeverType>(value.getType()))
        {
            return !genContext.passResult;
        }

        return explicitReturnType && isa<mlir_ts::VoidType>(explicitReturnType)
               && isa<mlir_ts::UndefinedType, mlir_ts::VoidType>(value.getType());
    }

    // The slots a concise arrow body gives back as it returns (mlirGenBody says which)
    void MLIRGenImpl::releaseConciseBodySlots(mlir::Location location, const GenContext &genContext)
    {
        if (!genContext.ownedVars)
        {
            return;
        }

        for (auto storage : llvm::reverse(*genContext.ownedVars))
        {
            auto varOp = storage.getDefiningOp<mlir_ts::VariableOp>();
            if (varOp && (varOp->hasAttr(DEFAULT_VALUE_SLOT_ATTR_NAME) || varOp->hasAttr(PATTERN_DEFAULT_SLOT_ATTR_NAME) ||
                          (compileOptions.memoryModel == MemoryModelRC && varOp->hasAttr(OWNED_LOCAL_ATTR_NAME))))
            {
                builder.create<mlir_ts::ReleaseSlotOp>(location, storage)
                    ->setAttr(SCOPE_EXIT_RELEASE_ATTR_NAME, builder.getUnitAttr());
            }
        }
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenBody(Node body, const GenContext &genContext)
    {
        auto kind = (SyntaxKind)body;
        if (kind == SyntaxKind::Block)
        {
            return mlirGen(body.as<ts::Block>(), genContext);
        }

        if (kind == SyntaxKind::ModuleBlock)
        {
            return mlirGen(body.as<ModuleBlock>(), genContext);
        }

        if (isStatement(body))
        {
            return mlirGen(body.as<Statement>(), genContext);
        }

        if (isExpression(body))
        {
            markReturnedLiterals(body);
            markReturnedTuples(body.as<Expression>());

            // `(s): R => c ? ["ok", s] : ["err", n]`: as the return statement makes it (returnsEitherTuple). And so is an
            // arrow returned, `(c): P => (s) => ...`, typed by the declared type: its own result was what its body gives, no
            // P where it captures `c` (#2674)
            auto returned = stripParentheses(body.as<Expression>());
            auto returnsFunction = returned == SyntaxKind::ArrowFunction || returned == SyntaxKind::FunctionExpression;
            if (!genContext.discardReturnValue && (returnsFunction || returnsEitherTuple(body.as<Expression>(), genContext)))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto returnStatement = nf.createReturnStatement(body.as<Expression>());
                returnStatement->pos = body->pos;
                returnStatement->_end = body->_end;
                return mlirGen(returnStatement.as<Statement>(), genContext);
            }

            // expected to be what the function says it returns, as the return statement's value is (`(): [number, string] =>
            // [1, "x"]` was made an array, #1548). Not an object literal, which is cast to it once made: made as it, the
            // parameters it holds are borrows -mm=own refuses (own_fallback_returned_record_loop.ts). Except one returned
            // as an interface (`x => ({ x })` of a `map` given as a `P[]`), made as given to it: with a place for each
            // optional field it leaves out (#1819). And except one with methods, whose untyped parameters the type says -
            // of other types it was copied, and the copy's methods had lost the variables around them (#2213)
            auto hasMethods = [&](Expression literal) {
                return literal == SyntaxKind::ObjectLiteralExpression
                    && llvm::any_of(literal.as<ObjectLiteralExpression>()->properties, [](auto property) {
                           return property == SyntaxKind::MethodDeclaration
                               || (property == SyntaxKind::PropertyAssignment
                                   && (property.template as<PropertyAssignment>()->initializer == SyntaxKind::ArrowFunction
                                       || property.template as<PropertyAssignment>()->initializer == SyntaxKind::FunctionExpression));
                       });
            };
            GenContext receiverTypeGenContext(genContext);
            if (auto exactReturnType = getExplicitReturnTypeOfCurrentFunction(genContext);
                exactReturnType
                && (stripParentheses(body.as<Expression>()) != SyntaxKind::ObjectLiteralExpression
                    || hasMethods(stripParentheses(body.as<Expression>()))
                    || isUnionOfShapes(exactReturnType)
                    || (compileOptions.memoryModel != MemoryModelOwn
                        && isa<mlir_ts::InterfaceType>(mth.stripOptionalType(exactReturnType)))))
            {
                receiverTypeGenContext.clearReceiverTypes();
                receiverTypeGenContext.receiverType = exactReturnType;
            }
            // (made while the function's result is found out: the type it declares, as the return statement's below)
            else if (!exactReturnType && genContext.dryRunReturnTypeOf && genContext.funcOp
                     && (yieldsExpression(body.as<Expression>(), hasMethods)
                         || stripParentheses(body.as<Expression>()) == SyntaxKind::ObjectLiteralExpression)
                     && genContext.dryRunReturnTypeOf == mlir_ts::FuncOp(genContext.funcOp).getOperation())
            {
                auto declaredType = dryRunResultType(genContext);
                if (declaredType && !mth.isGenericType(declaredType)
                    && ((yieldsExpression(body.as<Expression>(), hasMethods) && isObjectTypeOrListOfThem(declaredType))
                        || isUnionOfShapes(declaredType)))
                {
                    receiverTypeGenContext.clearReceiverTypes();
                    receiverTypeGenContext.receiverType = declaredType;
                }
            }

            auto bodyExpression = body.as<Expression>();
            if (auto type = genContext.funcOp ? readonlyArrayResults.lookup(mlir_ts::FuncOp(genContext.funcOp).getName()) : TypeNode())
            {
                bodyExpression = tupleAsReadonlyArray(bodyExpression, type, genContext);
            }

            auto result = mlirGen(bodyExpression, receiverTypeGenContext);
            EXIT_IF_FAILED(result)
            auto resultValue = V(result);
            // a read with no value in a discovery pass is one not resolved yet (`() => this.prop`, a get
            // accessor declared later): asked again, as the return statement's is, not taken as a body
            // returning nothing. A call can return nothing.
            if (!resultValue && genContext.allowPartialResolve && !genContext.discardReturnValue)
            {
                auto expression = body.as<Expression>();
                while (expression == SyntaxKind::ParenthesizedExpression)
                {
                    expression = expression.as<ParenthesizedExpression>()->expression;
                }

                if (expression == SyntaxKind::PropertyAccessExpression || expression == SyntaxKind::ElementAccessExpression ||
                    expression == SyntaxKind::Identifier)
                {
                    return mlir::failure();
                }
            }

            // `() => print(n)` given for a function that returns `any`: undefined, as it is in JavaScript. The result was left
            // as it was in memory, which a caller dropping it freed (#1652)
            if (!resultValue && !genContext.discardReturnValue && !genContext.allowPartialResolve && genContext.funcOp)
            {
                auto results = mlir_ts::FuncOp(genContext.funcOp).getFunctionType().getResults();
                if (results.size() == 1 && isa<mlir_ts::AnyType>(results.front()))
                {
                    mlir::Value undefinedValue = builder.create<mlir_ts::UndefOp>(loc(body), getUndefinedType());
                    CAST(resultValue, loc(body), getAnyType(), undefinedValue, genContext);
                }
            }

            // `() => fail()` of a `fail` that returns `never`, `(): void => undefined`: as at the return statement,
            // the value is evaluated and nothing is returned ("can't find return variable")
            if (resultValue && !genContext.discardReturnValue
                && returnsNoValue(resultValue, getExplicitReturnTypeOfCurrentFunction(genContext), genContext))
            {
                releaseConciseBodySlots(loc(body), genContext);
                builder.create<mlir_ts::ReturnOp>(loc(body));
                return mlir::success();
            }

            if (resultValue && !genContext.discardReturnValue)
            {
                // A concise arrow body (`() => expr`) returns without going through the return
                // statement, so it did not get the retain that makes every function hand back
                // +1 (§9.24). There is no scope exit here to free the value, so this is not
                // fixing a dangling read - it is the convention itself: a caller cannot be told
                // "calls return owned" while one shape of function quietly returns borrowed.
                // §9.27's classification checks for exactly this retain, so without it every
                // arrow function would be excluded.
                //
                // as at the return statement below: with no declared return type, a generic function
                // is one function (its untyped parameters `any`) and a class is its value
                if (!getExplicitReturnTypeOfCurrentFunction(genContext))
                {
                    // `() => x!` of a `number | undefined` returns a number (#1651)
                    if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(resultValue.getType());
                        optionalType && stripParentheses(body.as<Expression>()) == SyntaxKind::NonNullExpression)
                    {
                        resultValue = builder.create<mlir_ts::ValueOp>(loc(body), optionalType.getElementType(), resultValue);
                    }

                    if (isGenericFunctionReference(resultValue))
                    {
                        auto instantiated = instantiateGenericFunctionWithAny(loc(body), resultValue, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(instantiated)
                        resultValue = V(instantiated);
                    }

                    if (resultValue.getDefiningOp<mlir_ts::ClassRefOp>())
                    {
                        auto classValue = classRefAsClassValue(loc(body), resultValue, genContext);
                        EXIT_IF_FAILED_OR_NO_VALUE(classValue)
                        resultValue = V(classValue);
                    }
                }

                // Cast first, for the reason spelled out at the return statement below.
                EXIT_IF_FAILED(castToDeclaredReturnType(loc(body), resultValue, genContext))

                mlirGenRetainCaptured(loc(body), mlir::ValueRange{resultValue}, /*atLastUse=*/true);

                // ...but a slot owning a parameter's default value (-mm=rc, processOptionalParam) is given back
                // here, as a return statement's scope exit gives it back: what follows the return is not reached.
                // So are a destructured parameter's default slot (-mm=own, ownPatternDefaultSlot) and the names a
                // destructured parameter binds (-mm=rc, mlirGenFunctionParamsBindings): `({ a, b }) => a + b`
                // never gave them back (the ownership verifier: "some path out of the function never gives back")
                releaseConciseBodySlots(loc(body), genContext);

                return mlirGenReturnValue(loc(body), resultValue, false, genContext);
            }

            // (and a body of no value, `({ user }) => print(user)`, as well, #1770)
            releaseConciseBodySlots(loc(body), genContext);
            builder.create<mlir_ts::ReturnOp>(loc(body));
            return mlir::success();
        }

        llvm_unreachable("unknown body type");
    }

    void MLIRGenImpl::clearState(NodeArray<Statement> statements)
    {
        for (auto &statement : statements)
        {
            statement->processed = false;
        }
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(NodeArray<Statement> statements, const GenContext &genContext)
    {
        SymbolTableScopeT varScope(symbolTable);

        // (for the statements of the referenced file itself, not of a namespace or a function in it)
        auto declaredLater = referencingFile;
        MLIRValueGuard<SourceFile> referencingGuard(referencingFile, SourceFile());

        noteUnassignedLetReads(statements);

        // What a run before this one did is cleared when it ends, but for the statements a failed run
        // of the real pass generated: the run is tried again (a namespace whose function names a class
        // declared after it), and what it generated is still in the module, so those are not generated
        // twice ("redefinition of symbol"). A dummy run's ops are thrown away; it clears them all.
        auto keepGenerated = !genContext.dummyRun && !genContext.allowPartialResolve;
        auto clearOnFailure = llvm::make_scope_exit([&]() {
            if (!keepGenerated)
            {
                clearState(statements);
            }
        });

        // The errors of a pass that is retried are not those of the statements: a statement naming what
        // is declared further down (lib.generics' `allSettled` and `PromiseFulfilledResult`) fails the
        // first pass and is fine in the next. They stayed in the postponed messages, which an error in
        // a file read after this one printed in full - before its own error - so a program failing on
        // its own `export default 2 + 2` was reported as "generic type PromiseFulfilledResult can't be
        // found" in the default library. Kept: warnings, which a statement done in an earlier pass
        // does not give again, and what was there before this list.
        auto postponedMark = genContext.postponedMessages ? genContext.postponedMessages->size() : 0;
        auto dropStaleErrors = [&]() {
            if (!genContext.postponedMessages || genContext.postponedMessages->size() <= postponedMark)
            {
                return;
            }

            auto &messages = *genContext.postponedMessages;
            messages.erase(std::remove_if(messages.begin() + postponedMark, messages.end(),
                                          [](const std::unique_ptr<mlir::Diagnostic> &diag) {
                                              return diag->getSeverity() == mlir::DiagnosticSeverity::Error;
                                          }),
                           messages.end());
        };

        auto notResolved = 0;
        do
        {
            auto noErrorLocation = true;
            mlir::Location errorLocation = mlir::UnknownLoc::get(builder.getContext());
            auto lastTimeNotResolved = notResolved;
            if (lastTimeNotResolved > 0)
            {
                dropStaleErrors();
            }

            notResolved = 0;
            for (auto &statement : statements)
            {
                if (statement->processed)
                {
                    continue;
                }

                // as in the module's processStatements: a failed statement can leave the builder before an op
                // it erased
                auto insertionPointBefore = builder.saveInsertionPoint();
                if (failed(mlirGen(statement, genContext)))
                {
                    builder.restoreInsertionPoint(insertionPointBefore);
                    if (noErrorLocation)
                    {
                        errorLocation = loc(statement);
                        noErrorLocation = false;
                    }

                    notResolved++;
                }
                else
                {
                    statement->processed = true;
                }
            }

            // repeat if not all resolved
            if (lastTimeNotResolved > 0 && lastTimeNotResolved == notResolved)
            {
                // (with the types of the file that references this one)
                if (declaredLater)
                {
                    auto file = declaredLater;
                    declaredLater = SourceFile();
                    if (declareTypesOfReferencingFile(file, genContext))
                    {
                        notResolved++;
                        continue;
                    }
                }

                // Third layer of the chained-sibling-method-return discovery gap (see
                // chained-sibling-method-return-gap memory): a statement in THIS list can
                // fail to converge not because of a real dependency cycle, but because it
                // contains an object literal whose method bodies are being speculatively
                // walked (return-type/captured-var discovery for an OUTER function with no
                // explicit return type - discoverFunctionReturnTypeAndCapturedVars) and a
                // sibling method's prototype isn't registered yet. That nested discovery
                // already fails silently (no diagnostic) under dummyRun/allowPartialResolve
                // per the two gates in mlirGenPropertyAccessExpressionBaseLogic and
                // discoverFunctionReturnTypeAndCapturedVars - but this loop's own "no
                // progress across retries" diagnostic didn't check the same condition, so a
                // legitimately-not-yet-resolvable statement here still hard-aborted the
                // whole enclosing discovery with a real, user-facing error. Same idiom as
                // those two gates: skip the diagnostic, still signal non-convergence via
                // mlir::failure() so the real (non-dummy) compile pass gets a chance to
                // resolve it once every sibling's prototype is registered.
                if (!genContext.dummyRun && !genContext.allowPartialResolve)
                {
                    // class can depends on other class declarations
                    emitError(errorLocation) << TSLANG_CODE(20544) << "can't resolve dependencies in namespace";
                }

                return mlir::failure();
            }
        } while (notResolved > 0);

        // all resolved: the errors of the passes before the last one were all of statements now done
        dropStaleErrors();

        // clear states to be able to run second time
        clearState(statements);

        return mlir::success();
    }

    // A `var` of the name of a `let`, `const` or class of the block around it (`{ let f = 1; var f = 2; }`, of a block or
    // of a switch's cases): the var is the function's, and its name is the block's already - a SyntaxError, tsc's TS2451
    // (#1904: both were taken)
    mlir::LogicalResult MLIRGenImpl::checkVarOverLexical(ArrayRef<Statement> statements)
    {
        llvm::StringSet<> lexicalNames;
        for (auto statement : statements)
        {
            if (statement == SyntaxKind::VariableStatement)
            {
                auto variableStatement = statement.as<VariableStatement>();
                auto list = variableStatement->declarationList;
                auto lexical = (list->flags & NodeFlags::BlockScoped) != NodeFlags::None
                               || (variableStatement->internalFlags & InternalFlags::HoistedLexical) == InternalFlags::HoistedLexical;
                for (auto declaration : list->declarations)
                {
                    if (lexical && declaration->name == SyntaxKind::Identifier)
                    {
                        lexicalNames.insert(MLIRHelper::getName(declaration->name));
                    }
                }
            }
            else if (statement == SyntaxKind::ClassDeclaration && statement.as<ClassDeclaration>()->name)
            {
                lexicalNames.insert(MLIRHelper::getName(statement.as<ClassDeclaration>()->name));
            }
        }

        if (lexicalNames.empty())
        {
            return mlir::success();
        }

        auto result = mlir::success();
        auto checkList = [&](VariableDeclarationList list) {
            if (!list || (list->flags & NodeFlags::BlockScoped) != NodeFlags::None || mlir::failed(result))
            {
                return;
            }

            for (auto declaration : list->declarations)
            {
                if (declaration->name == SyntaxKind::Identifier && lexicalNames.contains(MLIRHelper::getName(declaration->name)))
                {
                    emitError(loc(declaration)) << TSLANG_CODE(20874) << "'" << MLIRHelper::getName(declaration->name)
                                                << "' is declared by let, const or class in this block already: a var can't "
                                                << "declare it again";
                    result = mlir::failure();
                    return;
                }
            }
        };

        auto initializerOf = [&](Node node) {
            if (node == SyntaxKind::VariableDeclarationList)
            {
                checkList(node.as<VariableDeclarationList>());
            }
        };
        auto check = [&](Node node) {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::VariableStatement:
                if ((node->internalFlags & InternalFlags::HoistedLexical) != InternalFlags::HoistedLexical)
                {
                    checkList(node.as<VariableStatement>()->declarationList);
                }
                break;
            case SyntaxKind::ForStatement:
                initializerOf(node.as<ForStatement>()->initializer);
                break;
            case SyntaxKind::ForInStatement:
                initializerOf(node.as<ForInStatement>()->initializer);
                break;
            case SyntaxKind::ForOfStatement:
                initializerOf(node.as<ForOfStatement>()->initializer);
                break;
            default:
                break;
            }
        };

        // (one walk for the four of them, #2406)
        VisitorSkipFuncsAST inside(check);
        for (auto statement : statements)
        {
            // (a visitor walks what is inside the node it is given, not the node)
            check(statement);
            // (what a function, a class or a namespace declares is its own, #2407)
            if (statement != SyntaxKind::FunctionDeclaration && statement != SyntaxKind::ClassDeclaration
                && statement != SyntaxKind::ModuleDeclaration)
            {
                inside.visit(statement);
            }
        }

        return result;
    }

    // `{ const f = () => n; const n = 7; f(); }`: the function is made after the `n` it reads (it was "can't resolve name: n",
    // #2683). Making one does nothing else, so it can stand behind the declaration when nothing up to there names it. In
    // a function's own body the declaration is hoisted instead (declareFunctionVars)
    void MLIRGenImpl::moveClosuresAfterWhatTheyRead(NodeArray<Statement> &statements)
    {
        // (those that name each other are the block's functions: no order of them would do, #2687)
        forwardArrowsAsFunctions(statements, symbolTable.count(THIS_NAME) && symbolTable.lookup(THIS_NAME).first, true);
        noteLocalFunctions(statements);
        moveClosuresBehindWhatTheyRead(statements);
    }

    void MLIRGenImpl::moveClosuresBehindWhatTheyRead(NodeArray<Statement> &statements)
    {
        auto names = [](Node node, const std::string &name) {
            auto found = false;
            ts::visitPreorder(node, [&](Node inner) {
                found |= inner == SyntaxKind::Identifier && MLIRHelper::getName(inner.as<Identifier>()) == name;
                return !found;
            });
            return found;
        };

        // (from the last: a function that reads another one moves behind it after that one has moved)
        for (auto index = static_cast<int>(statements.size()) - 2; index >= 0; index--)
        {
            auto statement = statements[index];
            std::string made;
            if (statement == SyntaxKind::FunctionDeclaration && statement.as<FunctionDeclaration>()->name)
            {
                made = MLIRHelper::getName(statement.as<FunctionDeclaration>()->name);
            }
            else if (statement == SyntaxKind::VariableStatement)
            {
                auto list = statement.as<VariableStatement>()->declarationList;
                if ((list->flags & NodeFlags::BlockScoped) == NodeFlags::None || list->declarations.size() != 1)
                {
                    continue;
                }

                auto declaration = list->declarations.front();
                if (declaration->name != SyntaxKind::Identifier
                    || (declaration->initializer != SyntaxKind::ArrowFunction && declaration->initializer != SyntaxKind::FunctionExpression))
                {
                    continue;
                }

                made = MLIRHelper::getName(declaration->name);
            }
            else
            {
                continue;
            }

            auto last = index;
            for (auto later = index + 1; later < static_cast<int>(statements.size()); later++)
            {
                if (statements[later] != SyntaxKind::VariableStatement
                    || (statements[later].as<VariableStatement>()->declarationList->flags & NodeFlags::BlockScoped) == NodeFlags::None)
                {
                    continue;
                }

                for (auto declaration : statements[later].as<VariableStatement>()->declarationList->declarations)
                {
                    if (declaration->name == SyntaxKind::Identifier
                        && MLIRGenImpl::closureNames(statement, MLIRHelper::getName(declaration->name)))
                    {
                        last = later;
                    }
                }
            }

            auto used = false;
            for (auto between = index + 1; between <= last && !used; between++)
            {
                used = names(statements[between], made);
            }

            if (last > index && !used)
            {
                std::rotate(statements.begin() + index, statements.begin() + index + 1, statements.begin() + last + 1);
            }
        }
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ts::Block blockAST, const GenContext &genContext, int skipStatements)
    {
        if (skipStatements == 0 && Node(genContext.functionBody) != Node(blockAST))
        {
            moveClosuresAfterWhatTheyRead(blockAST->statements);
            if (compileOptions.memoryModel != MemoryModelOwn)
            {
                functionsReadAsValuesAsConsts(blockAST->statements);
            }
        }

        if (skipStatements == 0)
        {
            hoistNestedMixins(blockAST->statements);
        }

        if (mlir::failed(checkVarOverLexical(blockAST->statements)))
        {
            return mlir::failure();
        }

        // one field's copy of a `for...in` body (mlirGen(ForInStatement)): its arrow functions and the like are its
        // own, named for its key, which its first statement sets
        if ((blockAST->internalFlags & InternalFlags::ForInFieldCopy) == InternalFlags::ForInFieldCopy)
        {
            auto copyName = std::string(".k");
            auto keyStatement = blockAST->statements.front();
            Expression keyLiteral = undefined;
            if (keyStatement == SyntaxKind::VariableStatement)
            {
                keyLiteral = keyStatement.as<VariableStatement>()->declarationList->declarations.front()->initializer;
            }
            else if (keyStatement == SyntaxKind::ExpressionStatement)
            {
                keyLiteral = keyStatement.as<ExpressionStatement>()->expression.as<BinaryExpression>()->right;
            }

            if (keyLiteral == SyntaxKind::StringLiteral)
            {
                copyName += convertWideToUTF8(keyLiteral.as<ts::StringLiteral>()->text);
            }

            // (the block is made by the compiler; the source copied is its last statement)
            SourceCopyScope copyScope(*this, copyName, blockAST->statements.back(), true);

            blockAST->internalFlags &= ~InternalFlags::ForInFieldCopy;
            auto result = mlirGen(blockAST, genContext, skipStatements);
            blockAST->internalFlags |= InternalFlags::ForInFieldCopy;
            return result;
        }

        // A function declared in a block of the module's code reads the block's locals, which the pass over the
        // module's declarations does not know yet: marked, it is discovered where it is generated
        // (mlirGenFunctionPrototype's caller, isModuleDiscoveryExpression)
        if (!genContext.funcOp || genContext.funcOp == genContext.rootStatementsFuncOp)
        {
            for (auto statement : blockAST->statements)
            {
                // (and a class: its members read them too - `for (let i...) { class C { f = i; } }` read `i` across
                // the isolated region of its constructor, "'ts.Load' op using value defined outside the region")
                if (statement == SyntaxKind::FunctionDeclaration || statement == SyntaxKind::ClassDeclaration)
                {
                    statement->internalFlags |= InternalFlags::InModuleBlock;
                }
            }
        }

        // A class declared in a nested block of a function is that block's, as a `let` is: `{ class C {} }` with a
        // `C` outside it. In the function's namespace it was the function's - after the block `new C()` made the
        // block's, and two blocks declaring one name were "redefinition of symbol named 'C..instanceOf'". The
        // block gets a namespace of its own, inside the function's and named for its place in the source; what is
        // declared in it is found from the block, the function's and the module's after it as before. A block at the
        // module's or a namespace's top level is always a nested one (their bodies are no blocks), and the same.
        if ((currentNamespace->isFunctionNamespace ? genContext.parentBlockContext != nullptr : true)
            && (blockAST->internalFlags & InternalFlags::BlockNamespace) != InternalFlags::BlockNamespace
            && llvm::any_of(blockAST->statements, [](Statement statement) {
                   return statement == SyntaxKind::ClassDeclaration || statement == SyntaxKind::FunctionDeclaration ||
                          statement == SyntaxKind::TypeAliasDeclaration || statement == SyntaxKind::InterfaceDeclaration ||
                          statement == SyntaxKind::EnumDeclaration;
               }))
        {
            MLIRNamespaceGuard nsGuard(currentNamespace);
            registerNamespace(StringRef("b" + std::to_string(blockAST->pos)).copy(stringAllocator), true);

            blockAST->internalFlags |= InternalFlags::BlockNamespace;
            auto result = mlirGen(blockAST, genContext, skipStatements);
            blockAST->internalFlags &= ~InternalFlags::BlockNamespace;
            return result;
        }

        // A `using` here needs disposal on the unwind path too, and only a TryOp has a
        // landing pad to run that from - see mlirGenBlockWithUnwindCleanup and
        // blockDeclaresUsing. Most blocks qualify: a function's own body, an if/loop body, a
        // nested `{ }`, a hand-written try's own body, and - since the ToInvoke fix in
        // Win32ExceptionPass - one that contains a nested using-scope of its own, which used
        // to need a blockHasNestedUsing guard here.
        //
        // A `using` is not the only thing that needs the unwind path: on the Itanium path a
        // typed `catch` leaves behind a rethrow block for the clause that did not match, and
        // that is an exit the scope's owned locals have to be released before - see
        // blockHasTypedCatch. Same wrapping, same cleanup region, different reason to want it.
        //
        // So are a block's own locals, once the block sits inside a TryOp's body: the TryOp's
        // cleanup releases its body's scope and no other, so an exception out of a nested block
        // - `try { { let s = a + b; h(); } } catch {}` - left `s` behind. The wrap's cleanup
        // gives back the block's scope and the scopes between it and that body
        // (mlirGenReleaseOwnedOnUnwind). Outside any TryOp nothing would run it.
        //
        // A block that qualifies on neither count keeps the plain path below: no TryOp, no personality attribute.
        auto declaresUsing = blockDeclaresUsing(blockAST, skipStatements);
        auto rethrowNeedsCleanup = !compileOptions.isWindows && blockHasTypedCatch(blockAST, skipStatements);
        auto localsNeedCleanup = isInsideUnwindCleanupScope(genContext) && blockDeclaresLocals(blockAST, skipStatements);
        if (declaresUsing || rethrowNeedsCleanup || localsNeedCleanup)
        {
            return mlirGenBlockWithUnwindCleanup(blockAST, genContext, skipStatements);
        }

        auto location = loc(blockAST);

        SymbolTableScopeT varScope(symbolTable);
        // a narrowing made in the block (after an early exit) ends with it
        SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
        GenContext genContextUsing(genContext);
        genContextUsing.parentBlockContext = &genContext;

        // This block is the loop's own body scope exactly when the loop offered the marker to
        // the context it handed down. Take it, and clear the offer so a block nested further in
        // does not claim to be the loop as well - see GenContext::isLoopBodyScope.
        genContextUsing.isLoopBodyScope = genContext.isLoop;
        genContextUsing.loopBodyLabel = genContext.loopLabel;
        // a scope of its own, not the labelled statement's: see labelledContext in mlirGen(LabeledStatement)
        genContextUsing.labelledScopeLabel.clear();
        // nor the switch's, when this block is a case's
        genContextUsing.isSwitchScope = false;
        endSwitchHoisting(genContextUsing);
        genContextUsing.isUnwindCleanupScope = false;
        genContextUsing.isLoop = false;
        stopHoistingAtLoopBody(genContext, genContextUsing);

        DITableScopeT debugBlockScope(debugScope);
        if (compileOptions.generateDebugInfo && !blockAST->parent)
        {
            MLIRDebugInfoHelper mdi(builder, debugScope);
            mdi.setLexicalBlock(location);
        }

        auto usingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
        genContextUsing.usingVars = usingVars.get();

        auto ownedVars = std::make_unique<SmallVector<mlir::Value>>();
        genContextUsing.ownedVars = ownedVars.get();
        takeLoopBodyCells(genContext, genContextUsing);

        EXIT_IF_FAILED(mlirGenNoScopeVarsAndDisposable(blockAST, genContextUsing, skipStatements));

        // we need to call dispose for those which are in "using", and to give up the
        // references the block's own locals took
        // default value for genContext.cleanUpUsingVarsFlag = CurrentScope
        EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &genContextUsing));

        return mlir::success();
    }

    // The unwind-safe counterpart of mlirGen(Block): the same statements and the same
    // dispose-on-exit, but wrapped in a catch-less TryOp so an exception passing through
    // still runs the cleanup region before it keeps unwinding. Mirrors mlirGen(TryStatement)'s
    // own try-body/cleanup handling - a real `try { using x = ...; } finally {}` already goes
    // through that path and already disposes correctly on throw, which is what this reuses.
    // Catches and finally stay empty: TryOpLowering erases an empty catches region and wires
    // the cleanup block as a plain cleanup landing pad, so the exception is never caught here,
    // only cleaned up after.
    mlir::LogicalResult MLIRGenImpl::mlirGenBlockWithUnwindCleanup(ts::Block blockAST, const GenContext &genContext,
                                                                    int skipStatements)
    {
        auto location = loc(blockAST);

        DITableScopeT debugBlockScope(debugScope);
        if (compileOptions.generateDebugInfo && !blockAST->parent)
        {
            MLIRDebugInfoHelper mdi(builder, debugScope);
            mdi.setLexicalBlock(location);
        }

        // (none at module level: `try {} catch { let l } finally { let l }` there, as mlirGen(TryStatement) has it)
        if (genContext.funcOp)
        {
            mlir_ts::FuncOp funcOp = genContext.funcOp;
            funcOp.setPersonalityAttr(builder.getBoolAttr(true));
        }

        auto tryOp = builder.create<mlir_ts::TryOp>(location);

        GenContext tryGenContext(genContext);
        endSwitchHoisting(tryGenContext);
        tryGenContext.allocateScopeOwnedVarsOutsideOfOperation = true;
        tryGenContext.currentOperation = tryOp;
        // The copy stands for the scope it was made from, which may be a `try`'s finally guard (a
        // catch clause of a `try` with a `finally` is generated in it): a guard is told by its own
        // address, and the copy's would still name the original, which a walk from in here never
        // reaches - a `return` went past it and released the scopes around the `try` before its
        // finally had run, then the finally's copy for the `return` released them again.
        if (genContext.finallyGuardScope == &genContext)
        {
            tryGenContext.finallyGuardScope = &tryGenContext;
        }

        SmallVector<mlir::Type, 0> types;

        builder.createBlock(&tryOp.getBody(), {}, types);
        builder.createBlock(&tryOp.getCleanup(), {}, types);
        builder.createBlock(&tryOp.getCatches(), {}, types);
        builder.createBlock(&tryOp.getFinally(), {}, types);

        {
            builder.setInsertionPointToStart(&tryOp.getBody().front());

            SymbolTableScopeT varScope(symbolTable);
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
            GenContext tryBodyGenContext(tryGenContext);
            tryBodyGenContext.parentBlockContext = &tryGenContext;

            // as in mlirGen(Block): this is the block's own scope, so it is where a break or
            // continue walking outwards stops
            tryBodyGenContext.isLoopBodyScope = tryGenContext.isLoop;
            tryBodyGenContext.loopBodyLabel = tryGenContext.loopLabel;
            tryBodyGenContext.labelledScopeLabel.clear();
            tryBodyGenContext.isSwitchScope = false;
            tryBodyGenContext.isUnwindCleanupScope = true;
            tryBodyGenContext.unwindCleanupOp = tryOp;
            tryBodyGenContext.isLoop = false;

            auto usingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
            tryBodyGenContext.usingVars = usingVars.get();

            auto ownedVars = std::make_unique<SmallVector<mlir::Value>>();
            tryBodyGenContext.ownedVars = ownedVars.get();
            takeLoopBodyCells(tryGenContext, tryBodyGenContext);

            EXIT_IF_FAILED(mlirGenNoScopeVarsAndDisposable(blockAST, tryBodyGenContext, skipStatements));

            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScopeKeepAfterUse, {}, &tryBodyGenContext));

            builder.create<mlir_ts::ResultOp>(location);

            // cleanup: everything the body's scope owes, reached only from the unwind edge. The
            // storage it names was hoisted out in front of the TryOp, so it dominates here as
            // well as in the body.
            builder.setInsertionPointToStart(&tryOp.getCleanup().front());
            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &tryBodyGenContext));
            // and, with no catch here, what the scopes around it owe
            mlirGenReleaseOwnedOnUnwind(location, tryBodyGenContext.parentBlockContext);

            builder.create<mlir_ts::ResultOp>(location);
        }

        // no catch clause
        builder.setInsertionPointToStart(&tryOp.getCatches().front());
        builder.create<mlir_ts::ResultOp>(location);

        // no finally block
        builder.setInsertionPointToStart(&tryOp.getFinally().front());
        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointAfter(tryOp);

        return mlir::success();
    }

    static bool statementAlwaysExits(Statement statement);

    static void pushChildren(Node node, llvm::SmallVectorImpl<Node> &work);

    // a `break` out of the loop `body` is of: its own, or one that names `label`
    static bool breaksOutOf(Node body, StringRef label, bool isLoop = true)
    {
        llvm::SmallVector<std::pair<Node, bool>> work{{body, !isLoop}};
        while (!work.empty())
        {
            auto [node, inInner] = work.pop_back_val();
            if (!node)
            {
                continue;
            }

            if (node == SyntaxKind::BreakStatement)
            {
                auto breakLabel = node.as<BreakStatement>()->label;
                if (breakLabel ? MLIRHelper::getName(breakLabel) == label : !inInner)
                {
                    return true;
                }

                continue;
            }

            auto inner = inInner || node == SyntaxKind::SwitchStatement || node == SyntaxKind::WhileStatement
                         || node == SyntaxKind::DoStatement || node == SyntaxKind::ForStatement || node == SyntaxKind::ForInStatement
                         || node == SyntaxKind::ForOfStatement;
            llvm::SmallVector<Node> children;
            pushChildren(node, children);
            for (auto child : children)
            {
                work.push_back({child, inner});
            }
        }

        return false;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(Statement statementAST, const GenContext &genContext)
    {
        // what the compiler makes for this statement is reported where the statement is; a
        // statement it made itself keeps the anchor of the one it was made for
        MLIRLocationGuard anchorGuard(generatedNodesAnchor);
        if (!statementAST->isTextRangeEmpty())
        {
            generatedNodesAnchor = locWithoutScope(statementAST);
        }

        auto kind = (SyntaxKind)statementAST;

        // what a statement with a scope of its own declares ends with it, for the pass over the module's declarations too
        // (shadowedInDiscovery)
        auto endsScope = genContext.moduleDiscovery && !genContext.funcOp
            && (kind == SyntaxKind::Block || kind == SyntaxKind::ForStatement || kind == SyntaxKind::ForInStatement
                || kind == SyntaxKind::ForOfStatement || kind == SyntaxKind::SwitchStatement || kind == SyntaxKind::TryStatement
                || kind == SyntaxKind::IfStatement || kind == SyntaxKind::WhileStatement || kind == SyntaxKind::DoStatement
                || kind == SyntaxKind::LabeledStatement);
        MLIRValueGuard<int> discoveryScopesGuard(discoveryScopes);
        discoveryScopes += endsScope ? 1 : 0;
        auto shadowedBefore = shadowedInDiscovery.size();
        auto restoreShadowed = llvm::make_scope_exit([&]() {
            while (endsScope && shadowedInDiscovery.size() > shadowedBefore)
            {
                auto &shadowed = shadowedInDiscovery.back();
                if (shadowed.variable)
                {
                    shadowed.globals->insert_or_assign(shadowed.name, shadowed.variable);
                }
                else
                {
                    blockLocalsInDiscovery.push_back({shadowed.globals, shadowed.name, shadowed.variable});
                }

                shadowedInDiscovery.pop_back();
            }

            // (a function of the file of the name, `const h = () => 1`, is no variable: known by its name again, whichever of
            // the two comes first)
            if (genContext.moduleDiscovery && !genContext.funcOp && discoveryScopes - (endsScope ? 1 : 0) == 0)
            {
                llvm::erase_if(blockLocalsInDiscovery, [&](ShadowedVariable &local) {
                    // (`.u.<name>`: one named as a function of the default library)
                    auto isFunction = [&](StringRef name) { return getFunctionMap().count(name) || getGenericFunctionMap().count(name); };
                    if (local.globals != &getGlobalsMap() || !(isFunction(local.name) || isFunction((".u." + local.name))))
                    {
                        return false;
                    }

                    if (auto found = local.globals->find(local.name); found != local.globals->end() && found->getValue()->getModuleBlockLocal())
                    {
                        local.globals->erase(found);
                    }

                    return true;
                });
            }
        });

        // a statement that runs is where a debugger stops; a declaration or a block is not (the
        // statements in it are)
        switch (kind)
        {
        case SyntaxKind::ExpressionStatement:
        case SyntaxKind::VariableStatement:
        case SyntaxKind::IfStatement:
        case SyntaxKind::ReturnStatement:
        case SyntaxKind::DoStatement:
        case SyntaxKind::WhileStatement:
        case SyntaxKind::ForStatement:
        case SyntaxKind::ForInStatement:
        case SyntaxKind::ForOfStatement:
        case SyntaxKind::ContinueStatement:
        case SyntaxKind::BreakStatement:
        case SyntaxKind::SwitchStatement:
        case SyntaxKind::ThrowStatement:
        case SyntaxKind::TryStatement:
        case SyntaxKind::DebuggerStatement:
            recordDebugStatement(statementAST);
            break;
        default:
            break;
        }

        if (kind == SyntaxKind::FunctionDeclaration)
        {
            return mlirGen(statementAST.as<FunctionDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::ExpressionStatement)
        {
            return mlirGen(statementAST.as<ExpressionStatement>(), genContext);
        }
        else if (kind == SyntaxKind::VariableStatement)
        {
            return mlirGen(statementAST.as<VariableStatement>(), genContext);
        }
        else if (kind == SyntaxKind::IfStatement)
        {
            return mlirGen(statementAST.as<IfStatement>(), genContext);
        }
        else if (kind == SyntaxKind::ReturnStatement)
        {
            return mlirGen(statementAST.as<ReturnStatement>(), genContext);
        }
        else if (kind == SyntaxKind::LabeledStatement)
        {
            EXIT_IF_FAILED(mlirGen(statementAST.as<LabeledStatement>(), genContext))
            auto labelled = statementAST.as<LabeledStatement>()->statement;
            while (labelled == SyntaxKind::LabeledStatement)
            {
                labelled = labelled.as<LabeledStatement>()->statement;
            }

            // (these see to what they write, and narrow what follows them)
            if (labelled != SyntaxKind::WhileStatement && labelled != SyntaxKind::DoStatement && labelled != SyntaxKind::ForStatement)
            {
                widenWrittenNames(loc(statementAST), {Node(statementAST)}, genContext);
            }

            return mlir::success();
        }
        else if (kind == SyntaxKind::DoStatement)
        {
            return mlirGen(statementAST.as<DoStatement>(), genContext);
        }
        else if (kind == SyntaxKind::WhileStatement)
        {
            return mlirGen(statementAST.as<WhileStatement>(), genContext);
        }
        else if (kind == SyntaxKind::ForStatement)
        {
            return mlirGen(statementAST.as<ForStatement>(), genContext);
        }
        else if (kind == SyntaxKind::ForInStatement)
        {
            EXIT_IF_FAILED(mlirGen(statementAST.as<ForInStatement>(), genContext))
            widenWrittenNames(loc(statementAST), {Node(statementAST)}, genContext);
            return mlir::success();
        }
        else if (kind == SyntaxKind::ForOfStatement)
        {
            EXIT_IF_FAILED(mlirGen(statementAST.as<ForOfStatement>(), genContext))
            widenWrittenNames(loc(statementAST), {Node(statementAST)}, genContext);
            return mlir::success();
        }
        else if (kind == SyntaxKind::ContinueStatement)
        {
            return mlirGen(statementAST.as<ContinueStatement>(), genContext);
        }
        else if (kind == SyntaxKind::BreakStatement)
        {
            return mlirGen(statementAST.as<BreakStatement>(), genContext);
        }
        else if (kind == SyntaxKind::SwitchStatement)
        {
            EXIT_IF_FAILED(mlirGen(statementAST.as<SwitchStatement>(), genContext))
            widenWrittenNames(loc(statementAST), {Node(statementAST)}, genContext);
            return mlir::success();
        }
        else if (kind == SyntaxKind::ThrowStatement)
        {
            return mlirGen(statementAST.as<ThrowStatement>(), genContext);
        }
        else if (kind == SyntaxKind::TryStatement)
        {
            auto end = writtenByBlock(statementAST, genContext);
            MLIRValueGuard<EndOfBlock *> endGuard(endOfBlock);
            endOfBlock = &end;
            EXIT_IF_FAILED(mlirGen(statementAST.as<TryStatement>(), genContext))
            if (!statementAlwaysExits(statementAST))
            {
                narrowAfter(statementAST, genContext);
            }

            widenWrittenNames(loc(statementAST), {Node(statementAST)}, genContext);
            if (!statementAlwaysExits(statementAST))
            {
                narrowToEndOfBlock(loc(statementAST), end, genContext);
            }

            return mlir::success();
        }
        else if (kind == SyntaxKind::TypeAliasDeclaration)
        {
            // declaration
            return mlirGen(statementAST.as<TypeAliasDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::Block)
        {
            auto end = writtenByBlock(statementAST, genContext);
            MLIRValueGuard<EndOfBlock *> endGuard(endOfBlock);
            endOfBlock = &end;
            EXIT_IF_FAILED(mlirGen(statementAST.as<ts::Block>(), genContext))
            if (!statementAlwaysExits(statementAST))
            {
                narrowAfter(statementAST, genContext);
                widenWrittenNames(loc(statementAST), {Node(statementAST)}, genContext);
                narrowToEndOfBlock(loc(statementAST), end, genContext);
            }

            return mlir::success();
        }
        else if (kind == SyntaxKind::EnumDeclaration)
        {
            // declaration
            return mlirGen(statementAST.as<EnumDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::ClassDeclaration)
        {
            // declaration
            return mlirGen(statementAST.as<ClassDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::InterfaceDeclaration) 
        {
            // declaration
            return mlirGen(statementAST.as<InterfaceDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::ImportEqualsDeclaration)
        {
            // declaration
            return mlirGen(statementAST.as<ImportEqualsDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::ImportDeclaration)
        {
            // declaration
            return mlirGen(statementAST.as<ImportDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::ModuleDeclaration)
        {
            return mlirGen(statementAST.as<ModuleDeclaration>(), genContext);
        }
        else if (kind == SyntaxKind::DebuggerStatement)
        {
            return mlirGen(statementAST.as<DebuggerStatement>(), genContext);
        }
        else if (kind == SyntaxKind::EmptyStatement ||
                 kind == SyntaxKind::Unknown /*TODO: temp solution to treat null statements as empty*/)
        {
            return mlir::success();
        }
        else if (kind == SyntaxKind::NamespaceExportDeclaration)
        {
            // `export as namespace X`: the name a UMD module has as a script global; no code
            return mlir::success();
        }
        else if (kind == SyntaxKind::ExportDeclaration)
        {
            auto exportDeclarationAST = statementAST.as<ExportDeclaration>();
            auto exportClause = exportDeclarationAST->exportClause;
            // `export {}` only marks the file as a module; no code
            if (!exportDeclarationAST->moduleSpecifier && exportClause && exportClause == SyntaxKind::NamedExports
                && exportClause.as<NamedExports>()->elements.size() == 0)
            {
                return mlir::success();
            }

            return mlirGenExportDeclaration(exportDeclarationAST, genContext);
        }
        else if (kind == SyntaxKind::ExportAssignment)
        {
            // `export = X` in a `declare module "m" { ... }`: what an ambient module gives `import x = require("m")`;
            // the declarations it names are generated where they are (a file's own is lowered, lowerDefaultExports)
            if (statementAST.as<ExportAssignment>()->isExportEquals && (statementAST->flags & NodeFlags::Ambient) == NodeFlags::Ambient)
            {
                return mlir::success();
            }

            // a file's own `export default <expression>` is an exported constant by now (lowerDefaultExports);
            // one in a `declare module "m" { ... }` is not
            emitError(loc(statementAST)) << TSLANG_CODE(20704) << (statementAST.as<ExportAssignment>()->isExportEquals
                ? "'export =' is not supported"
                : "'export default <expression>' is not supported here: only at a file's top level");
            return mlir::failure();
        }

        if (kind == SyntaxKind::WithStatement)
        {
            return mlirGenWithStatement(statementAST.as<WithStatement>(), genContext);
        }

        emitError(loc(statementAST)) << TSLANG_CODE(20705) << "this kind of statement is not supported";
        return mlir::failure();
    }

    // `with (obj) body`: the body is generated with names that are properties of obj's static type read
    // as those properties of a local holding obj (WithScope, mlirGenWithScopeName). Which properties
    // there are is known from the type only: an `any`, or a type with no fields known here, can't be
    // used.
    mlir::LogicalResult MLIRGenImpl::mlirGenWithStatement(WithStatement withStatementAST, const GenContext &genContext)
    {
        auto location = loc(withStatementAST);

        auto objectType = evaluate(withStatementAST->expression, genContext);
        if (!objectType)
        {
            return mlir::failure();
        }

        if (auto refType = dyn_cast<mlir_ts::RefType>(objectType))
        {
            objectType = refType.getElementType();
        }

        objectType = mth.wideStorageType(mth.stripLiteralType(objectType));
        if (!isa<mlir_ts::ClassType>(objectType) && !isa<mlir_ts::InterfaceType>(objectType)
            && !isa<mlir_ts::TupleType>(objectType) && !isa<mlir_ts::ConstTupleType>(objectType)
            && !isa<mlir_ts::ObjectType>(objectType))
        {
            emitError(loc(withStatementAST->expression)) << TSLANG_CODE(20706)
                << "'with' over a value of type '" << to_print(objectType)
                << "' is not supported: which names in it are its properties is known from its type only; give it a "
                   "class, an interface or an object type";
            return mlir::failure();
        }

        // `with (o)`: the names are o's properties. Of another expression, `const .withN = <obj>;` first - in
        // a block of their own, so the local goes when the body ends. (A local of an object literal's type
        // would be a copy of it, so a name is used as it is.)
        NodeFactory nf(NodeFactoryFlags::None);
        std::string objectName;
        NodeArray<Statement> statements;
        if (withStatementAST->expression == SyntaxKind::Identifier)
        {
            objectName = MLIRHelper::getName(withStatementAST->expression.as<Identifier>());
        }
        else
        {
            objectName = std::string(".with") + std::to_string(withStatementAST->pos);
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(nf.createVariableDeclaration(nf.createIdentifier(stows(objectName)), undefined, undefined,
                                                                withStatementAST->expression));
            statements.push_back(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(declarations, NodeFlags::Const)));
        }

        statements.push_back(withStatementAST->statement);
        auto block = nf.createBlock(statements, true);
        block->pos = withStatementAST->pos;
        block->_end = withStatementAST->_end;

        auto withScope = std::make_shared<WithScope>();
        withScope->objectName = objectName;
        withScope->objectType = objectType;
        withScope->bodyPos = withStatementAST->statement->pos;
        withScope->bodyEnd = withStatementAST->statement->_end;
        withScope->funcProto = genContext.funcProto.get();
        withScope->sourceFile = sourceFile.operator->();
        withScope->outer = genContext.withScope;

        GenContext withGenContext(genContext);
        withGenContext.withScope = withScope;
        return mlirGen(block, withGenContext);
    }

    bool MLIRGenImpl::withScopeHasProperty(mlir::Type objectType, StringRef name)
    {
        auto nameAttr = MLIRHelper::TupleFieldName(name, builder.getContext());
        if (mth.getFieldTypeByFieldName(objectType, nameAttr))
        {
            return true;
        }

        if (auto classType = dyn_cast<mlir_ts::ClassType>(objectType))
        {
            for (auto classInfo = getClassInfoByFullName(classType.getName().getValue()); classInfo;
                 classInfo = classInfo->baseClasses.empty() ? ClassInfo::TypePtr() : classInfo->baseClasses.front())
            {
                if (classInfo->getAccessorIndex(name) >= 0)
                {
                    return true;
                }
            }
        }

        return false;
    }

    // a name in the body of a `with` (WithScope): the property of the object of the innermost `with` that
    // has one, unless the name is of a variable declared in the body (a parameter of a function in it too)
    // that is in scope here
    ValueOrLogicalResult MLIRGenImpl::mlirGenWithScopeName(Identifier identifier, const GenContext &genContext)
    {
        auto name = MLIRHelper::getName(identifier);
        auto variable = symbolTable.lookup(name).second;
        for (auto withScope = genContext.withScope; withScope; withScope = withScope->outer)
        {
            if (withScope->sourceFile != sourceFile.operator->() || identifier->pos < withScope->bodyPos
                || identifier->_end > withScope->bodyEnd)
            {
                continue;
            }

            if (variable && withScope->declaredVars.contains(variable.get()))
            {
                return mlir::Value();
            }

            if (!withScopeHasProperty(withScope->objectType, name))
            {
                continue;
            }

            NodeFactory nf(NodeFactoryFlags::None);
            auto objectIdentifier = nf.createIdentifier(stows(withScope->objectName));
            auto propertyName = nf.createIdentifier(stows(name));
            propertyName->pos = identifier->pos;
            propertyName->_end = identifier->_end;
            auto propertyAccess = nf.createPropertyAccessExpression(objectIdentifier, propertyName);
            propertyAccess->pos = identifier->pos;
            propertyAccess->_end = identifier->_end;
            return mlirGen(propertyAccess, genContext);
        }

        return mlir::Value();
    }

    // `assert(param !== undefined)` of `declare function assert(value: any): asserts value`: the rest of the scope runs
    // only where the argument held, as a branch of `if (param !== undefined)` does; `assertIsString(x)` of `asserts x is
    // string` narrows x to string. Neither narrowed at all (`param` stayed `number | null | undefined`)
    void MLIRGenImpl::narrowByAssertionCall(Expression expression, mlir::Value result, const GenContext &genContext)
    {
        auto predicateType = result ? dyn_cast<mlir_ts::TypePredicateType>(result.getType()) : mlir_ts::TypePredicateType();
        while (expression == SyntaxKind::ParenthesizedExpression)
        {
            expression = expression.as<ParenthesizedExpression>()->expression;
        }

        if (!predicateType || !predicateType.getAsserts() || expression != SyntaxKind::CallExpression)
        {
            return;
        }

        auto callExpression = expression.as<CallExpression>();
        auto index = predicateType.getParameterIndex();
        if (index < 0 || static_cast<size_t>(index) >= callExpression->arguments.size())
        {
            return;
        }

        auto argument = callExpression->arguments[index];
        auto assertedType = predicateType.getElementType();
        // (`asserts value` has no type: it is `unknown` here)
        if (!assertedType || isa<mlir::NoneType, mlir_ts::BooleanType, mlir_ts::UnknownType, mlir_ts::AnyType>(assertedType))
        {
            // `asserts value`: the argument held, as a condition does (its value: true from here on)
            auto held = builder.create<mlir_ts::ConstantOp>(loc(argument), getBooleanType(), builder.getBoolAttr(true));
            checkSafeCast(argument, held, nullptr, genContext);
            return;
        }

        // `asserts x is T`: the argument is a place to narrow, not a test (an expression given - `isT(a === b)` - narrows
        // nothing: addSafeCastStatement of a comparison did not return)
        auto place = argument;
        while (place == SyntaxKind::ParenthesizedExpression)
        {
            place = place.as<ParenthesizedExpression>()->expression;
        }

        if (place == SyntaxKind::Identifier || place == SyntaxKind::PropertyAccessExpression || place == SyntaxKind::ThisKeyword)
        {
            addSafeCastStatement(place, assertedType, false, nullptr, genContext);
        }
    }

    // `t += yield v;` is `{ const l = t; const y = yield v; t = l + y; }` and `f(a, yield v);` is `{ const y = yield v; f(a, y); }`
    // where all before the yield is constants and names of functions: what an expression computed before the yield does not
    // outlive it, and a variable does (#2336)
    Statement MLIRGenImpl::separatedYield(ExpressionStatement expressionStatementAST)
    {
        auto expression = stripParentheses(expressionStatementAST->expression);
        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node, Node at) {
            node->pos = at->pos;
            node->_end = at->_end;
            return node;
        };
        NodeArray<Statement> statements;
        auto isYield = [&](Expression operand) { return stripParentheses(operand) == SyntaxKind::YieldExpression; };
        auto keep = [&](StringRef name, Expression value) -> Expression {
            auto hiddenName = stows((name + std::to_string((int)value->pos)).str());
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(placed(nf.createVariableDeclaration(nf.createIdentifier(hiddenName), undefined, undefined, value), value));
            statements.push_back(placed(
                nf.createVariableStatement(undefined, placed(nf.createVariableDeclarationList(declarations, NodeFlags::Const), value)), value));
            return placed(nf.createIdentifier(hiddenName), value);
        };
        // `t`, `this.t`, `a.b.c`: nothing is called to find it twice
        std::function<bool(Expression)> isPlace = [&](Expression place) {
            return place == SyntaxKind::Identifier || place == SyntaxKind::ThisKeyword
                   || (place == SyntaxKind::PropertyAccessExpression && isPlace(place.as<PropertyAccessExpression>()->expression));
        };

        Expression made;
        if (expression == SyntaxKind::BinaryExpression)
        {
            auto binary = expression.as<BinaryExpression>();
            auto opCode = (SyntaxKind)binary->operatorToken;
            if (opCode < SyntaxKind::PlusEqualsToken || opCode > SyntaxKind::CaretEqualsToken
                || opCode == SyntaxKind::BarBarEqualsToken || opCode == SyntaxKind::AmpersandAmpersandEqualsToken
                || opCode == SyntaxKind::QuestionQuestionEqualsToken || !isPlace(binary->left) || !isYield(binary->right)
                || !MLIRLogicHelper::isNeededToSaveData(opCode))
            {
                return Statement();
            }

            auto left = keep(".yield_left", binary->left);
            auto right = keep(".yield_value", binary->right);
            made = placed(nf.createBinaryExpression(binary->left, nf.createToken(SyntaxKind::EqualsToken),
                                                    placed(nf.createBinaryExpression(left, nf.createToken(opCode), right), expression)),
                          expression);
        }
        else if (expression == SyntaxKind::CallExpression)
        {
            auto call = expression.as<CallExpression>();
            if (!isPlace(call->expression))
            {
                return Statement();
            }

            NodeArray<Expression> arguments;
            auto separated = false;
            for (auto argument : call->arguments)
            {
                if (!separated && isYield(argument))
                {
                    separated = true;
                    arguments.push_back(keep(".yield_value", argument));
                    continue;
                }

                auto before = stripParentheses(argument);
                if (!separated && before != SyntaxKind::StringLiteral && before != SyntaxKind::NumericLiteral
                    && before != SyntaxKind::TrueKeyword && before != SyntaxKind::FalseKeyword)
                {
                    return Statement();
                }

                arguments.push_back(argument);
            }

            if (!separated)
            {
                return Statement();
            }

            made = placed(nf.createCallExpression(call->expression, call->typeArguments, arguments), expression);
        }
        else
        {
            return Statement();
        }

        statements.push_back(placed(nf.createExpressionStatement(made), expressionStatementAST));
        return placed(nf.createBlock(statements, false), expressionStatementAST).template as<Statement>();
    }

    // `s = s ? s + "," + x : x` of a text `s`, its value not used, is `if (s) s = s + "," + x; else s = x;`: the append is a
    // write of its own, which makes the text longer in place, where the value of a condition was a new text each time (#2708).
    // Null where it is not that.
    Statement MLIRGenImpl::textAssignedByCondition(Expression expression, const GenContext &genContext)
    {
        if (expression != SyntaxKind::BinaryExpression
            || (SyntaxKind)expression.as<BinaryExpression>()->operatorToken != SyntaxKind::EqualsToken)
        {
            return {};
        }

        auto assignment = expression.as<BinaryExpression>();
        auto target = assignment->left;
        auto isPlace = target == SyntaxKind::Identifier;
        if (target == SyntaxKind::PropertyAccessExpression)
        {
            auto object = target.as<PropertyAccessExpression>()->expression;
            isPlace = object == SyntaxKind::ThisKeyword || object == SyntaxKind::Identifier;
        }

        auto value = stripParentheses(assignment->right);
        auto nodes = 0u;
        if (!isPlace || (value != SyntaxKind::ConditionalExpression && value != SyntaxKind::BinaryExpression)
            || !isPlainShort(value, nodes, 200))
        {
            return {};
        }

        if (value == SyntaxKind::BinaryExpression)
        {
            if ((SyntaxKind)value.as<BinaryExpression>()->operatorToken == SyntaxKind::PlusToken)
            {
                value = plusOverCondition(value.as<BinaryExpression>(), genContext);
            }

            if (!value || value != SyntaxKind::ConditionalExpression)
            {
                return {};
            }
        }

        auto condition = value.as<ConditionalExpression>();
        auto grows = [&](Expression branch) {
            auto text = textAddedTo(branch);
            return text && isSamePlaceExpression(text, target);
        };
        if (!grows(condition->whenTrue) && !grows(condition->whenFalse))
        {
            return {};
        }

        // a text by its declaration: a `string | null` that is one here is given its other values too, and what it is known
        // to be after the write is not told by an `if`
        auto isText = false;
        evaluate(target, [&](mlir::Value place) {
            auto load = place.getDefiningOp<mlir_ts::LoadOp>();
            isText = load && isa<mlir_ts::StringType>(load.getType());
        }, genContext);
        if (!isText)
        {
            return {};
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = expression->pos;
            node->_end = expression->_end;
            return node;
        };
        auto write = [&](Expression branch) {
            return placed(nf.createExpressionStatement(
                placed(nf.createBinaryExpression(target, nf.createToken(SyntaxKind::EqualsToken), branch)))).template as<Statement>();
        };
        return placed(nf.createIfStatement(condition->condition, write(condition->whenTrue), write(condition->whenFalse))).as<Statement>();
    }

    // Under -mm=own, a step to what the target's object holds, its value not used: `h = h ? h.next : null`, `h = h?.next`,
    // `h = h?.next ?? null` and `h = h && h.next` are `if (h) h = h.next; else h = null;`. The step is a write of its own, which
    // moves the field out of the object it frees; a value merged from the ways into it is a borrow, which is not stored
    // (#2866). Null where it is not that.
    Statement MLIRGenImpl::stepAssignedByCondition(Expression expression, const GenContext &genContext)
    {
        if (compileOptions.memoryModel != MemoryModelOwn || expression != SyntaxKind::BinaryExpression
            || (SyntaxKind)expression.as<BinaryExpression>()->operatorToken != SyntaxKind::EqualsToken)
        {
            return {};
        }

        auto assignment = expression.as<BinaryExpression>();
        auto target = assignment->left;
        auto isPlace = target == SyntaxKind::Identifier;
        if (target == SyntaxKind::PropertyAccessExpression)
        {
            auto object = target.as<PropertyAccessExpression>()->expression;
            isPlace = object == SyntaxKind::ThisKeyword || object == SyntaxKind::Identifier;
        }

        auto nodes = 0u;
        auto value = stripParentheses(assignment->right);
        if (!isPlace || !isPlainShort(value, nodes, 50))
        {
            return {};
        }

        NodeFactory nf(NodeFactoryFlags::None);
        auto placed = [&](auto node) {
            node->pos = expression->pos;
            node->_end = expression->_end;
            return node;
        };
        // `h.next` of the target `h`, or `h?.next` where `optional`
        auto isStep = [&](Expression step, bool optional) {
            step = stripParentheses(step);
            if (step != SyntaxKind::PropertyAccessExpression)
            {
                return false;
            }

            auto access = step.as<PropertyAccessExpression>();
            return static_cast<bool>(access->questionDotToken) == optional && access->name == SyntaxKind::Identifier &&
                   isSamePlaceExpression(access->expression, target);
        };
        auto plainStep = [&](Expression step) -> Expression {
            auto access = stripParentheses(step).as<PropertyAccessExpression>();
            return placed(nf.createPropertyAccessExpression(target, access->name));
        };

        Expression condition, whenTrue, whenFalse;
        if (value == SyntaxKind::ConditionalExpression)
        {
            auto conditional = value.as<ConditionalExpression>();
            if (!isStep(conditional->whenTrue, false) && !isStep(conditional->whenFalse, false))
            {
                return {};
            }

            // (a call there may give the target's object, or the target, another value)
            auto calls = false;
            VisitorAST visitor([&](Node node) {
                calls |= node == SyntaxKind::CallExpression || node == SyntaxKind::NewExpression;
            });
            visitor.visit(conditional->condition);
            if (calls)
            {
                return {};
            }

            condition = conditional->condition;
            whenTrue = conditional->whenTrue;
            whenFalse = conditional->whenFalse;
        }
        else if (isStep(value, true))
        {
            condition = target;
            whenTrue = plainStep(value);
            whenFalse = placed(nf.createIdentifier(S(UNDEFINED_NAME)));
        }
        else if (value == SyntaxKind::BinaryExpression)
        {
            auto binary = value.as<BinaryExpression>();
            auto operatorToken = (SyntaxKind)binary->operatorToken;
            if (operatorToken == SyntaxKind::QuestionQuestionToken && isStep(binary->left, true)
                && stripParentheses(binary->right) == SyntaxKind::NullKeyword)
            {
                condition = target;
                whenTrue = plainStep(binary->left);
                whenFalse = binary->right;
            }
            else if (operatorToken == SyntaxKind::AmpersandAmpersandToken && isSamePlaceExpression(binary->left, target)
                     && isStep(binary->right, false))
            {
                condition = target;
                whenTrue = binary->right;
            }
        }

        if (!condition)
        {
            return {};
        }

        // a place, no getter's result, of an object, null or undefined; and a step that is undefined is no `null` of `??`
        auto isObject = [&](mlir::Value read) {
            auto load = read.getDefiningOp<mlir_ts::LoadOp>();
            return load && isa<mlir_ts::RefType>(load.getReference().getType());
        };
        auto isObjectPlace = false;
        evaluate(target, [&](mlir::Value place) {
            auto type = isObject(place) ? mth.stripOptionalType(place.getType()) : mlir::Type();
            auto unionType = dyn_cast_or_null<mlir_ts::UnionType>(type);
            auto isOneObject = [](mlir::Type each) { return isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ObjectType>(each); };
            isObjectPlace = type && (unionType ? llvm::count_if(unionType.getTypes(), isOneObject) == 1 : isOneObject(type));
        }, genContext);
        if (!isObjectPlace)
        {
            return {};
        }

        if (value == SyntaxKind::BinaryExpression && (SyntaxKind)value.as<BinaryExpression>()->operatorToken == SyntaxKind::QuestionQuestionToken)
        {
            auto mayBeUndefined = true;
            evaluate(whenTrue, [&](mlir::Value step) { mayBeUndefined = isa<mlir_ts::OptionalType>(step.getType()); }, genContext);
            if (mayBeUndefined)
            {
                return {};
            }
        }

        auto write = [&](Expression branch) {
            return placed(nf.createExpressionStatement(
                placed(nf.createBinaryExpression(target, nf.createToken(SyntaxKind::EqualsToken), branch)))).template as<Statement>();
        };
        return placed(nf.createIfStatement(condition, write(whenTrue), whenFalse ? write(whenFalse) : Statement(undefined))).as<Statement>();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ExpressionStatement expressionStatementAST, const GenContext &genContext)
    {
        if (auto separated = separatedYield(expressionStatementAST))
        {
            return mlirGen(separated, genContext);
        }

        // `yield x;` and `v = yield x;`
        SupportedYieldScope supportedYieldScope(*this);
        auto expression = expressionStatementAST->expression;
        supportedYieldScope.mark(expression, false);
        while (expression == SyntaxKind::ParenthesizedExpression)
        {
            expression = expression.as<ParenthesizedExpression>()->expression;
        }

        const void *discarded = nullptr;
        if (expression == SyntaxKind::BinaryExpression)
        {
            auto binaryExpression = expression.as<BinaryExpression>();

            // `cb && cb(x);`, `ok || report();`: `if (cb) cb(x);`, `if (!ok) report();`. No value is made of the two sides,
            // where the call may give none (#2888)
            auto isAnd = binaryExpression->operatorToken == SyntaxKind::AmpersandAmpersandToken;
            if (isAnd || binaryExpression->operatorToken == SyntaxKind::BarBarToken)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto placed = [](auto node, Node at) {
                    node->pos = at->pos;
                    node->_end = at->_end;
                    return node;
                };
                auto left = binaryExpression->left;
                auto condition = isAnd ? left
                                       : placed(nf.createPrefixUnaryExpression(
                                                    nf.createToken(SyntaxKind::ExclamationToken),
                                                    placed(nf.createParenthesizedExpression(left), left)), left).as<Expression>();
                auto right = placed(nf.createExpressionStatement(binaryExpression->right), binaryExpression->right);
                return mlirGen(placed(nf.createIfStatement(condition, right.as<Statement>(), undefined), expression).as<Statement>(), genContext);
            }

            if (binaryExpression->operatorToken == SyntaxKind::EqualsToken
                && binaryExpression->left == SyntaxKind::Identifier)
            {
                supportedYieldScope.mark(binaryExpression->right, true);
            }

            if (binaryExpression->operatorToken == SyntaxKind::EqualsToken
                && binaryExpression->left == SyntaxKind::ArrayLiteralExpression)
            {
                discarded = expression.operator->();
                discardedAssignments.insert(discarded);
            }
        }

        if (auto written = textAssignedByCondition(expression, genContext))
        {
            return mlirGen(written, genContext);
        }

        if (auto step = stepAssignedByCondition(expression, genContext))
        {
            return mlirGen(step, genContext);
        }

        MLIRValueGuard<bool> calledNeverGuard(calledNever, false);
        auto result = mlirGen(expressionStatementAST->expression, genContext);
        if (discarded)
        {
            discardedAssignments.erase(discarded);
        }

        EXIT_IF_FAILED(result)

        if (expression == SyntaxKind::CallExpression && calledNever)
        {
            neverCalls.insert(static_cast<const void *>(Node(expressionStatementAST).operator->()));
        }

        narrowByAssertionCall(expression, result.value, genContext);

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(VariableStatement variableStatementAST, const GenContext &genContext)
    {
        if (MLIRHelper::hasDecorator(variableStatementAST, WEAK_DECORATOR))
        {
            return refuseWeakDecorator(variableStatementAST);
        }

        cutCodeBefore(variableStatementAST, genContext);

        // `const v = yield x;`
        SupportedYieldScope supportedYieldScope(*this);
        for (auto declaration : variableStatementAST->declarationList->declarations)
        {
            if (declaration->initializer && declaration->name == SyntaxKind::Identifier)
            {
                supportedYieldScope.mark(declaration->initializer, true);
            }
        }

        // we need it for support "export" keyword
        variableStatementAST->declarationList->parent = variableStatementAST;
        return mlirGen(variableStatementAST->declarationList, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ReturnStatement returnStatementAST, const GenContext &genContext)
    {
        auto location = loc(returnStatementAST);
        if (!(returnStatementAST->internalFlags & InternalFlags::GeneratorReturnOfOtherType))
        {
            markReturnedLiterals(returnStatementAST->expression);
            markReturnedTuples(returnStatementAST->expression);
        }

        // in a `try` whose `finally` yields: through it (mlirGenTryWithYieldingFinally)
        if (auto *yieldingFinally = yieldingFinallyOf(genContext))
        {
            return mlirGenReturnThroughYieldingFinally(returnStatementAST, *yieldingFinally, genContext);
        }

        // `return e` in a generator: {value: e, done: true}, and every next() after it is done (step -1)
        if (!!(returnStatementAST->internalFlags & InternalFlags::GeneratorReturn))
        {
            // (of a TReturn other than T: computed, and dropped, as what runs the generator to its end does)
            auto isOfOtherType = !!(returnStatementAST->internalFlags & InternalFlags::GeneratorReturnOfOtherType);
            // (`return print("end")`, a call that gives nothing: made, and undefined given, #3102)
            if (!isOfOtherType && returnStatementAST->expression
                && stripParentheses(returnStatementAST->expression) == SyntaxKind::CallExpression)
            {
                auto givesValue = false;
                isOfOtherType = evaluate(returnStatementAST->expression, [&](mlir::Value) { givesValue = true; }, genContext) && !givesValue;
            }

            if (isOfOtherType)
            {
                GenContext droppedGenContext(genContext);
                droppedGenContext.clearReceiverTypes();
                auto dropped = mlirGen(returnStatementAST->expression, droppedGenContext);
                EXIT_IF_FAILED(dropped)
            }

            NodeFactory nf(NodeFactoryFlags::None);

            // as yield sets its resume point: `this.step` of the generator object, or `step` of a captured one
            auto stepTarget = evaluateProperty(nf.createToken(SyntaxKind::ThisKeyword), GENERATOR_STEP, genContext)
                ? static_cast<Expression>(nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), nf.createIdentifier(S(GENERATOR_STEP))))
                : static_cast<Expression>(nf.createIdentifier(S(GENERATOR_STEP)));
            auto finishExpr = nf.createBinaryExpression(
                stepTarget, nf.createToken(SyntaxKind::EqualsToken),
                nf.createPrefixUnaryExpression(SyntaxKind::MinusToken, nf.createNumericLiteral(S("1"), TokenFlags::None)));
            auto finishResult = mlirGen(finishExpr, genContext);
            EXIT_IF_FAILED(finishResult)

            Expression value = returnStatementAST->expression;
            if (!value || isOfOtherType)
            {
                value = nf.createIdentifier(S(UNDEFINED_NAME));
            }
            auto finishedReturn = nf.createReturnStatement(getYieldReturnObject(nf, location, value, true));
            finishedReturn->pos = returnStatementAST->pos;
            finishedReturn->_end = returnStatementAST->_end;
            return mlirGen(finishedReturn, genContext);
        }
        if (auto expression = returnStatementAST->expression; expression && genContext.discardReturnValue)
        {
            // a callback given to a function type that returns nothing: the value is evaluated as
            // a statement's is, and dropped
            auto result = mlirGen(expression, genContext);
            EXIT_IF_FAILED(result)

            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::FullStack, {}, &genContext));

            builder.create<mlir_ts::ReturnOp>(location);
            return mlir::success();
        }

        if (returnStatementAST->expression && returnsEitherTuple(returnStatementAST->expression, genContext))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            auto conditional = stripParentheses(returnStatementAST->expression).as<ConditionalExpression>();
            auto returnOf = [&](Expression branch) {
                auto branchReturn = nf.createReturnStatement(branch);
                branchReturn->pos = returnStatementAST->pos;
                branchReturn->_end = returnStatementAST->_end;
                return branchReturn;
            };
            auto branches = nf.createIfStatement(conditional->condition, returnOf(conditional->whenTrue), returnOf(conditional->whenFalse));
            branches->pos = returnStatementAST->pos;
            branches->_end = returnStatementAST->_end;
            return mlirGen(branches.as<Statement>(), genContext);
        }

        if (Expression expression = returnStatementAST->expression)
        {
            if (auto type = genContext.funcOp ? readonlyArrayResults.lookup(mlir_ts::FuncOp(genContext.funcOp).getName()) : TypeNode())
            {
                expression = tupleAsReadonlyArray(expression, type, genContext);
            }

            GenContext receiverTypeGenContext(genContext);
            receiverTypeGenContext.clearReceiverTypes();
            auto exactReturnType = getExplicitReturnTypeOfCurrentFunction(genContext);
            // (a returned arrow, what it returns found here, in the dry run: by the declared type already)
            // (...or one chosen, `return c ? (a) => a : (a) => a + 1`, #2901)
            if (!exactReturnType && genContext.dryRunReturnTypeOf && genContext.funcOp
                && yieldsExpression(expression, [](Expression returned) {
                       return returned == SyntaxKind::ArrowFunction || returned == SyntaxKind::FunctionExpression; })
                && genContext.dryRunReturnTypeOf == mlir_ts::FuncOp(genContext.funcOp).getOperation())
            {
                auto declaredType = dryRunResultType(genContext);
                exactReturnType = declaredType && mth.isAnyFunctionType(declaredType) ? declaredType : mlir::Type();
            }

            // (...and an object literal, for the arrows in it: `return { next: () => ({ value: c++, done: false }) }` of a
            // function declared to return an Iterator<number> gave a next() of integers, #1681)
            // (...one chosen, `return c ? { run: (a) => a } : { run: (a) => a + 1 }`, or a list of them: an arrow made without
            // its type returned an any, and stayed so where the function was made, #2901)
            if (!exactReturnType && genContext.dryRunReturnTypeOf && genContext.funcOp
                && yieldsExpression(expression, [](Expression returned) {
                       return returned == SyntaxKind::ObjectLiteralExpression || returned == SyntaxKind::ArrayLiteralExpression; })
                && genContext.dryRunReturnTypeOf == mlir_ts::FuncOp(genContext.funcOp).getOperation())
            {
                auto declaredType = dryRunResultType(genContext);
                if (declaredType && !mth.isGenericType(declaredType) && isObjectTypeOrListOfThem(declaredType))
                {
                    receiverTypeGenContext.receiverType = declaredType;
                }
            }

            if (exactReturnType)
            {
                receiverTypeGenContext.receiverType = exactReturnType;
                // (a returned arrow is typed by it, as one a variable of the type is given is: `return () => x!;` returned a
                // `number | undefined`, which is no `() => number`)
                if (mth.isAnyFunctionType(exactReturnType) && !mth.isGenericType(exactReturnType))
                {
                    receiverTypeGenContext.receiverFuncType = exactReturnType;
                }
            }

            auto result = mlirGen(expression, receiverTypeGenContext);
            if (result.failed() && genContext.passResult)
            {
                // a value the discovery can't make yet (a call of a function declared further on): the return type
                // found from the other returns is not the function's
                genContext.passResult->hasUnresolvedReturn = true;
            }

            EXIT_IF_FAILED(result)

            auto expressionValue = V(result);

            // `return g()` of a call that returns nothing: the call, and a `return;` (in discovery the missing value
            // failed the function with nothing said - "failed statement")
            if (!expressionValue && expression == SyntaxKind::CallExpression)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto bareReturn = nf.createReturnStatement(undefined);
                bareReturn->pos = returnStatementAST->pos;
                bareReturn->_end = returnStatementAST->_end;
                return mlirGen(bareReturn, genContext);
            }

            if (!expressionValue)
            {
                // Nothing below can run without a value: the cast to the declared return type and
                // the retain the return performs both read its type, and reading a null Value's
                // type faults - silently, with no diagnostic, in MLIRGen (item 5aj).
                //
                // Reaching here during a discovery pass is ordinary rather than an error. A return
                // expression can depend on something not registered yet - a sibling method's
                // prototype, a class whose members are still being generated - and the statement
                // loop comes back for it. That is why the report is conditional and the failure is
                // not: the previous shape had them the other way round, reporting every time and
                // returning only when the run was final, so a discovery pass carried the null
                // forward instead of asking again.
                if (!genContext.allowPartialResolve)
                {
                    emitError(location) << TSLANG_CODE(20708) << "No return value";
                }

                return mlir::failure();
            }

            // `() => x!` of a `number | undefined` returns a number: that is the type inferred for it (#1651)
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(expressionValue.getType());
                optionalType && !exactReturnType && stripParentheses(expression) == SyntaxKind::NonNullExpression)
            {
                expressionValue = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), expressionValue);
            }

            // `return undefined` in a function declared to return nothing (`(): void`, and `(): Promise<void>`
            // returning `Promise.resolve()`): the value is evaluated and the function returns nothing, as TypeScript
            // allows. It was "can't find return variable" (#1489)
            // ...and `return fail()` in a function that returns nothing: a `never` is a `void` as it is every type,
            // and there is no value to return
            if (returnsNoValue(expressionValue, exactReturnType, genContext))
            {
                EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::FullStack, {}, &genContext));
                builder.create<mlir_ts::ReturnOp>(location);
                return mlir::success();
            }

            // `return r => r` with no declared return type: the function returns one function, its
            // untyped parameters `any` (TSLANG 106)
            if (!exactReturnType && isGenericFunctionReference(expressionValue))
            {
                auto instantiated = instantiateGenericFunctionWithAny(location, expressionValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(instantiated)
                expressionValue = V(instantiated);
            }

            // `return C`, `return this` in a static method: the class's value. With a declared return type
            // (`(): typeof C`) the cast to it below makes the same.
            if (!exactReturnType && expressionValue.getDefiningOp<mlir_ts::ClassRefOp>())
            {
                auto classValue = classRefAsClassValue(location, expressionValue, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(classValue)
                expressionValue = V(classValue);
            }

            // The scope exit below releases every owned local in the frame, and the value being
            // returned is very often held by one of them - `return x` after `let x = new C()`
            // being the whole of it. Once an allocation is born unowned (§9.24) that local's
            // release is the last one, so without this the value would be freed on the way out
            // and the caller handed a dangling pointer.
            //
            // Retaining the value rather than trying to spot which local holds it is what makes
            // this work for `return h.item`, `return arr[0]` and `return cond ? a : b` alike. It
            // hands the caller a reference of its own, which is the same +1 transfer `pop` and
            // `shift` perform (§9.22) - and, like those, one the caller does not yet consume.
            //
            // The cast to the declared return type comes first, so that the retain lands on the
            // value the caller actually receives. mlirGenReturnValue below would otherwise cast
            // afterwards and the reference would be left on whatever the return expression
            // happened to evaluate to - a leak wherever the cast is a conversion, and nothing
            // held at all where it allocates: `return { start: p, dir: d }` against a declared
            // interface builds a heap block the tuple's own reference says nothing about.
            EXIT_IF_FAILED(castToDeclaredReturnType(location, expressionValue, genContext))

            mlirGenRetainCaptured(location, mlir::ValueRange{expressionValue}, /*atLastUse=*/true);

            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::FullStack, {}, &genContext));

            return mlirGenReturnValue(location, expressionValue, false, genContext);
        }

        // `return;` in a function that returns a value returns undefined: its type is T | undefined
        // (discovery adds undefined when it saw a bare return beside value ones)
        if (genContext.passResult)
        {
            genContext.passResult->hasBareReturn = true;
        }

        if (auto returnType = getExplicitReturnTypeOfCurrentFunction(genContext))
        {
            if (!isa<mlir_ts::VoidType>(returnType))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto undefinedReturn = nf.createReturnStatement(nf.createIdentifier(S(UNDEFINED_NAME)));
                undefinedReturn->pos = returnStatementAST->pos;
                undefinedReturn->_end = returnStatementAST->_end;
                return mlirGen(undefinedReturn, genContext);
            }
        }

        EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::FullStack, {}, &genContext));

        builder.create<mlir_ts::ReturnOp>(location);
        return mlir::success();
    }

    // The variables a branch assigns once, each by an expression statement of the branch's own (`x = e;`), with what it
    // assigns - in a branch that has no return, throw, break, continue or yield, and no other assignment, `++`/`--` or
    // compound assignment of them. Others are not merged after the `if`.
    llvm::SmallVector<std::pair<std::string, Expression>> MLIRGenImpl::assignedOnceInBranch(Statement branch)
    {
        llvm::SmallVector<std::pair<std::string, Expression>> candidates;

        auto leaves = false;
        for (auto kind : {SyntaxKind::ReturnStatement, SyntaxKind::ThrowStatement, SyntaxKind::BreakStatement,
                          SyntaxKind::ContinueStatement, SyntaxKind::YieldExpression, SyntaxKind::AwaitExpression})
        {
            FilterVisitorAST<Node> visitor(kind, [&](auto) { leaves = true; });
            visitor.visit(branch);
        }

        if (leaves)
        {
            return candidates;
        }

        // every write of a name in the branch
        llvm::StringMap<int> writes;
        auto writtenName = [](Expression target) -> std::string {
            auto stripped = target;
            while (stripped == SyntaxKind::ParenthesizedExpression)
            {
                stripped = stripped.as<ParenthesizedExpression>()->expression;
            }

            return stripped == SyntaxKind::Identifier ? MLIRHelper::getName(stripped.as<Identifier>()) : std::string();
        };

        FilterVisitorAST<Node> binaryVisitor(SyntaxKind::BinaryExpression, [&](auto node) {
            auto binExpr = node.template as<BinaryExpression>();
            auto op = (SyntaxKind)binExpr->operatorToken;
            if (isAssignmentOperator(op))
            {
                auto name = writtenName(binExpr->left);
                if (!name.empty())
                {
                    writes[name] += op == SyntaxKind::EqualsToken ? 1 : 2;
                }
            }
        });
        binaryVisitor.visit(branch);

        for (auto kind : {SyntaxKind::PrefixUnaryExpression, SyntaxKind::PostfixUnaryExpression})
        {
            FilterVisitorAST<Node> unaryVisitor(kind, [&](auto node) {
                Expression operand;
                if (kind == SyntaxKind::PrefixUnaryExpression)
                {
                    operand = node.template as<PrefixUnaryExpression>()->operand;
                }
                else
                {
                    operand = node.template as<PostfixUnaryExpression>()->operand;
                }

                auto name = writtenName(operand);
                if (!name.empty())
                {
                    writes[name] += 2;
                }
            });
            unaryVisitor.visit(branch);
        }

        // the branch's own statements
        NodeArray<Statement> statements;
        if (branch == SyntaxKind::Block)
        {
            statements = branch.as<ts::Block>()->statements;
        }
        else
        {
            statements.push_back(branch);
        }

        for (auto statement : statements)
        {
            if (statement != SyntaxKind::ExpressionStatement)
            {
                continue;
            }

            auto expression = statement.as<ExpressionStatement>()->expression;
            if (expression != SyntaxKind::BinaryExpression
                || (SyntaxKind)expression.as<BinaryExpression>()->operatorToken != SyntaxKind::EqualsToken)
            {
                continue;
            }

            auto binExpr = expression.as<BinaryExpression>();
            auto name = writtenName(binExpr->left);
            if (!name.empty() && writes.lookup(name) == 1)
            {
                candidates.push_back({name, binExpr->right});
            }
        }

        return candidates;
    }

    // After an `if` with no else whose branch gave `name` a value of `thenType` (assignedOnceInBranch): the variable is
    // what the test's being false leaves it or `thenType`, narrowed to that when it is narrower than its type here.
    void MLIRGenImpl::mergedAfterIf(mlir::Location location, StringRef name, mlir::Type thenType,
                                    const ElseSafeCases &elseSafeCases, const GenContext &genContext, bool always)
    {
        auto current = resolveIdentifier(location, name, genContext);
        if (!current)
        {
            return;
        }

        // the variable's place: read again
        mlir::Value placeValue = current;
        if (auto safeCastOp = current.getDefiningOp<mlir_ts::SafeCastOp>())
        {
            placeValue = safeCastOp.getValue();
        }

        // the members are those of the type it is declared with: a variable a test around this `if` narrowed (`if
        // (typeof x === "number") { if (c) x = "s"; ... }`) is no longer only what that test left it
        auto loadOp = placeValue.getDefiningOp<mlir_ts::LoadOp>();
        auto unionType = loadOp ? dyn_cast<mlir_ts::UnionType>(loadOp.getType()) : mlir_ts::UnionType();
        if (!unionType)
        {
            return;
        }

        // what the test's being false leaves it: what it is here, unless the test narrows it
        mlir::Type falseType = current.getType();
        for (auto &elseSafeCase : elseSafeCases)
        {
            auto expr = elseSafeCase.expr;
            while (expr == SyntaxKind::ParenthesizedExpression)
            {
                expr = expr.as<ParenthesizedExpression>()->expression;
            }

            if (expr == SyntaxKind::Identifier && MLIRHelper::getName(expr.as<Identifier>()) == name && elseSafeCase.safeType)
            {
                falseType = elseSafeCase.safeType;
            }
        }

        llvm::SmallVector<mlir::Type> members;
        auto add = [&](mlir::Type type) {
            if (auto memberUnion = dyn_cast<mlir_ts::UnionType>(type))
            {
                for (auto member : memberUnion.getTypes())
                {
                    if (!llvm::is_contained(members, member))
                    {
                        members.push_back(member);
                    }
                }
            }
            else if (!isa<mlir_ts::NeverType>(type) && !llvm::is_contained(members, type))
            {
                members.push_back(type);
            }
        };

        if (!always)
        {
            add(falseType);
        }

        auto givenType = knownAfterAssignment(unionType, thenType);
        add(givenType ? givenType : thenType);

        auto unionMembers = unionType.getTypes();
        if (members.empty() || llvm::any_of(members, [&](mlir::Type member) { return !llvm::is_contained(unionMembers, member); }))
        {
            return;
        }

        auto mergedType = members.size() == 1 ? members.front() : getUnionType(members);
        if (mergedType == current.getType() && !current.getDefiningOp<mlir_ts::SafeCastOp>())
        {
            return;
        }

        auto fresh = builder.create<mlir_ts::LoadOp>(location, loadOp.getType(), loadOp.getReference());
        if (members.size() < unionMembers.size())
        {
            (void)addSafeCastStatement(location, name, fresh, mergedType, false, nullptr, genContext);
            return;
        }

        // every member it may be: the variable as it is declared, read again (a narrowing around this `if` read a
        // value it no longer has). A generator's local is read through its view each time.
        if (genContext.allocateVarsInContextThis)
        {
            return;
        }

        auto wrappedValue = builder.create<mlir_ts::SafeCastOp>(location, unionType, fresh, fresh);
        GenContext narrowingGenContext(genContext);
        narrowingGenContext.switchCasesScope = nullptr;
        (void)registerVariable(
            location, name, false, VariableType::Const,
            [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                return {unionType, wrappedValue, TypeProvided::Yes};
            },
            narrowingGenContext, false, true);
    }

    // whether control never runs past the statement: it returns, throws, breaks or continues on
    // every path. Conservative - a statement it cannot tell about does not count.
    static bool statementAlwaysExits(Statement statement)
    {
        switch ((SyntaxKind)statement)
        {
        case SyntaxKind::ReturnStatement:
        case SyntaxKind::ThrowStatement:
        case SyntaxKind::BreakStatement:
        case SyntaxKind::ContinueStatement:
            return true;
        case SyntaxKind::Block:
            for (auto blockStatement : statement.as<ts::Block>()->statements)
            {
                if (statementAlwaysExits(blockStatement))
                {
                    return true;
                }
            }

            return false;
        case SyntaxKind::IfStatement:
        {
            auto ifStatement = statement.as<IfStatement>();
            return ifStatement->elseStatement && statementAlwaysExits(ifStatement->thenStatement)
                && statementAlwaysExits(ifStatement->elseStatement);
        }
        default:
            return false;
        }
    }

    // `typeof a !== "object" || !b || ...` with a test of `typeof` among them that is always true for the types there are
    bool MLIRGenImpl::isTrueByTypeOf(Expression test, const GenContext &genContext)
    {
        test = stripParentheses(test);
        if (test != SyntaxKind::BinaryExpression)
        {
            return false;
        }

        auto binary = test.as<BinaryExpression>();
        if (binary->operatorToken == SyntaxKind::BarBarToken)
        {
            return isTrueByTypeOf(binary->left, genContext) || isTrueByTypeOf(binary->right, genContext);
        }

        if (stripParentheses(binary->left) != SyntaxKind::TypeOfExpression && stripParentheses(binary->right) != SyntaxKind::TypeOfExpression)
        {
            return false;
        }

        auto always = false;
        evaluate(test, [&](mlir::Value value) { always = getStaticBoolean(value).value_or(false); }, genContext);
        return always || isTypeOfTestOfNoMember(test, genContext, /*negated=*/true);
    }

    // in an instance of a generic function, `x && typeof x === "object"` with a test of `typeof` among them that is always false
    // for the type it was given: the branch is for another type (`Object.keys(x)` of a number was refused, #2387)
    bool MLIRGenImpl::isFalseByTypeOf(Expression test, const GenContext &genContext)
    {
        test = stripParentheses(test);
        if (genContext.typeParamsWithArgs.empty() || test != SyntaxKind::BinaryExpression)
        {
            return false;
        }

        auto binary = test.as<BinaryExpression>();
        if (binary->operatorToken == SyntaxKind::AmpersandAmpersandToken)
        {
            return isFalseByTypeOf(binary->left, genContext) || isFalseByTypeOf(binary->right, genContext);
        }

        // (of a name only: a longer one may be there only by a test before this one)
        auto left = stripParentheses(binary->left);
        if (left != SyntaxKind::TypeOfExpression || stripParentheses(binary->right) != SyntaxKind::StringLiteral
            || stripParentheses(left.as<TypeOfExpression>()->expression) != SyntaxKind::Identifier)
        {
            return false;
        }

        auto never = false;
        evaluate(test, [&](mlir::Value value) { never = !getStaticBoolean(value).value_or(true); }, genContext);
        return never || isTypeOfTestOfNoMember(test, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(IfStatement ifStatementAST, const GenContext &genContext)
    {
        auto location = loc(ifStatementAST);

        auto hasElse = !!ifStatementAST->elseStatement;

        // condition
        markTestedCondition(ifStatementAST->expression);
        auto result = mlirGen(ifStatementAST->expression, genContext);
        EXIT_IF_FAILED(conditionHasValue(location, result))
        auto condValue = V(result);

        // special case: in case of LiteralValue do not process If value is False
        auto literalValue = getStaticBoolean(condValue);
        if (!literalValue.has_value() && (isTypeOfTestOfNoMember(ifStatementAST->expression, genContext)
                                          || isFalseByTypeOf(ifStatementAST->expression, genContext)))
        {
            literalValue = false;
        }
        else if (!literalValue.has_value() && isTypeOfTestOfInterfacesOnly(ifStatementAST->expression, genContext))
        {
            literalValue = true;
        }

        // `if (s.k === "c") return a; else if (s.k === "s") return b;`: what is after a branch that leaves is only reached where
        // its test failed, the `else if` too: made after this `if`, its narrowing goes on for the rest of the block, as with
        // no `else` written (`return assertNever(s)`, #2290). So is what follows `if (typeof x !== "string") return; else { ... }` (#3062)
        auto elseAfter = hasElse && !literalValue.has_value() && genContext.funcOp && statementAlwaysExits(ifStatementAST->thenStatement);
        if (elseAfter)
        {
            hasElse = false;
        }

        // (asked before the tested names are narrowed)
        auto neverGoesOn = !hasElse && genContext.funcOp && !genContext.typeParamsWithArgs.empty()
            && statementAlwaysExits(ifStatementAST->thenStatement)
            && (literalValue.has_value() ? literalValue.value() : isTrueByTypeOf(ifStatementAST->expression, genContext));

        // default implementation of IfOp
        if (condValue.getType() != getBooleanType())
        {
            CAST(condValue, location, getBooleanType(), condValue, genContext);
        }

        auto ifOp = builder.create<mlir_ts::IfOp>(location, condValue, hasElse);

        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

        // Narrowing (safe-cast) is added only to a branch that is generated: it emits a cast of the tested
        // value, and for a statically decided test that cast can be one the value cannot take - an array
        // narrowed to `string` by `typeof x === "string"`. Under --di the narrowed variable's debug record
        // keeps such a cast alive into LLVM lowering even though the branch body was skipped.
        ElseSafeCases elseSafeCases;
        // `if (x === null) return;` narrows x for the rest of the block, as an else branch would
        auto thenExits = !hasElse && !literalValue.has_value() && genContext.funcOp
            && statementAlwaysExits(ifStatementAST->thenStatement);
        // A test that is always true (`typeof v === "number"` of a number) and exits: what follows is never
        // reached, and the value tested is narrowed to nothing there - `return assertNever(v)` after the last
        // member was handled. Only that: a narrowing to anything else is a cast the value may not take. Not in
        // an instance of a generic function: its test is decided by the type it was given (`typeof x` of a T
        // that is a string), and the code after it, written for any T, has to compile all the same.
        auto alwaysExits = !hasElse && literalValue.has_value() && literalValue.value() && genContext.funcOp
            && genContext.typeParamsWithArgs.empty() && statementAlwaysExits(ifStatementAST->thenStatement);
        // `if (!Array.isArray(d)) d = [d];`: after the `if`, d is what the test's being false leaves it or what the
        // branch gave it - an `F[]` both ways, where it read the `F | F[]` it is declared ("access expression is
        // not applicable to F[] | F" of a `for...of d` after it). Only a variable the branch assigns once, by a
        // statement of its own, in a branch that can't leave early; the type it is given is found where the test
        // narrows (mergedAfterIf below).
        auto mergeCandidates = !hasElse && !thenExits && !alwaysExits && !literalValue.has_value() && genContext.funcOp
            ? assignedOnceInBranch(ifStatementAST->thenStatement) : llvm::SmallVector<std::pair<std::string, Expression>>();
        llvm::SmallVector<std::pair<std::string, mlir::Type>> thenEndTypes;

        // `if (c) v = "a"; else v = "bc";`: what each branch that comes to its end leaves in what they write (#2941)
        llvm::StringMap<llvm::SmallVector<mlir::Type>> endTypes;
        auto endingBranches = 0u;
        auto joinsBranches = hasElse && !elseAfter && !literalValue.has_value() && genContext.funcOp && !genContext.allocateVarsInContextThis;
        if (joinsBranches)
        {
            for (auto branch : {ifStatementAST->thenStatement, ifStatementAST->elseStatement})
            {
                for (auto &name : namesWrittenBy(branch))
                {
                    endTypes.try_emplace(name);
                }
            }
        }

        auto noteEndOf = [&](Statement branch) {
            if (joinsBranches && !statementAlwaysExits(branch))
            {
                endingBranches++;
                for (auto &entry : endTypes)
                {
                    if (auto type = narrowedTypeOf(entry.getKey()))
                    {
                        entry.getValue().push_back(type);
                    }
                }
            }
        };
        {
            SymbolTableScopeT varScope(symbolTable);
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);

            auto processIf = !literalValue.has_value() || literalValue.value();
            if (processIf)
            {
                // check if we do safe-cast here
                checkSafeCast(ifStatementAST->expression, V(result),
                              hasElse || thenExits || alwaysExits || !mergeCandidates.empty() ? &elseSafeCases : nullptr, genContext);

                // what each candidate is given, read where the test narrows (its value there is the one the
                // assignment reads: the branch assigns it once) - before the branch, after which the name is what the branch left
                for (auto &[name, assigned] : mergeCandidates)
                {
                    if (auto type = evaluate(assigned, genContext); type && !mth.isNoneType(type))
                    {
                        thenEndTypes.push_back({name, mth.wideStorageType(type)});
                    }
                }

                auto result = mlirGenBranchStatement(ifStatementAST->thenStatement, genContext);
                EXIT_IF_FAILED(result)
                noteEndOf(ifStatementAST->thenStatement);
            }
        }

        if (hasElse)
        {
            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            SymbolTableScopeT varScope(symbolTable);
            // the else narrowing maps a field to a value of this region; it must not outlive it
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);

            auto processIf = !literalValue.has_value() || !literalValue.value();
            if (processIf)
            {
                addElseSafeCastStatements(elseSafeCases, genContext);

                auto result = mlirGenBranchStatement(ifStatementAST->elseStatement, genContext);
                EXIT_IF_FAILED(result)
                noteEndOf(ifStatementAST->elseStatement);
            }
        }

        builder.setInsertionPointAfter(ifOp);

        // what a branch that comes here wrote
        SmallVector<Node> joining;
        for (auto branch : {ifStatementAST->thenStatement, elseAfter ? Statement() : ifStatementAST->elseStatement})
        {
            if (branch && !statementAlwaysExits(branch))
            {
                joining.push_back(branch);
            }
        }
        widenWrittenNames(location, joining, genContext);

        for (auto &entry : endTypes)
        {
            llvm::SmallVector<mlir::Type> types;
            for (auto type : entry.getValue())
            {
                auto unionType = dyn_cast<mlir_ts::UnionType>(type);
                for (auto member : unionType ? unionType.getTypes() : llvm::ArrayRef<mlir::Type>(type))
                {
                    if (!llvm::is_contained(types, member))
                    {
                        types.push_back(member);
                    }
                }
            }

            if (endingBranches > 0 && entry.getValue().size() == endingBranches
                && !(types.size() == 1 && isa<mlir_ts::NullType, mlir_ts::UndefinedType>(types.front())))
            {
                mergedAfterIf(location, entry.getKey(), types.size() == 1 ? types.front() : getUnionType(types), {}, genContext, true);
            }
        }

        for (auto &[name, thenType] : thenEndTypes)
        {
            mergedAfterIf(location, name, thenType, elseSafeCases, genContext);
        }

        if (thenExits)
        {
            addElseSafeCastStatements(elseSafeCases, genContext);
        }
        else if (alwaysExits)
        {
            elseSafeCases.erase(llvm::remove_if(elseSafeCases, [](const ElseSafeCase &elseSafeCase) {
                                    return !isa_and_nonnull<mlir_ts::NeverType>(elseSafeCase.safeType);
                                }),
                                elseSafeCases.end());
            addElseSafeCastStatements(elseSafeCases, genContext);
        }

        // an instance of a generic function: what follows is for another type (`if (typeof a !== "object") return a === b;` of a
        // number, then `Object.keys(a)`, #2253)
        instanceNeverGoesOn = neverGoesOn;

        return elseAfter ? mlirGenBranchStatement(ifStatementAST->elseStatement, genContext) : mlir::success();
    }

    // A write of a name in a loop (unnarrowWrittenInLoop): the expression whose type is what the name holds after it -
    // the value of `x = e`, the whole of `x += e` - or none: `x++` keeps a number's type, a destructuring gives one not
    // looked for.
    struct LoopWrite
    {
        Expression value;
        bool keepsType = false;
    };

    // The names `node` writes: `x = e`, `x += e`, `x++`, `[x, y] = ...`, `({ x } = ...)` - in a nested loop or function
    // too. A name in a destructuring target is taken whatever it is there (`{ k: x }` gives `k` as well): taking one too
    // many only reads that variable again.
    // (each write in the order the walk meets it: replayed into a map, the cached list makes the map the walk made)
    struct LoopWritesOfNode
    {
        llvm::SmallVector<std::pair<std::string, LoopWrite>> writes;
        // ...and of fields and elements, `o.p = v`, by their text
        llvm::SmallVector<std::pair<std::string, LoopWrite>> placeWrites;
        // the names `node` declares: a value made of one is not what the same name is outside it
        llvm::StringSet<> declared;
        // whether it calls, constructs, awaits, yields or iterates, and the fields it reads or writes, any of which may be an
        // accessor (codeRunCount)
        bool calls = false;
        llvm::StringSet<> fields;
    };

    // `node`'s children, in order, on a work list taken from its end
    static void pushChildren(Node node, llvm::SmallVectorImpl<Node> &work)
    {
        llvm::SmallVector<Node> children;
        ts::FuncT<> visitNode = [&](Node child) -> Node { children.push_back(child); return undefined; };
        ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> nodes) -> Node {
            for (auto child : nodes) children.push_back(child);
            return undefined;
        };
        ts::forEachChild(node, visitNode, visitArray);
        work.append(children.rbegin(), children.rend());
    }

    static Node withoutParentheses(Node node)
    {
        while (node == SyntaxKind::ParenthesizedExpression)
        {
            node = node.as<ParenthesizedExpression>()->expression;
        }

        return node;
    }

    // the names in `node`, but for a member's (`p.next`, `{ next: p }`)
    static void collectNames(Node node, llvm::function_ref<void(StringRef)> found)
    {
        llvm::SmallVector<Node> work{node};
        while (!work.empty())
        {
            auto current = work.pop_back_val();
            if (!current)
            {
                continue;
            }

            if (current == SyntaxKind::Identifier)
            {
                found(MLIRHelper::getName(current.as<Identifier>()));
            }
            else if (current == SyntaxKind::PropertyAccessExpression)
            {
                work.push_back(current.as<PropertyAccessExpression>()->expression);
            }
            else if (current == SyntaxKind::PropertyAssignment)
            {
                work.push_back(current.as<PropertyAssignment>()->initializer);
            }
            else
            {
                pushChildren(current, work);
            }
        }
    }

    // (a work list, not recursion: a long binary expression is as deep as it is long, #1439)
    static void collectLoopWrites(Node node, LoopWritesOfNode &found, llvm::function_ref<std::string(Node)> print)
    {
        auto addTarget = [&](Node target, LoopWrite write) {
            target = withoutParentheses(target);
            if (target == SyntaxKind::Identifier)
            {
                found.writes.push_back({MLIRHelper::getName(target.as<Identifier>()), write});
            }
            else if (target == SyntaxKind::PropertyAccessExpression || target == SyntaxKind::ElementAccessExpression)
            {
                found.placeWrites.push_back({print(target), write});
            }
            else if (target == SyntaxKind::ArrayLiteralExpression || target == SyntaxKind::ObjectLiteralExpression)
            {
                llvm::SmallVector<Node> targets{target};
                while (!targets.empty())
                {
                    auto part = targets.pop_back_val();
                    if (!part)
                    {
                        continue;
                    }

                    if (part == SyntaxKind::Identifier)
                    {
                        found.writes.push_back({MLIRHelper::getName(part.as<Identifier>()), LoopWrite()});
                        continue;
                    }

                    if (part == SyntaxKind::PropertyAccessExpression || part == SyntaxKind::ElementAccessExpression)
                    {
                        found.placeWrites.push_back({print(part), LoopWrite()});
                    }

                    pushChildren(part, targets);
                }
            }
        };

        llvm::SmallVector<Node> work{node};
        while (!work.empty())
        {
            auto current = work.pop_back_val();
            if (!current)
            {
                continue;
            }

            switch ((SyntaxKind)current)
            {
            case SyntaxKind::BinaryExpression:
            {
                auto binary = current.as<BinaryExpression>();
                auto op = (SyntaxKind)binary->operatorToken;
                if (isAssignmentOperator(op))
                {
                    // (`x ||= e` leaves what it had or `e`)
                    auto givesRight = op == SyntaxKind::EqualsToken || op == SyntaxKind::BarBarEqualsToken
                                      || op == SyntaxKind::AmpersandAmpersandEqualsToken || op == SyntaxKind::QuestionQuestionEqualsToken;
                    auto value = givesRight ? binary->right : Expression(binary);
                    auto target = withoutParentheses(binary->left);
                    auto isPattern = target == SyntaxKind::ArrayLiteralExpression || target == SyntaxKind::ObjectLiteralExpression;
                    addTarget(binary->left, isPattern ? LoopWrite() : LoopWrite{value});
                }

                break;
            }
            case SyntaxKind::PrefixUnaryExpression:
            {
                auto unary = current.as<PrefixUnaryExpression>();
                if (unary->_operator == SyntaxKind::PlusPlusToken || unary->_operator == SyntaxKind::MinusMinusToken)
                {
                    addTarget(unary->operand, LoopWrite{Expression(), true});
                }

                break;
            }
            case SyntaxKind::PostfixUnaryExpression:
                addTarget(current.as<PostfixUnaryExpression>()->operand, LoopWrite{Expression(), true});
                break;
            // `for (x of values)`, `for (x in o)`
            case SyntaxKind::ForOfStatement:
                addTarget(current.as<ForOfStatement>()->initializer, LoopWrite());
                found.calls = true;
                break;
            case SyntaxKind::ForInStatement:
                addTarget(current.as<ForInStatement>()->initializer, LoopWrite());
                break;
            case SyntaxKind::VariableDeclaration:
                collectNames(current.as<VariableDeclaration>()->name, [&](StringRef name) { found.declared.insert(name); });
                break;
            case SyntaxKind::CallExpression:
            case SyntaxKind::NewExpression:
            case SyntaxKind::TaggedTemplateExpression:
            case SyntaxKind::AwaitExpression:
            case SyntaxKind::YieldExpression:
                found.calls = true;
                break;
            case SyntaxKind::PropertyAccessExpression:
                found.fields.insert(MLIRHelper::getName(current.as<PropertyAccessExpression>()->name));
                break;
            case SyntaxKind::Parameter:
                collectNames(current.as<ParameterDeclaration>()->name, [&](StringRef name) { found.declared.insert(name); });
                break;
            default:
                break;
            }

            pushChildren(current, work);
        }
    }

    // A loop that writes a variable a test before it narrowed (addSafeCastStatement: `if (p !== null)`, the body of a
    // `while (p !== null)` around it, ...): the narrowed name was the value the test read, once, before the loop, and
    // the loop's next turns - its condition too - read that value again, not what the turn before left in the variable
    // (`p = p.next` never moved on, TSLANG 235). In the loop and after it the name is the variable, read at each use.
    // Its type is what it is narrowed to here and what the loop writes, as tsc takes it at the loop's head: `x = x + 1`
    // keeps a `number` one, `p = p.next` makes `L` an `L | null`. A write whose type can't be told (a value made of
    // the loop's own locals, a destructuring) leaves it the type it is declared with. Not in a generator, whose
    // narrowed local is a view read at each use already.
    void MLIRGenImpl::unnarrowWrittenInLoop(mlir::Location location, std::initializer_list<Node> loopParts,
                                            const GenContext &genContext)
    {
        // what a turn calls runs before all of the next one (codeRunCount)
        if (llvm::any_of(loopParts, [&](Node part) { return part && runsCode(part); }))
        {
            codeRunCount++;
        }

        if (genContext.allocateVarsInContextThis)
        {
            return;
        }

        widenWrittenNames(location, loopParts, genContext);
    }

    void MLIRGenImpl::CodeRunListener::notifyOperationInserted(mlir::Operation *op, mlir::OpBuilder::InsertPoint previous)
    {
        // (an op moved is not made anew)
        if (previous.isSet())
        {
            return;
        }

        auto isAccessor = isa<mlir_ts::AccessorOp, mlir_ts::ThisAccessorOp, mlir_ts::ThisIndirectAccessorOp, mlir_ts::ThisIndexAccessorOp,
                              mlir_ts::ThisIndirectIndexAccessorOp, mlir_ts::BoundIndirectAccessorOp, mlir_ts::BoundIndirectIndexAccessorOp>(op);
        if (readsPlace)
        {
            auto loadOp = dyn_cast<mlir_ts::LoadOp>(op);
            if (isAccessor || (loadOp && loadOp.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>()))
            {
                op->setAttr(GETTER_PLACE_ATTR, mlir::UnitAttr::get(op->getContext()));
            }
        }

        auto runsCode = isa<mlir::CallOpInterface>(op) || isAccessor
            || isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::CallHybridInternalOp, mlir_ts::InvokeOp,
                   mlir_ts::InvokeHybridOp, mlir_ts::YieldReturnValOp>(op)
            || isa<mlir::async::AwaitOp, mlir::async::AwaitAllOp>(op);
        if (runsCode)
        {
            count++;
        }
    }

    bool MLIRGenImpl::isLiteralOrNullish(Expression expr)
    {
        expr = stripParentheses(expr);
        switch ((SyntaxKind)expr)
        {
        case SyntaxKind::NullKeyword:
        case SyntaxKind::TrueKeyword:
        case SyntaxKind::FalseKeyword:
        case SyntaxKind::NumericLiteral:
        case SyntaxKind::StringLiteral:
        case SyntaxKind::NoSubstitutionTemplateLiteral:
            return true;
        case SyntaxKind::Identifier:
            return MLIRHelper::getName(expr.as<Identifier>()) == UNDEFINED_NAME;
        default:
            return false;
        }
    }

    // `expr`, if it names a place, is asked about: compared, or `typeof` it. Nullish: whether it is null or undefined only,
    // the rest being of the type it is narrowed to (`o.p ?? d`, `o.p?.m()`)
    void MLIRGenImpl::markTested(Expression expr, TestedAs as)
    {
        expr = stripParentheses(expr);
        if (expr == SyntaxKind::Identifier || expr == SyntaxKind::PropertyAccessExpression || expr == SyntaxKind::ElementAccessExpression)
        {
            // (the node is kept: its address is the key)
            auto node = Node(expr);
            testedPlaces.try_emplace(static_cast<const void *>(node.operator->()), node, as);
        }
    }

    // `// @check-reads true` or `false` at the file's top; nullopt: it says nothing
    std::optional<bool> MLIRGenImpl::checkReadsOfFile(ts::SourceFile file)
    {
        if (!file)
        {
            return std::nullopt;
        }

        auto pragma = file->pragmas.find(S("check-reads"));
        if (pragma == file->pragmas.end() || pragma->second.empty())
        {
            return std::nullopt;
        }

        // (with no value, true; any other is the parser's error)
        auto &arguments = pragma->second.front();
        auto option = arguments.find(S("option"));
        return option == arguments.end() || option->second._arg.value != S("false");
    }

    // --check-reads, or what the file the code is written in says of itself. A generic's code is its own file's, wherever
    // it is instantiated (SourceFileScope).
    bool MLIRGenImpl::checksReads()
    {
        return checkReadsOfFile(writtenIn ? writtenIn : sourceFile).value_or(compileOptions.checkReads);
    }

    // --check-reads: `a[i] ?? d`, `a[i]?.x`, `a[i]?.()` ask whether the element is there, so one outside the array is undefined, as
    // in JavaScript; read otherwise it is a RangeError (USER RULING 2026-12-30: with the option only)
    void MLIRGenImpl::markElementAsked(Expression expr)
    {
        expr = stripParentheses(expr);
        if (checksReads() && expr == SyntaxKind::ElementAccessExpression)
        {
            // (the node is kept: its address is the key)
            auto node = Node(expr);
            elementsAsked.try_emplace(static_cast<const void *>(node.operator->()), node);
        }
    }

    // the condition of an `if`, a loop, `?:` or `!`: the places it asks for their truth
    void MLIRGenImpl::markTestedCondition(Expression condition)
    {
        SmallVector<Expression> work{condition};
        while (!work.empty())
        {
            auto expr = work.pop_back_val();
            if (!expr)
            {
                continue;
            }

            expr = stripParentheses(expr);
            if (expr == SyntaxKind::BinaryExpression)
            {
                auto binary = expr.as<BinaryExpression>();
                auto op = (SyntaxKind)binary->operatorToken;
                if (op == SyntaxKind::AmpersandAmpersandToken || op == SyntaxKind::BarBarToken)
                {
                    work.push_back(binary->left);
                    work.push_back(binary->right);
                }

                continue;
            }

            markTested(expr);
        }
    }

    // Whether the place is read as it is declared, not as a test narrowed it: other code has run since, and what reads it
    // asks what it holds now (`if (o.p !== null) { change(o); if (o.p === null) return; }`), or takes any value of the
    // declared type.
    bool MLIRGenImpl::readsAsDeclared(Node place, StringRef fieldTested, bool fieldIsAsked, mlir::Type declaredType,
                                      const NarrowedPlaceType &narrowed, const GenContext &genContext)
    {
        if (narrowed.codeRunBefore == codeRunCount || readingToNarrow)
        {
            return false;
        }

        if (genContext.receiverType == declaredType
            || (genContext.receiverType && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(genContext.receiverType)))
        {
            return true;
        }

        // `o.s.kind`: a field every shape of `o.s` has, of one type, or one a test asks for
        auto unionType = dyn_cast<mlir_ts::UnionType>(declaredType);
        if (!fieldTested.empty() && unionType)
        {
            auto field = MLIRHelper::TupleFieldName(fieldTested, builder.getContext());
            mlir::Type fieldType;
            if (llvm::all_of(unionType.getTypes(), [&](mlir::Type member) {
                    mlir::Type type;
                    auto tupleType = dyn_cast<mlir_ts::TupleType>(mth.convertConstTupleTypeToTupleType(objectTypesAsTuples(member)));
                    if (auto index = tupleType ? tupleType.getIndex(field) : -1; index >= 0)
                    {
                        type = tupleType.getType(index);
                    }
                    else if (isa<mlir_ts::InterfaceType, mlir_ts::ClassType>(member))
                    {
                        type = mth.getFieldTypeByFieldName(member, field);
                    }

                    if (!type)
                    {
                        return false;
                    }

                    type = mth.stripLiteralType(type);
                    fieldType = fieldType ? fieldType : type;
                    return fieldIsAsked || fieldType == type;
                }))
            {
                return true;
            }
        }

        auto tested = place ? testedPlaces.find(static_cast<const void *>(place.operator->())) : testedPlaces.end();
        if (tested == testedPlaces.end())
        {
            return false;
        }

        return tested->second.second == TestedAs::Any || getNonNullishType(declaredType) == narrowed.type;
    }

    // whether the union holds one of `members`; null where its tag does not say
    mlir::Value MLIRGenImpl::unionHoldsAnyOf(mlir::Location location, mlir::Value value, mlir_ts::UnionType unionType,
                                             ArrayRef<mlir::Type> members)
    {
        auto idOf = [&](mlir::Type member) {
            return mth.isAnyFunctionType(member) ? 0 : TypeOfOpHelper::layoutIdOf(TypeOfOpHelper::typeOfBaseType(member));
        };
        auto countOf = [&](auto isAlike) { return llvm::count_if(unionType.getTypes(), isAlike); };
        // (a class and a function by the kind of the tag, where the union has one of them)
        SmallVector<std::pair<mlir::Type, bool>> asked;
        for (auto member : members)
        {
            auto id = idOf(member);
            if (id && countOf([&](mlir::Type other) { return idOf(other) == id; }) == 1)
            {
                asked.push_back({member, false});
                continue;
            }

            auto isOnlyClass = isa<mlir_ts::ClassType>(member) && countOf([](mlir::Type other) { return isa<mlir_ts::ClassType>(other); }) == 1;
            auto isOnlyFunction = mth.isAnyFunctionType(member) && countOf([&](mlir::Type other) { return mth.isAnyFunctionType(other); }) == 1;
            if (!isOnlyClass && !isOnlyFunction)
            {
                return mlir::Value();
            }

            asked.push_back({member, true});
        }

        auto tag = builder.create<mlir_ts::GetTypeInfoFromUnionOp>(location, getStringType(), value);
        mlir::Value holds;
        for (auto [member, sameKind] : asked)
        {
            mlir::Value isMember = builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag, mlir::TypeAttr::get(member),
                                                                          sameKind ? builder.getUnitAttr() : mlir::UnitAttr());
            holds = holds ? builder.create<mlir_ts::LogicalBinaryOp>(
                                location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::BarBarToken), holds, isMember)
                          : isMember;
        }

        return holds;
    }

    // Whether `value`, what a place holds now, is of the type a test narrowed the place to. No value where that can't be told
    // (two members alike, a type that is no member of the declared one)
    ValueOrLogicalResult MLIRGenImpl::holdsNarrowed(mlir::Location location, mlir::Value value, mlir::Type narrowedType,
                                                    const GenContext &genContext)
    {
        auto unknown = ValueOrLogicalResult(mlir::success());
        auto type = value.getType();
        if (type == narrowedType)
        {
            return unknown;
        }

        auto instanceOf = [&](mlir_ts::ClassType classType) -> ValueOrLogicalResult {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            if (!classInfo || classInfo->isValue || isCppVTableClass(classType))
            {
                return unknown;
            }

            mlir::Value classRef = builder.create<mlir_ts::ClassRefOp>(
                location, classType, mlir::FlatSymbolRefAttr::get(builder.getContext(), classType.getName().getValue()));
            if (mayHoldClass(type))
            {
                return mlirGenInstanceOfMaybeClass(location, value, classRef, genContext);
            }

            if (isa<mlir_ts::InterfaceType>(type))
            {
                return mlirGenInstanceOfInterface(location, value, classRef, genContext);
            }

            if (isa<mlir_ts::AnyType>(type))
            {
                return mlirGenInstanceOfAny(location, value, classRef, genContext);
            }

            if (isa<mlir_ts::ClassType>(type) && !isCppVTableClass(type))
            {
                auto thisPtr = cast(location, getOpaqueType(), value, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(thisPtr)
                return mlirGenInstanceOfOpaque(location, V(thisPtr), classRef, genContext);
            }

            return unknown;
        };
        auto narrowedClass = dyn_cast<mlir_ts::ClassType>(narrowedType);

        if (isa<mlir_ts::AnyType>(type))
        {
            if (narrowedClass)
            {
                return instanceOf(narrowedClass);
            }

            if (isa<mlir_ts::NumberType, mlir_ts::StringType, mlir_ts::BooleanType, mlir_ts::BigIntType, mlir_ts::SymbolType>(narrowedType))
            {
                auto tag = builder.create<mlir_ts::TypeOfAnyOp>(location, getStringType(), value);
                if (isa<mlir_ts::NumberType>(narrowedType))
                {
                    return isTagOfName(location, tag, "number");
                }

                return V(builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag, mlir::TypeAttr::get(narrowedType)));
            }

            return unknown;
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            auto narrowedOptional = dyn_cast<mlir_ts::OptionalType>(narrowedType);
            auto innerNarrowed = narrowedOptional ? narrowedOptional.getElementType() : narrowedType;
            auto hasValue = V(builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value));
            if (optionalType.getElementType() == innerNarrowed)
            {
                return narrowedOptional ? unknown : ValueOrLogicalResult(hasValue);
            }

            // (zeros where there is none: no member's tag, a null object)
            if (auto unionType = dyn_cast<mlir_ts::UnionType>(optionalType.getElementType()))
            {
                auto held = builder.create<mlir_ts::ValueOrDefaultOp>(location, unionType, value);
                MLIRCodeLogicHelper mclh(builder, location, compileOptions);
                auto canTell = true;
                auto holds = mclh.conditionalValue(
                    hasValue,
                    [&]() -> ValueOrLogicalResult {
                        auto inner = holdsNarrowed(location, held, innerNarrowed, genContext);
                        EXIT_IF_FAILED(inner)
                        canTell = !!inner.value;
                        return cast(location, getBooleanType(), canTell ? V(inner) : V(mlirGenBooleanValue(location, true)), genContext);
                    },
                    [&](mlir::Type) -> ValueOrLogicalResult {
                        return cast(location, getBooleanType(), V(mlirGenBooleanValue(location, !!narrowedOptional)), genContext);
                    });
                EXIT_IF_FAILED(holds)
                return !canTell && narrowedOptional ? unknown : holds;
            }

            return narrowedOptional ? unknown : ValueOrLogicalResult(hasValue);
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            auto narrowedUnion = dyn_cast<mlir_ts::UnionType>(narrowedType);
            auto isNarrowed = [&](mlir::Type member) {
                return member == narrowedType || (narrowedUnion && llvm::is_contained(narrowedUnion.getTypes(), member));
            };
            SmallVector<mlir::Type> members;
            SmallVector<mlir::Type> others;
            for (auto member : unionType.getTypes())
            {
                (isNarrowed(member) ? members : others).push_back(member);
            }

            // (a type that is none of the members: a class derived from one, asked of the object)
            if (members.size() != (narrowedUnion ? narrowedUnion.getTypes().size() : 1))
            {
                return narrowedClass ? instanceOf(narrowedClass) : unknown;
            }

            mlir::Type baseType;
            if (!mth.isUnionTypeNeedsTag(location, unionType, baseType))
            {
                // `T | null`: the T's pointer
                if (others.empty() || !llvm::all_of(others, [](mlir::Type other) { return isa<mlir_ts::NullType, mlir_ts::UndefinedType>(other); }))
                {
                    return narrowedClass ? instanceOf(narrowedClass) : unknown;
                }

                auto nullValue = builder.create<mlir_ts::NullOp>(location, getNullType());
                return V(builder.create<mlir_ts::LogicalBinaryOp>(
                    location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::ExclamationEqualsEqualsToken), value, nullValue));
            }

            if (auto holds = unionHoldsAnyOf(location, value, unionType, members))
            {
                return holds;
            }

            if (auto holdsOther = unionHoldsAnyOf(location, value, unionType, others))
            {
                return mlirGenNot(location, holdsOther);
            }

            return narrowedClass ? instanceOf(narrowedClass) : unknown;
        }

        return narrowedClass ? instanceOf(narrowedClass) : unknown;
    }

    // `given`, of a type that holds more, as what a field of `storedType` stores: a TypeError where it is none (#3047)
    ValueOrLogicalResult MLIRGenImpl::mlirGenHeldOf(mlir::Location location, ValueOrLogicalResult given, mlir::Type storedType,
                                                    StringRef fieldName, const GenContext &genContext)
    {
        EXIT_IF_FAILED_OR_NO_VALUE(given)
        mlir::Value value = V(given);
        if (!storedType || value.getType() == storedType)
        {
            return value;
        }

        auto message = ("the value is not of the type the field '" + fieldName + "' has in the class").str();
        auto checkName = ("held_check_" + fieldName).str();
        auto check = [&](mlir::Value holds) { return mlirGenCheckHolds(location, holds, checkName, message, genContext); };
        auto plainStoredType = mth.stripLiteralType(storedType);
        if (mth.isNumericType(plainStoredType) && !isa<mlir_ts::NumberType>(plainStoredType)
            && isa<mlir_ts::NumberType>(mth.stripOptionalType(value.getType())))
        {
            if (isa<mlir_ts::OptionalType>(value.getType()))
            {
                if (mlir::failed(check(builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value))))
                {
                    return mlir::failure();
                }

                value = builder.create<mlir_ts::ValueOp>(location, getNumberType(), value);
            }

            auto whole = cast(location, plainStoredType, value, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(whole)
            auto again = cast(location, getNumberType(), V(whole), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(again)
            auto isSame = V(builder.create<mlir_ts::LogicalBinaryOp>(
                location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsEqualsToken), V(again), value));
            return mlir::failed(check(isSame)) ? ValueOrLogicalResult(mlir::failure()) : ValueOrLogicalResult(V(whole));
        }

        // an object held as an interface, `T`, `T | null` or `T | undefined`: its class is asked, and it is taken out of the
        // interface (`I | null` read as `C | null` is the interface's table)
        auto interfaceOf = [](mlir::Type type) {
            auto member = MLIRTypeHelper::memberBesideNull(type);
            return dyn_cast<mlir_ts::InterfaceType>(member ? member : type);
        };
        auto storedMember = MLIRTypeHelper::memberBesideNull(mth.stripOptionalType(plainStoredType));
        auto storedClass = dyn_cast<mlir_ts::ClassType>(storedMember ? storedMember : mth.stripOptionalType(plainStoredType));
        if (auto interfaceType = interfaceOf(mth.stripOptionalType(value.getType())); interfaceType && storedClass)
        {
            auto held = value;
            if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(held.getType()))
            {
                held = builder.create<mlir_ts::ValueOrDefaultOp>(location, optionalType.getElementType(), held);
            }

            if (isa<mlir_ts::UnionType>(held.getType()))
            {
                held = builder.create<mlir_ts::GetValueFromUnionOp>(location, interfaceType, held);
            }

            mlir::Value object = builder.create<mlir_ts::CastOp>(
                location, storedClass, builder.create<mlir_ts::ExtractInterfaceThisOp>(location, getOpaqueType(), held).getResult());
            auto isInstance = holdsNarrowed(location, held, storedClass, genContext);
            EXIT_IF_FAILED(isInstance)
            auto mayBeMissing = storedMember || isa<mlir_ts::OptionalType>(plainStoredType);
            if (isInstance.value)
            {
                auto isHeld = V(isInstance);
                if (mayBeMissing)
                {
                    auto isSet = cast(location, getBooleanType(), held, genContext);
                    EXIT_IF_FAILED_OR_NO_VALUE(isSet)
                    isHeld = builder.create<mlir_ts::LogicalBinaryOp>(
                        location, getBooleanType(), builder.getI32IntegerAttr((int)SyntaxKind::BarBarToken), mlirGenNot(location, V(isSet)), isHeld);
                }

                if (mlir::failed(check(isHeld)))
                {
                    return mlir::failure();
                }
            }

            // (of a `C | null` and a `C | undefined`, which of the two the missing object is)
            if (isa<mlir_ts::OptionalType>(plainStoredType) && isa<mlir_ts::OptionalType>(value.getType()))
            {
                auto stored = cast(location, mth.stripOptionalType(plainStoredType), object, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(stored)
                return V(builder.create<mlir_ts::OptionalValueOp>(location, plainStoredType, V(stored),
                                                             builder.create<mlir_ts::HasValueOp>(location, getBooleanType(), value)));
            }

            return cast(location, plainStoredType, object, genContext);
        }

        auto holds = holdsNarrowed(location, value, plainStoredType, genContext);
        EXIT_IF_FAILED(holds)
        if (holds.value && mlir::failed(check(V(holds))))
        {
            return mlir::failure();
        }

        return cast(location, plainStoredType, value, genContext);
    }

    // A place a test narrowed, read after other code has run (a call, an accessor, an `await`), may hold a value of another type
    // now: a TypeError (USER RULING on #2678). Read as the type it was narrowed to, a number was the address of a text. The
    // check is a function's, which the optimizer inlines to a compare: a call the GPU's copy of the code drops
    // (mlirGenArrayIndexCheck)
    mlir::LogicalResult MLIRGenImpl::checkStillNarrowed(mlir::Location location, mlir::Value value, const NarrowedPlaceType &narrowed,
                                                        const GenContext &genContext)
    {
        // (a type is asked for only: evaluate)
        if (narrowed.codeRunBefore == codeRunCount || readingToNarrow || (tempModule && theModule == tempModule))
        {
            return mlir::success();
        }

        // (nor does the check run code that gives the place another)
        MLIRValueGuard<size_t> codeRunGuard(codeRunCount);
        auto holds = holdsNarrowed(location, value, narrowed.type, genContext);
        EXIT_IF_FAILED(holds)
        if (!holds.value)
        {
            return mlir::success();
        }

        return mlirGenCheckHolds(location, V(holds), "narrowed_check", "a value tested before a call is of another type after it", genContext);
    }

    // `__<name>(holds)`: a TypeError of `message` unless it does
    mlir::LogicalResult MLIRGenImpl::mlirGenCheckHolds(mlir::Location location, mlir::Value holds, StringRef name, StringRef message,
                                                       const GenContext &genContext)
    {
        auto funcName = StringRef("." + name.str()).copy(stringAllocator);
        if (!lookupModuleSymbol(funcName))
        {
            MLIRLocationGuard vgLoc(overwriteLoc);
            overwriteLoc = location;
            if (mlir::failed(parsePartialStatements(stows(
                    "function __" + name.str() + "(holds: boolean) {\nif (!holds) " + throwTypeErrorSource(message.str()) + "\n}\n"))))
            {
                return mlir::failure();
            }

            if (auto funcOp = lookupModuleSymbol<mlir_ts::FuncOp>(funcName))
            {
                funcOp.setPrivate();
                funcOp->setAttr("internal_linkage", builder.getUnitAttr());
                if (gpuProgram)
                {
                    funcOp->setAttr(GPU_DROPS_CALLS_ATTR_NAME, builder.getUnitAttr());
                }
            }
        }

        auto funcResult = resolveIdentifier(location, funcName, genContext);
        if (!funcResult)
        {
            return mlir::failure();
        }

        SmallVector<mlir::Value, 4> operands{holds};
        auto result = mlirGenCallExpression(location, funcResult, {}, operands, genContext);
        EXIT_IF_FAILED(result)
        return mlir::success();
    }

    // whether `node` calls, constructs, awaits, yields, iterates, or reads or writes an accessor
    bool MLIRGenImpl::runsCode(Node node)
    {
        auto found = loopWritesOf(node);
        return found->calls || llvm::any_of(found->fields, [&](auto &field) { return accessorNames.contains(field.getKey()); });
    }

    std::shared_ptr<LoopWritesOfNode> MLIRGenImpl::loopWritesOf(Node part)
    {
        auto &cached = loopWritesCache[static_cast<const void *>(part.operator->())];
        if (!cached.second)
        {
            stats.loopWriteWalks++;
            cached.first = part;
            cached.second = std::make_shared<LoopWritesOfNode>();
            collectLoopWrites(part, *cached.second, [&](Node target) { return placeOf(target); });
        }

        return cached.second;
    }

    // Where control joins: after an `if`, a `switch`, a `try`, a block, the right side of `&&` and the like, and in a
    // `catch` or a `finally`. `parts` are the code that may have run by then, in a scope of its own: a name it writes
    // was narrowed again in that scope only (renarrowAfterAssignment), and out of it the narrowed name still was the
    // value read before the write (`x = 5; if (c) { x = 7; } else { x = "no"; } print(x);` printed 5, #2091). From here
    // the name is the variable, of the type unnarrowWrittenInLoop says.
    void MLIRGenImpl::widenWrittenNames(mlir::Location location, llvm::ArrayRef<Node> parts, const GenContext &genContext)
    {
        llvm::StringMap<llvm::SmallVector<LoopWrite>> writes;
        llvm::SmallVector<std::shared_ptr<LoopWritesOfNode>> found;
        for (auto part : parts)
        {
            if (!part)
            {
                continue;
            }

            found.push_back(loopWritesOf(part));
            for (auto &[name, write] : found.back()->writes)
            {
                writes[name].push_back(write);
            }
        }

        auto isNarrowed = [&](StringRef name) {
            auto current = symbolTable.lookup(name);
            return current.first && (current.first.getDefiningOp<mlir_ts::SafeCastOp>()
                                     || (current.second && current.second->getNarrowedType()));
        };

        // A value's type here is what it was there, unless it is made of a name the parts declare (another variable
        // here), or of a narrowed one they write too (narrowed otherwise there).
        auto hasSameTypeHere = [&](StringRef written, Expression value) {
            auto same = true;
            collectNames(value, [&](StringRef name) {
                if (llvm::any_of(found, [&](auto &part) { return part->declared.contains(name); })
                    || (name != written && writes.count(name) && isNarrowed(name)))
                {
                    same = false;
                }
            });
            return same;
        };

        // the fields and elements written, and what is reached through a name written
        if (!narrowedPlaces.empty())
        {
            for (auto &part : found)
            {
                for (auto &[place, write] : part->placeWrites)
                {
                    forgetNarrowedPlaces(place, [&, &write = write](mlir::Type narrowedType) {
                        if (write.keepsType)
                        {
                            return true;
                        }

                        if (!write.value || !hasSameTypeHere("", write.value))
                        {
                            return false;
                        }

                        mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &) {});
                        auto writtenType = evaluate(write.value, genContext);
                        if (!writtenType)
                        {
                            return false;
                        }

                        writtenType = mth.wideStorageType(writtenType);
                        return writtenType == narrowedType
                               || (mth.isNumericType(writtenType) && isa<mlir_ts::NumberType>(narrowedType));
                    });
                }
            }

            for (auto &entry : writes)
            {
                forgetNarrowedPlaces(entry.getKey());
            }
        }

        for (auto &entry : writes)
        {
            auto name = entry.getKey();
            if (!symbolTable.count(name))
            {
                continue;
            }

            auto [current, currentVariable] = symbolTable.lookup(name);
            mlir::Value reference;
            mlir::Type narrowedType;
            if (auto safeCastOp = current ? current.getDefiningOp<mlir_ts::SafeCastOp>() : mlir_ts::SafeCastOp())
            {
                // (under each narrowing: one inside another's, an optional's value)
                if (auto loadOp = narrowedVariableLoad(current))
                {
                    reference = loadOp.getReference();
                    narrowedType = safeCastOp.getType();
                }
            }
            // a view made here before, or a generator's narrowed local
            else if (current && currentVariable && currentVariable->getNarrowedType() && isa<mlir_ts::RefType>(current.getType()))
            {
                reference = current;
                narrowedType = currentVariable->getNarrowedType();
            }

            if (!reference)
            {
                continue;
            }

            auto boxType = currentVariable && reference == current ? currentVariable->getBoxType() : mlir::Type();
            auto declaredType = boxType ? currentVariable->getNarrowedVariable()->getType()
                                        : mlir::cast<mlir_ts::RefType>(reference.getType()).getElementType();

            // the members it may have at the loop's head: those it is narrowed to and those the loop writes, each a
            // member of the union it is declared with
            auto declaredUnion = dyn_cast<mlir_ts::UnionType>(declaredType);
            llvm::SmallVector<mlir::Type> members;
            auto known = !!declaredUnion;
            auto add = [&](mlir::Type type) {
                auto typeUnion = dyn_cast<mlir_ts::UnionType>(type);
                auto typeMembers = typeUnion ? typeUnion.getTypes() : llvm::ArrayRef<mlir::Type>(type);
                for (auto member : typeMembers)
                {
                    if (!llvm::is_contained(declaredUnion.getTypes(), member))
                    {
                        known = false;
                        return;
                    }

                    if (!llvm::is_contained(members, member))
                    {
                        members.push_back(member);
                    }
                }
            };

            if (known)
            {
                add(narrowedType);
            }

            for (auto &write : entry.getValue())
            {
                if (!known)
                {
                    break;
                }

                if (write.keepsType)
                {
                    continue;
                }

                mlir::Type writtenType;
                if (write.value && hasSameTypeHere(name, write.value))
                {
                    // (a value the loop's own locals make is not resolved here: no error of it)
                    mlir::ScopedDiagnosticHandler diagHandler(builder.getContext(), [&](mlir::Diagnostic &) {});
                    writtenType = evaluate(write.value, genContext);
                }

                if (!writtenType)
                {
                    known = false;
                    break;
                }

                // (an integer is the union's number)
                auto givenType = knownAfterAssignment(declaredUnion, writtenType);
                add(givenType ? givenType : mth.wideStorageType(writtenType));
            }

            mlir::Type loopType = declaredType;
            if (known && members.size() < declaredUnion.getTypes().size())
            {
                loopType = members.size() == 1 ? members.front() : getUnionType(members);
            }

            // (declared into the symbol table as it is: declare() would give the variable's op the loop's debug scope)
            auto ownName = StringRef(name).copy(stringAllocator);
            auto view = std::make_shared<VariableDeclarationDOM>(ownName, loopType, location);
            view->setReadWriteAccess();
            if (loopType != declaredType)
            {
                view->setNarrowedType(loopType);
            }

            // (a generator's in a box, #2688)
            if (boxType)
            {
                view->setBoxType(boxType);
                view->setCaptureByValue();
                view->setNarrowedVariable(currentVariable->getNarrowedVariable());
            }

            symbolTable.insert(ownName, {reference, view});
        }
    }

    // A branch written without braces (`else for (const c of gen()) ...`) is a scope all the same:
    // what it registers to give back at the end of its block - an owned local such as a
    // generator's iterator, a `using` - belongs to the branch, whose region it is defined in, not
    // to the block around the `if`, whose end is outside that region (#458). A braced branch is a
    // Block and makes this scope itself.
    //
    // A loop's body written without braces (`for (...) if (c) continue;`) is made a scope here too,
    // and, as in mlirGen(Block), the loop's body scope: without one a `break` or `continue` found no
    // body to stop at and disposed and released the scopes around the loop.
    mlir::LogicalResult MLIRGenImpl::mlirGenBranchStatement(Statement statement, const GenContext &genContext)
    {
        if (statement == SyntaxKind::Block)
        {
            return mlirGen(statement, genContext);
        }

        auto location = loc(statement);

        GenContext branchContext(genContext);
        branchContext.parentBlockContext = &genContext;
        branchContext.isLoopBodyScope = genContext.isLoop;
        branchContext.loopBodyLabel = genContext.loopLabel;
        branchContext.isLoop = false;
        branchContext.labelledScopeLabel.clear();
        branchContext.isSwitchScope = false;
        endSwitchHoisting(branchContext);
        branchContext.isUnwindCleanupScope = false;
        stopHoistingAtLoopBody(genContext, branchContext);

        auto usingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
        branchContext.usingVars = usingVars.get();

        auto ownedVars = std::make_unique<SmallVector<mlir::Value>>();
        branchContext.ownedVars = ownedVars.get();
        takeLoopBodyCells(genContext, branchContext);

        EXIT_IF_FAILED(mlirGen(statement, branchContext));

        return mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &branchContext);
    }

    void MLIRGenImpl::narrowAfterLoop(Expression condition, Node initializer, Statement body, StringRef loopLabel,
                                      const GenContext &genContext)
    {
        if (!condition || condition == SyntaxKind::TrueKeyword || breaksOutOf(body, loopLabel))
        {
            return;
        }

        // (a name the loop declares is not the one of that name after it)
        if (initializer == SyntaxKind::VariableDeclarationList
            && (initializer.as<VariableDeclarationList>()->flags & NodeFlags::BlockScoped) != NodeFlags::None)
        {
            llvm::StringSet<> declared;
            for (auto declaration : initializer.as<VariableDeclarationList>()->declarations)
            {
                collectNames(declaration->name, [&](StringRef name) { declared.insert(name); });
            }

            auto ofLoop = false;
            collectNames(condition, [&](StringRef name) { ofLoop |= declared.contains(name); });
            if (ofLoop)
            {
                return;
            }
        }

        checkSafeCast(negated(condition), mlir::Value(), nullptr, genContext);
    }

    std::vector<std::string> MLIRGenImpl::namesWrittenBy(Node node)
    {
        std::vector<std::string> names;
        for (auto &[name, write] : loopWritesOf(node)->writes)
        {
            names.push_back(name);
        }

        return names;
    }

    // The variables from outside it that a block, or a `try` without a `catch`, writes: it came to its end, so each is what it
    // is known to be there (#2941)
    MLIRGenImpl::EndOfBlock MLIRGenImpl::writtenByBlock(Statement statement, const GenContext &genContext)
    {
        auto tryStatement = statement == SyntaxKind::TryStatement ? statement.as<TryStatement>() : TryStatement();
        auto block = tryStatement ? tryStatement->tryBlock : statement.as<ts::Block>();
        EndOfBlock end;
        // (a `finally` may store another)
        if (!genContext.funcOp || genContext.allocateVarsInContextThis
            || (tryStatement && (tryStatement->catchClause
                                 || (tryStatement->finallyBlock && !loopWritesOf(tryStatement->finallyBlock)->writes.empty()))))
        {
            return end;
        }

        end.block = static_cast<const void *>(block.operator->());
        auto writes = loopWritesOf(block);
        for (auto &[name, write] : writes->writes)
        {
            if (!writes->declared.contains(name) && llvm::none_of(end.types, [&](auto &known) { return known.first == name; }))
            {
                end.types.push_back({name, mlir::Type()});
            }
        }

        return end;
    }

    void MLIRGenImpl::narrowToEndOfBlock(mlir::Location location, const EndOfBlock &end, const GenContext &genContext)
    {
        for (auto &[name, type] : end.types)
        {
            if (type && !isa<mlir_ts::NullType, mlir_ts::UndefinedType>(type))
            {
                mergedAfterIf(location, name, type, {}, genContext, true);
            }
        }
    }

    // What follows a statement that came to its end: an `if` in it that leaves it otherwise had a false condition (#2937, #2938).
    // (the names it writes are widened after this)
    void MLIRGenImpl::narrowAfter(Statement statement, const GenContext &genContext, llvm::StringSet<> declared)
    {
        auto kind = (SyntaxKind)statement;
        if (kind == SyntaxKind::IfStatement)
        {
            auto ifStatement = statement.as<IfStatement>();
            auto ofBlock = false;
            collectNames(ifStatement->expression, [&](StringRef name) { ofBlock |= declared.contains(name); });
            if (!ofBlock && !ifStatement->elseStatement && statementAlwaysExits(ifStatement->thenStatement))
            {
                checkSafeCast(negated(ifStatement->expression), mlir::Value(), nullptr, genContext);
            }
        }
        else if (kind == SyntaxKind::LabeledStatement)
        {
            // (`$fin...` is the compiler's: its `break`s are not written)
            auto labelled = statement.as<LabeledStatement>();
            auto name = MLIRHelper::getName(labelled->label);
            if (!StringRef(name).starts_with("$fin") && !breaksOutOf(labelled->statement, name, false))
            {
                narrowAfter(labelled->statement, genContext, declared);
            }
        }
        else if (kind == SyntaxKind::TryStatement)
        {
            if (!statement.as<TryStatement>()->catchClause)
            {
                narrowAfter(statement.as<TryStatement>()->tryBlock, genContext, declared);
            }
        }
        else if (kind == SyntaxKind::Block)
        {
            auto block = statement.as<ts::Block>();
            for (auto inner : block->statements)
            {
                if (inner == SyntaxKind::VariableStatement)
                {
                    for (auto declaration : inner.as<VariableStatement>()->declarationList->declarations)
                    {
                        collectNames(declaration->name, [&](StringRef name) { declared.insert(name); });
                    }
                }
            }

            for (auto inner : block->statements)
            {
                narrowAfter(inner, genContext, declared);
            }
        }
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(DoStatement doStatementAST, const GenContext &genContext)
    {
        // (before the loop's scope: the name is the variable after the loop too)
        unnarrowWrittenInLoop(loc(doStatementAST), {doStatementAST->statement, doStatementAST->expression}, genContext);

        std::optional<SymbolTableScopeT> varScope;
        varScope.emplace(symbolTable);

        auto location = loc(doStatementAST);

        SmallVector<mlir::Type, 0> types;
        SmallVector<mlir::Value, 0> operands;

        auto doWhileOp = builder.create<mlir_ts::DoWhileOp>(location, types, operands);
        auto loopLabel = label;
        label = "";
        if (!loopLabel.empty())
        {
            doWhileOp->setAttr(LABEL_ATTR_NAME, builder.getStringAttr(loopLabel));
        }

        GenContext loopGenContext(genContext);
        loopGenContext.isLoop = true;
        loopGenContext.loopLabel = loopLabel;
        // an outer loop's copies are not this loop's to give back
        loopGenContext.loopCopyBack = nullptr;

        /*auto *cond =*/builder.createBlock(&doWhileOp.getCond(), {}, types);
        /*auto *body =*/builder.createBlock(&doWhileOp.getBody(), {}, types);

        // body in condition
        builder.setInsertionPointToStart(&doWhileOp.getBody().front());
        auto result2 = mlirGenBranchStatement(doStatementAST->statement, loopGenContext);
        EXIT_IF_FAILED(result2)
        // just simple return, as body in cond
        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointToStart(&doWhileOp.getCond().front());
        markTestedCondition(doStatementAST->expression);
        auto result = mlirGen(doStatementAST->expression, loopGenContext);
        EXIT_IF_FAILED(conditionHasValue(location, result))
        auto conditionValue = V(result);

        if (conditionValue.getType() != getBooleanType())
        {
            CAST(conditionValue, location, getBooleanType(), conditionValue, loopGenContext);
        }

        builder.create<mlir_ts::ConditionOp>(location, conditionValue, mlir::ValueRange{});

        builder.setInsertionPointAfter(doWhileOp);
        varScope.reset();
        if (!getStaticBoolean(V(result)))
        {
            narrowAfterLoop(doStatementAST->expression, Node(), doStatementAST->statement, loopLabel, genContext);
        }

        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(WhileStatement whileStatementAST, const GenContext &genContext)
    {
        // (before the loop's scope: the name is the variable after the loop too)
        unnarrowWrittenInLoop(loc(whileStatementAST), {whileStatementAST->expression, whileStatementAST->statement}, genContext);

        std::optional<SymbolTableScopeT> varScope;
        varScope.emplace(symbolTable);

        auto location = loc(whileStatementAST);

        SmallVector<mlir::Type, 0> types;
        SmallVector<mlir::Value, 0> operands;

        auto whileOp = builder.create<mlir_ts::WhileOp>(location, types, operands);
        auto loopLabel = label;
        label = "";
        if (!loopLabel.empty())
        {
            whileOp->setAttr(LABEL_ATTR_NAME, builder.getStringAttr(loopLabel));
        }

        GenContext loopGenContext(genContext);
        loopGenContext.isLoop = true;
        loopGenContext.loopLabel = loopLabel;
        // an outer loop's copies are not this loop's to give back
        loopGenContext.loopCopyBack = nullptr;

        /*auto *cond =*/builder.createBlock(&whileOp.getCond(), {}, types);
        /*auto *body =*/builder.createBlock(&whileOp.getBody(), {}, types);

        // condition
        builder.setInsertionPointToStart(&whileOp.getCond().front());
        markTestedCondition(whileStatementAST->expression);
        auto result = mlirGen(whileStatementAST->expression, loopGenContext);
        EXIT_IF_FAILED(conditionHasValue(location, result))
        auto conditionValue = V(result);

        // a condition known to be false: the body never runs and, as in mlirGen(IfStatement), is not
        // generated, so its narrowing cannot cast the tested value to a type it cannot have
        auto processBody = getStaticBoolean(conditionValue).value_or(true);

        if (conditionValue.getType() != getBooleanType())
        {
            CAST(conditionValue, location, getBooleanType(), conditionValue, loopGenContext);
        }

        builder.create<mlir_ts::ConditionOp>(location, conditionValue, mlir::ValueRange{});

        // body
        builder.setInsertionPointToStart(&whileOp.getBody().front());

        if (processBody)
        {
            // check if we do safe-cast here
            SymbolTableScopeT varScopeBody(symbolTable);
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
            checkSafeCast(whileStatementAST->expression, conditionValue, nullptr, loopGenContext);

            auto result2 = mlirGenBranchStatement(whileStatementAST->statement, loopGenContext);
            EXIT_IF_FAILED(result2)
        }

        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointAfter(whileOp);
        varScope.reset();
        if (!getStaticBoolean(V(result)))
        {
            narrowAfterLoop(whileStatementAST->expression, Node(), whileStatementAST->statement, loopLabel, genContext);
        }

        return mlir::success();
    }

    // Whether a `for (let i ...)` body needs an `i` of its own each iteration: a function made in it (an arrow, a
    // function expression, a class) may capture one, and nothing in it assigns one (so the loop's variable
    // still has the value the body's started with when the iteration ends).
    // `byValueOut`: a closure may take the iteration's value instead of its cell - every assignment comes before the
    // first closure in the body's text, in no closure and no loop nested in the body (so it runs once, before any
    // closure is made, in each iteration), and a closure made after sees the value it would read through the cell.
    static bool loopBodyNeedsPerIterationBindings(Node body, const llvm::StringSet<> &names, bool &assignedOut,
                                                  bool &byValueOut)
    {
        auto hasClosure = false;
        auto assigned = false;
        auto byValue = true;
        auto closureDepth = 0;
        auto loopDepth = 0;
        auto assignment = [&]() {
            assigned = true;
            if (hasClosure || closureDepth > 0 || loopDepth > 0)
            {
                byValue = false;
            }
        };
        auto isLoopName = [&](Node node) {
            while (node == SyntaxKind::ParenthesizedExpression)
            {
                node = node.as<ParenthesizedExpression>()->expression;
            }

            return node == SyntaxKind::Identifier && names.contains(MLIRHelper::getName(node.as<Identifier>()));
        };

        ts::FuncT<> visitNode;
        ts::ArrayFuncT<> visitArray;
        visitNode = [&](Node node) -> Node {
            if (!node)
            {
                return undefined;
            }

            auto closure = false;
            auto loop = false;
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::ClassExpression:
            case SyntaxKind::ClassDeclaration:
                closure = true;
                break;
            case SyntaxKind::ForStatement:
            case SyntaxKind::ForInStatement:
            case SyntaxKind::ForOfStatement:
            case SyntaxKind::WhileStatement:
            case SyntaxKind::DoStatement:
                loop = true;
                break;
            case SyntaxKind::BinaryExpression:
            {
                auto binary = node.as<BinaryExpression>();
                auto op = (SyntaxKind)binary->operatorToken;
                if (isAssignmentOperator(op) && isLoopName(binary->left))
                {
                    assignment();
                }

                break;
            }
            case SyntaxKind::PrefixUnaryExpression:
            {
                auto unary = node.as<PrefixUnaryExpression>();
                if ((unary->_operator == SyntaxKind::PlusPlusToken || unary->_operator == SyntaxKind::MinusMinusToken)
                    && isLoopName(unary->operand))
                {
                    assignment();
                }

                break;
            }
            case SyntaxKind::PostfixUnaryExpression:
            {
                auto unary = node.as<PostfixUnaryExpression>();
                if ((unary->_operator == SyntaxKind::PlusPlusToken || unary->_operator == SyntaxKind::MinusMinusToken)
                    && isLoopName(unary->operand))
                {
                    assignment();
                }

                break;
            }
            default:
                break;
            }

            closureDepth += closure ? 1 : 0;
            loopDepth += loop ? 1 : 0;
            ts::forEachChild(node, visitNode, visitArray);
            closureDepth -= closure ? 1 : 0;
            loopDepth -= loop ? 1 : 0;
            // (after its body: an assignment in the closure itself is in one, which closureDepth says)
            hasClosure = hasClosure || closure;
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
        // one the body assigns gives its value back to the loop's (GenContext::loopCopyBack); it was left to the
        // one variable, and every closure saw the loop's last value (3 3 3, TSLANG 176)
        assignedOut = assigned;
        byValueOut = byValue;
        return hasClosure;
    }

    // `for (let p = list; p !== null; p = p[1])`: may a variable of the loop be given what another place holds? Under -mm=own
    // it borrows that, and there is nothing of its own to give back. Only a value that is surely made anew is none: a
    // variable taken for an owner by mistake refuses a program that is right
    bool MLIRGenImpl::loopVariablesBorrow(ForStatement forStatementAST, const GenContext &genContext)
    {
        std::function<bool(Expression)> isFresh = [&](Expression value) {
            value = stripParentheses(value);
            switch ((SyntaxKind)value)
            {
            case SyntaxKind::NewExpression:
            case SyntaxKind::ArrayLiteralExpression:
            case SyntaxKind::ObjectLiteralExpression:
            case SyntaxKind::StringLiteral:
            case SyntaxKind::NoSubstitutionTemplateLiteral:
            case SyntaxKind::TemplateExpression:
            case SyntaxKind::NumericLiteral:
            case SyntaxKind::TrueKeyword:
            case SyntaxKind::FalseKeyword:
            case SyntaxKind::NullKeyword:
            case SyntaxKind::PrefixUnaryExpression:
            case SyntaxKind::PostfixUnaryExpression:
                return true;
            case SyntaxKind::Identifier:
                return value.as<Identifier>()->escapedText == S(UNDEFINED_NAME);
            case SyntaxKind::BinaryExpression:
                return value.as<BinaryExpression>()->operatorToken == SyntaxKind::PlusToken
                    || value.as<BinaryExpression>()->operatorToken == SyntaxKind::MinusToken;
            case SyntaxKind::ConditionalExpression:
                return isFresh(value.as<ConditionalExpression>()->whenTrue) && isFresh(value.as<ConditionalExpression>()->whenFalse);
            case SyntaxKind::CallExpression:
                // (`make(1)`; what `next(p)` or `o.first()` gives may be a part of what it was given)
                return value.as<CallExpression>()->expression == SyntaxKind::Identifier
                    && llvm::all_of(value.as<CallExpression>()->arguments, [&](Expression argument) { return isFresh(argument); });
            default:
                return false;
            }
        };

        llvm::StringSet<> names;
        for (auto declaration : forStatementAST->initializer.as<VariableDeclarationList>()->declarations)
        {
            // (the steps of a `for...of`'s iterator are the loop's)
            if (declaration->name == SyntaxKind::Identifier && MLIRHelper::getName(declaration->name).front() == '.')
            {
                continue;
            }

            if (declaration->initializer && !isFresh(declaration->initializer))
            {
                auto type = evaluate(declaration->initializer, genContext);
                if (!type || mth.ownsHeapMemory(loc(declaration), type))
                {
                    return true;
                }

                continue;
            }

            if (declaration->name == SyntaxKind::Identifier)
            {
                names.insert(MLIRHelper::getName(declaration->name));
            }
        }

        auto borrows = false;
        ts::visitPreorder(Node(forStatementAST), [&](Node node) {
            if (node == SyntaxKind::BinaryExpression)
            {
                auto assignment = node.as<BinaryExpression>();
                borrows |= assignment->operatorToken == SyntaxKind::EqualsToken && assignment->left == SyntaxKind::Identifier
                    && names.contains(MLIRHelper::getName(assignment->left.as<Identifier>())) && !isFresh(assignment->right);
            }

            return !borrows;
        });
        return borrows;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ForStatement forStatementAST, const GenContext &genContext)
    {
        // the loop's variables are given back by the block it is in; at the top level of a program there is none, and each
        // turn leaked what they held (#2685): as `{ for (...) ... }`
        if (!genContext.ownedVars && (compileOptions.memoryModel == MemoryModelRC || compileOptions.memoryModel == MemoryModelOwn)
            && forStatementAST->initializer == SyntaxKind::VariableDeclarationList
            && (forStatementAST->initializer.as<VariableDeclarationList>()->flags & NodeFlags::BlockScoped) != NodeFlags::None
            && !(compileOptions.memoryModel == MemoryModelOwn && loopVariablesBorrow(forStatementAST, genContext)))
        {
            NodeFactory nf(NodeFactoryFlags::None);
            NodeArray<Statement> statements;
            statements.push_back(forStatementAST);
            auto blockLabel = label;
            EXIT_IF_FAILED(mlirGen(nf.createBlock(statements), genContext))
            narrowAfterLoop(forStatementAST->condition, forStatementAST->initializer, forStatementAST->statement, blockLabel, genContext);
            return mlir::success();
        }

        // (before the loop's scope: the name is the variable after the loop too; again after the initializer below,
        // which may narrow it again - `for (p = head; ...)`)
        unnarrowWrittenInLoop(loc(forStatementAST),
                              {forStatementAST->initializer, forStatementAST->condition, forStatementAST->incrementor,
                               forStatementAST->statement},
                              genContext);

        std::optional<SymbolTableScopeT> varScope;
        varScope.emplace(symbolTable);

        auto location = loc(forStatementAST);

        // the loop's label, taken before the initializer: generating it can generate a loop of its own
        auto loopLabel = label;
        label = "";

        // initializer
        // TODO: why do we have ForInitialier
        if (isExpression(forStatementAST->initializer))
        {
            auto result = mlirGen(forStatementAST->initializer.as<Expression>(), genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(result)
            auto init = V(result);
            if (!init)
            {
                return mlir::failure();
            }
        }
        else if (forStatementAST->initializer == SyntaxKind::VariableDeclarationList)
        {
            auto result = mlirGen(forStatementAST->initializer.as<VariableDeclarationList>(), genContext);
            EXIT_IF_FAILED(result)
            if (failed(result))
            {
                return result;
            }
        }

        unnarrowWrittenInLoop(location, {forStatementAST->condition, forStatementAST->incrementor, forStatementAST->statement},
                              genContext);

        SmallVector<mlir::Type, 0> types;
        SmallVector<mlir::Value, 0> operands;

        auto forOp = builder.create<mlir_ts::ForOp>(location, types, operands);
        if (!loopLabel.empty())
        {
            forOp->setAttr(LABEL_ATTR_NAME, builder.getStringAttr(loopLabel));
        }

        GenContext loopGenContext(genContext);
        loopGenContext.isLoop = true;
        loopGenContext.loopLabel = loopLabel;
        // an outer loop's copies are not this loop's to give back
        loopGenContext.loopCopyBack = nullptr;

        /*auto *cond =*/builder.createBlock(&forOp.getCond(), {}, types);
        /*auto *body =*/builder.createBlock(&forOp.getBody(), {}, types);
        /*auto *incr =*/builder.createBlock(&forOp.getIncr(), {}, types);

        builder.setInsertionPointToStart(&forOp.getCond().front());
        markTestedCondition(forStatementAST->condition);
        auto result = mlirGen(forStatementAST->condition, loopGenContext);
        EXIT_IF_FAILED(result)
        // no value means no condition (`for (;;)`) only when there is none to generate
        if (forStatementAST->condition)
        {
            EXIT_IF_FAILED(conditionHasValue(location, result))
        }

        auto conditionValue = V(result);
        // the condition as written: a type guard's predicate is what narrows, and the boolean cast loses it
        auto testedValue = conditionValue;
        // a condition known to be false narrows nothing: as in mlirGen(IfStatement), narrowing would cast the
        // tested value to a type it cannot have
        auto narrowBody = conditionValue && getStaticBoolean(conditionValue).value_or(true);
        if (conditionValue)
        {
            // a truthiness test (`for (let n = head; n; n = n.next)`) is made a boolean as in mlirGen(WhileStatement)
            if (conditionValue.getType() != getBooleanType())
            {
                CAST(conditionValue, location, getBooleanType(), conditionValue, loopGenContext);
            }

            builder.create<mlir_ts::ConditionOp>(location, conditionValue, mlir::ValueRange{});
        }
        else
        {
            builder.create<mlir_ts::NoConditionOp>(location, mlir::ValueRange{});
        }

        // body
        builder.setInsertionPointToStart(&forOp.getBody().front());
        // A `for await` body is generated in the loop as any other: an `await` in it makes its own
        // async.execute and waits for it, so one iteration runs at a time (#498). Generated inside an
        // async.execute of its own, a `break` or `continue` in it had no loop in its region, and a
        // nested `for await` crashed the compiler (#502).
        {
            // the body sees the variable the condition narrows, as a `while` body does
            // (`for (; typeof v === "string"; v = 1) { v.length }`); the scope ends before the incrementor,
            // which assigns the variable as it is declared
            SymbolTableScopeT varScopeBody(symbolTable);
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
            if (narrowBody)
            {
                checkSafeCast(forStatementAST->condition, testedValue, nullptr, loopGenContext);
            }

            // `for (let i = 0; ...; i++) { fs.push(() => i); }`: each iteration has an `i` of its own (a new binding
            // per iteration, ECMAScript CreatePerIterationEnvironment), so each closure keeps the `i` of the
            // iteration it was made in. The body's `i` is a variable of its own, made from the loop's at its
            // start. Only a value-type variable (a number, a boolean...), and only when the body makes a closure
            // and nothing in it (its closures neither) assigns one, so the loop's needs no value back: every
            // closure saw the one `i`, which the loop had moved past (3 3 3, not 0 1 2).
            //
            // A closure captures the copy as a cell, which the iteration owns, and the copy is declared before the
            // body's scope exists: the body's scope lists it as its own (GenContext::loopBodyCells), or nothing
            // gives the cell back and every iteration leaks one.
            SmallVector<mlir::Value> perIterationCells;
            SmallVector<std::pair<mlir::Value, mlir::Value>> copyBack;
            GenContext bodyGenContext(loopGenContext);
            bodyGenContext.loopBodyCells = &perIterationCells;
            if (forStatementAST->initializer == SyntaxKind::VariableDeclarationList)
            {
                auto declarationList = forStatementAST->initializer.as<VariableDeclarationList>();
                auto isLet = (declarationList->flags & NodeFlags::Let) == NodeFlags::Let;
                llvm::StringSet<> names;
                if (isLet)
                {
                    for (auto declaration : declarationList->declarations)
                    {
                        if (declaration->name == SyntaxKind::Identifier)
                        {
                            names.insert(MLIRHelper::getName(declaration->name));
                        }
                    }
                }

                auto assignedInBody = false;
                auto byValue = false;
                // -mm=own: an `i` the body assigns is copied only when its closures can take its value (byValue), each
                // the value of the iteration it is made in (TSLANG 128); the copy goes back to the loop's variable
                // after them, which a cell a closure took would forbid (own's capture rule, user ruling 2026-11-13).
                // Else it stays the loop's one variable, as before.
                auto own = compileOptions.memoryModel == MemoryModelOwn;
                // (a variable left the loop's one under own is marked: OWN_LOOP_SHARED_BINDING_ATTR_NAME)
                auto markShared = [&](llvm::StringRef name) {
                    auto outer = symbolTable.lookup(name);
                    if (auto varOp = outer.first ? outer.first.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp())
                    {
                        varOp->setAttr(OWN_LOOP_SHARED_BINDING_ATTR_NAME, builder.getUnitAttr());
                    }
                };
                auto needsBindings = !names.empty() &&
                                     loopBodyNeedsPerIterationBindings(forStatementAST->statement, names, assignedInBody, byValue);
                if (needsBindings && own && assignedInBody && !byValue)
                {
                    for (auto &entry : names)
                    {
                        markShared(entry.getKey());
                    }
                }
                else if (needsBindings)
                {
                    if (assignedInBody)
                    {
                        bodyGenContext.loopCopyBack = &copyBack;
                        bodyGenContext.loopCopyBackLabel = loopGenContext.loopLabel;
                    }

                    for (auto &entry : names)
                    {
                        auto name = StringRef(entry.getKey()).copy(stringAllocator);
                        auto outer = symbolTable.lookup(name);
                        auto outerRefType = outer.first ? dyn_cast<mlir_ts::RefType>(outer.first.getType()) : mlir_ts::RefType();
                        // a reference (`for (let s = "a"; ...)`) is copied as the reference under a collector, as
                        // JavaScript copies it, and under rc with a count of its own (each closure saw the loop's last
                        // string, TSLANG 213); under own a copy would be one more owner (TSLANG 176)
                        // (not in a generator's next(), whose resume after a yield in the body would skip the copy's
                        // count: "operand does not dominate this use")
                        // ...and under own a string the body does not assign: the iteration's is a copy of the text of
                        // its own (strings are values), which a closure takes as it takes any local (TSLANG 128)
                        auto ownStringCopy = outerRefType && own && !assignedInBody &&
                                             isa<mlir_ts::StringType>(outerRefType.getElementType()) &&
                                             !loopGenContext.allocateVarsInContextThis;
                        auto copied = outerRefType && (mth.isValueType(outerRefType.getElementType())
                                                       || !compileOptions.tracksOwnership()
                                                       || (compileOptions.isRefCounted() && !loopGenContext.allocateVarsInContextThis)
                                                       || ownStringCopy);
                        // (a generator's that its closures take the value of: each has the iteration's without a copy, #2682)
                        if (outer.second && outer.second->getGeneratorField() && !outer.second->getCaptureByReference())
                        {
                            continue;
                        }

                        if (!outerRefType || !outer.second || !copied ||
                            (own && assignedInBody && !mth.isValueType(outerRefType.getElementType())))
                        {
                            if (own)
                            {
                                markShared(name);
                            }

                            continue;
                        }

                        auto elementType = outerRefType.getElementType();
                        mlir::Value current = builder.create<mlir_ts::LoadOp>(location, elementType, outer.first);
                        if (ownStringCopy)
                        {
                            auto copy = builder.create<mlir_ts::StringCopyOp>(location, elementType, current);
                            copy->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                            current = copy;
                        }

                        auto varDecl = std::make_shared<VariableDeclarationDOM>(name, elementType, location);
                        varDecl->setReadWriteAccess();
                        // ...and one the body does not assign, when it is a value: the iteration's copy never changes,
                        // so a closure that takes its value sees what one sharing its cell would. Sharing it, every
                        // closure made in an inner loop would own the one cell of this iteration, which own refuses
                        // ("'r' is moved inside a loop", #2472)
                        if (own && (assignedInBody || mth.isValueType(elementType)))
                        {
                            varDecl->setCaptureByValue();
                        }
                        auto inner = builder.create<mlir_ts::VariableOp>(
                            location, mlir_ts::RefType::get(elementType), current, builder.getBoolAttr(false),
                            builder.getIndexAttr(0));
                        // under rc the copy of a reference is an owned local, as a `let` is (takeOwnershipOfLocal):
                        // a count of its own, given back where the body ends (loopBodyCells), and an assignment in
                        // the body gives back the value it replaces
                        if (compileOptions.isRefCounted() && mth.ownsHeapMemory(location, elementType))
                        {
                            inner->setAttr(OWNED_LOCAL_ATTR_NAME, builder.getUnitAttr());
                            builder.create<mlir_ts::RetainSlotOp>(location, inner);
                        }
                        // ...and under own the copy of the text is the local's, as `let t = "a" + k` holds its value
                        else if (ownStringCopy)
                        {
                            inner->setAttr(OWNED_LOCAL_ATTR_NAME, builder.getUnitAttr());
                            inner->setAttr(OWNED_LOCAL_CONSUMED_ATTR_NAME, builder.getUnitAttr());
                            consumeOwnedReference(current);
                        }

                        declare(location, varDecl, inner, loopGenContext);
                        perIterationCells.push_back(inner);
                        copyBack.push_back({inner, outer.first});
                    }
                }
            }

            auto bodyResult = mlirGenBranchStatement(forStatementAST->statement, bodyGenContext);
            EXIT_IF_FAILED(bodyResult)

            // the end of the body: the copies' values go back, before the copies are given back
            if (bodyGenContext.loopCopyBack && !copyBack.empty())
            {
                auto *block = builder.getInsertionBlock();
                auto ended = !block->empty() && block->back().hasTrait<mlir::OpTrait::IsTerminator>();
                if (!ended)
                {
                    for (auto [inner, outer] : copyBack)
                    {
                        mlir::Operation *release = nullptr;
                        for (auto &op : *block)
                        {
                            auto releaseCell = dyn_cast<mlir_ts::ReleaseCellOp>(&op);
                            auto releaseSlot = dyn_cast<mlir_ts::ReleaseSlotOp>(&op);
                            if ((releaseCell && releaseCell.getSlot() == inner) || (releaseSlot && releaseSlot.getSlot() == inner))
                            {
                                release = &op;
                            }
                        }

                        mlir::OpBuilder::InsertionGuard guard(builder);
                        if (release)
                        {
                            builder.setInsertionPoint(release);
                        }

                        mlirGenLoopCopyBack(location, inner, outer);
                    }
                }
            }
        }

        builder.create<mlir_ts::ResultOp>(location);

        // increment
        builder.setInsertionPointToStart(&forOp.getIncr().front());
        renewLoopVariableBoxes(location, forStatementAST);
        if (forStatementAST->incrementor)
        {
            // it runs where the condition held: `for (let p: List = l; p !== null; p = p[1])` reads the
            // member there too. (One the body gives another value is read as it is declared)
            auto narrowStep = narrowBody && forStatementAST->condition;
            if (narrowStep)
            {
                auto written = false;
                FilterVisitorSkipFuncsAST<Identifier> namesVisitor(SyntaxKind::Identifier, [&](auto identifier) {
                    auto name = MLIRHelper::getName(identifier);
                    FilterVisitorAST<BinaryExpression> writesVisitor(SyntaxKind::BinaryExpression, [&](auto binary) {
                        SyntaxKind opCode = (SyntaxKind)binary->operatorToken;
                        auto assigns = opCode == SyntaxKind::EqualsToken || MLIRLogicHelper::isNeededToSaveData(opCode);
                        written = written
                            || (assigns && binary->left == SyntaxKind::Identifier
                                && MLIRHelper::getName(binary->left.template as<Identifier>()) == name);
                    });
                    writesVisitor.visit(forStatementAST->statement);
                });
                namesVisitor.visit(forStatementAST->condition);
                narrowStep = !written;
            }

            SymbolTableScopeT varScopeStep(symbolTable);
            SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
            if (narrowStep)
            {
                checkSafeCast(forStatementAST->condition, testedValue, nullptr, loopGenContext);
            }

            // (its error was dropped, and the loop had no step)
            auto stepResult = mlirGen(forStatementAST->incrementor, loopGenContext);
            EXIT_IF_FAILED(stepResult)
        }

        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointAfter(forOp);
        varScope.reset();
        if (testedValue && !getStaticBoolean(testedValue))
        {
            narrowAfterLoop(forStatementAST->condition, forStatementAST->initializer, forStatementAST->statement, loopLabel, genContext);
        }

        return mlir::success();
    }

    // A field of an object that may be missing from it, `a?: T`. (`a: T | undefined` is a key of it also while it is
    // undefined, and so is each field of a literal: #2886. The two are one type: told apart by the declaration)
    bool MLIRGenImpl::isOptionalField(mlir::Type type, StringRef key)
    {
        if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            type = objectType.getStorageType();
        }

        ArrayRef<mlir_ts::FieldInfo> fields;
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            fields = tupleType.getFields();
        }
        else if (auto storageType = dyn_cast<mlir_ts::ObjectStorageType>(type))
        {
            fields = storageType.getFields();
        }

        return llvm::any_of(fields, [&](const mlir_ts::FieldInfo &field) {
            auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
            return name && name.getValue() == key && isa<mlir_ts::OptionalType>(field.type) && isDeclaredOptionalField(name, field.type);
        });
    }

    // The keys `for...in` walks in a value of an object literal's or a tuple's type, in field order: a field's
    // name, an unnamed field's position ("0", "1", ...) and an accessor's name once for its get_/set_ pair.
    // False when the type has no fields known at compile time.
    bool MLIRGenImpl::forInFieldKeys(mlir::Type type, SmallVector<std::string> &keys, bool withSymbols)
    {
        // an expression that does not resolve has no type; the loop below reports it
        if (!type)
        {
            return false;
        }

        // a class's instance (`for (var x in this)` in a method): its fields, its bases' first, as the type has them -
        // methods are the prototype's, which for...in does not walk. It was read as an array ("Class member
        // 'length' can't be found", TSLANG 175).
        if (auto classType = dyn_cast<mlir_ts::ClassType>(type))
        {
            std::function<void(mlir::Type)> collect = [&](mlir::Type storage) {
                auto classStorageType = dyn_cast<mlir_ts::ClassStorageType>(storage);
                if (!classStorageType)
                {
                    return;
                }
                for (auto &field : keyOrderFields(classStorageType))
                {
                    if (isa<mlir_ts::ClassStorageType>(field.type))
                    {
                        collect(field.type);
                        continue;
                    }

                    auto name = dyn_cast_or_null<mlir::StringAttr>(field.id);
                    if (!name || name.getValue().starts_with("."))
                    {
                        continue;
                    }

                    // (`#field in x` asks for one that is no key, with symbols)
                    if (!withSymbols && !isKeyOfClass(classStorageType, field))
                    {
                        continue;
                    }

                    auto key = name.getValue().str();
                    if (std::find(keys.begin(), keys.end(), key) == keys.end())
                    {
                        keys.push_back(key);
                    }
                }
            };

            collect(classType.getStorageType());
            return true;
        }

        ArrayRef<mlir_ts::FieldInfo> fields;
        if (auto tupleType = dyn_cast<mlir_ts::TupleType>(type))
        {
            fields = tupleType.getFields();
        }
        else if (auto constTupleType = dyn_cast<mlir_ts::ConstTupleType>(type))
        {
            fields = constTupleType.getFields();
        }
        else if (auto objectType = dyn_cast<mlir_ts::ObjectType>(type))
        {
            if (auto storageType = dyn_cast<mlir_ts::ObjectStorageType>(objectType.getStorageType()))
            {
                fields = storageType.getFields();
            }
            else if (auto storageTuple = dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()))
            {
                fields = storageTuple.getFields();
            }
            else
            {
                return false;
            }
        }
        else
        {
            return false;
        }

        // `t: [name: string, age: number]` is an array, whose keys are "0" and "1": the names are the elements' labels, read
        // as fields too (USER RULING #1650). It was printed, and written by JSON.stringify, as an object (#2342). An
        // object literal has an object type of its own, where those are references
        if (objectTypesAreReferences && isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type) && isTupleOfElements(type))
        {
            for (auto index = 0u; index < fields.size(); index++)
            {
                keys.push_back(std::to_string(index));
            }

            return true;
        }

        for (auto [index, field] : llvm::enumerate(fields))
        {
            std::string key;
            if (auto name = dyn_cast_or_null<mlir::StringAttr>(field.id))
            {
                key = name.getValue().str();
                // (nor one named by a `Symbol("s")`, whose name is `Symbol(s)@<where>`, mlirGenSymbolCall; #1613)
                if (!withSymbols && isSymbolFieldName(key))
                {
                    continue;
                }

                // nor the hidden field an object literal's capturing accessors read their captures from (#2008, #2009)
                if (key == CAPTURED_NAME)
                {
                    continue;
                }

                // an accessor is a function field named get_x / set_x; a value field may be named so too
                auto isAccessor = isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(field.type)
                    && key.size() > 4 && (StringRef(key).starts_with("get_") || StringRef(key).starts_with("set_"));
                if (isAccessor)
                {
                    key = key.substr(4);
                }
            }
            else if (auto position = dyn_cast_or_null<mlir::IntegerAttr>(field.id))
            {
                key = std::to_string(position.getValue().getSExtValue());
            }
            else if (!field.id)
            {
                key = std::to_string(index);
            }
            else
            {
                // a symbol-named field (`[Symbol.iterator]`) is not walked by for...in
                continue;
            }

            if (std::find(keys.begin(), keys.end(), key) == keys.end())
            {
                keys.push_back(key);
            }
        }

        // integer-like keys first, ascending, then the rest in the order written, as JavaScript lists an object's keys
        // (`{ b: 2, a: 1, 10: "x", 2: "y" }` is "2", "10", "b", "a", #1835)
        auto isIndexKey = [](const std::string &key) {
            if (key.empty() || key.size() > 10 || (key.size() > 1 && key[0] == '0'))
            {
                return false;
            }

            return llvm::all_of(key, [](char c) { return c >= '0' && c <= '9'; }) && std::stoull(key) < 4294967295ull;
        };
        std::stable_sort(keys.begin(), keys.end(), [&](const std::string &left, const std::string &right) {
            auto leftIndex = isIndexKey(left);
            auto rightIndex = isIndexKey(right);
            if (leftIndex != rightIndex)
            {
                return leftIndex;
            }

            return leftIndex && std::stoull(left) < std::stoull(right);
        });

        return true;
    }

    // Two expressions that name the same place the same way: a name, `this`, or a chain of `.name`s on one
    // (`scene.things`, `this.items`). Anything else is not compared.
    static bool sameSimpleExpression(Node first, Node second)
    {
        while (first == SyntaxKind::ParenthesizedExpression)
        {
            first = first.as<ParenthesizedExpression>()->expression;
        }

        while (second == SyntaxKind::ParenthesizedExpression)
        {
            second = second.as<ParenthesizedExpression>()->expression;
        }

        if (first == SyntaxKind::Identifier && second == SyntaxKind::Identifier)
        {
            return MLIRHelper::getName(first.as<Identifier>()) == MLIRHelper::getName(second.as<Identifier>());
        }

        if (first == SyntaxKind::ThisKeyword && second == SyntaxKind::ThisKeyword)
        {
            return true;
        }

        if (first == SyntaxKind::PropertyAccessExpression && second == SyntaxKind::PropertyAccessExpression)
        {
            auto firstAccess = first.as<PropertyAccessExpression>();
            auto secondAccess = second.as<PropertyAccessExpression>();
            return firstAccess->name == SyntaxKind::Identifier && secondAccess->name == SyntaxKind::Identifier &&
                   MLIRHelper::getName(firstAccess->name.as<Identifier>()) ==
                       MLIRHelper::getName(secondAccess->name.as<Identifier>()) &&
                   sameSimpleExpression(firstAccess->expression, secondAccess->expression);
        }

        return false;
    }

    // #1848: is the key of `for (let k in a)` read only as the index of `a` itself - `scene.things[i]` in
    // `for (let i in scene.things)`? An array's or a string's element at 3 is the one at "3", so such a key need not
    // be made a string and read back as a number at each step (the ray tracer took 6-27x as long). Any other
    // appearance of its name - read as a value, assigned, captured by name in a shorthand, declared again, the name of
    // a property in a literal - keeps the string.
    static bool forInKeyOnlyIndexes(Node node, const std::string &key, Node iterated, const std::string &root)
    {
        if (!node)
        {
            return true;
        }

        if (node == SyntaxKind::Identifier)
        {
            return MLIRHelper::getName(node.as<Identifier>()) != key;
        }

        // a name declared again in the body that the iterated expression starts with (`const a = {...}` in a loop
        // over `a`): its `a[k]` is not the array iterated
        if (!root.empty() &&
            (node == SyntaxKind::VariableDeclaration || node == SyntaxKind::Parameter || node == SyntaxKind::BindingElement ||
             node == SyntaxKind::FunctionDeclaration || node == SyntaxKind::ClassDeclaration))
        {
            auto name = node == SyntaxKind::VariableDeclaration ? node.as<VariableDeclaration>()->name.as<Node>()
                        : node == SyntaxKind::Parameter       ? node.as<ParameterDeclaration>()->name.as<Node>()
                        : node == SyntaxKind::BindingElement  ? node.as<BindingElement>()->name.as<Node>()
                        : node == SyntaxKind::FunctionDeclaration ? node.as<FunctionDeclaration>()->name.as<Node>()
                                                                  : node.as<ClassDeclaration>()->name.as<Node>();
            if (name == SyntaxKind::Identifier && MLIRHelper::getName(name.as<Identifier>()) == root)
            {
                return false;
            }
        }

        // `a[k]`: the key as the index of the very thing iterated
        if (node == SyntaxKind::ElementAccessExpression)
        {
            auto access = node.as<ElementAccessExpression>();
            auto index = access->argumentExpression;
            if (index == SyntaxKind::Identifier && MLIRHelper::getName(index.as<Identifier>()) == key &&
                sameSimpleExpression(access->expression, iterated))
            {
                return forInKeyOnlyIndexes(access->expression, key, iterated, root);
            }
        }

        // `o.k` names a property, not the key
        if (node == SyntaxKind::PropertyAccessExpression)
        {
            return forInKeyOnlyIndexes(node.as<PropertyAccessExpression>()->expression, key, iterated, root);
        }

        auto only = true;
        ts::FuncT<> visitNode = [&](Node child) -> Node {
            only = only && forInKeyOnlyIndexes(child, key, iterated, root);
            return undefined;
        };
        ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> children) -> Node {
            for (auto child : children)
            {
                only = only && forInKeyOnlyIndexes(child, key, iterated, root);
            }

            return undefined;
        };
        ts::forEachChild(node, visitNode, visitArray);
        return only;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ForInStatement forInStatementAST, const GenContext &genContext)
    {
        SymbolTableScopeT varScope(symbolTable);

        auto location = loc(forInStatementAST);

        NodeFactory nf(NodeFactoryFlags::None);

        // An object literal or a tuple has no keys to find at run time: its fields are known from its type, so the
        // loop is made for each of them, with the key a string literal, so that `obj[key]` in the body is that
        // field, of its own type:
        //   for (let .i = 0; .i < N; .i++) { if (.i == 0) { const key = "a"; body } else if (.i == 1) { ... } }
        // The loop is still a loop, so `break` and `continue` keep their meaning.
        SmallVector<std::string> fieldKeys;
        auto iteratedType = evaluate(forInStatementAST->expression, genContext);
        // `for (k in undefined)` (`null`, a call that returns nothing or never returns) has no keys: the expression
        // runs, and the body never does, as in JavaScript. It read `length` of the undefined value (#1490)
        // (a call that gives no value has no type to evaluate)
        auto noValueCall = !iteratedType && stripParentheses(forInStatementAST->expression) == SyntaxKind::CallExpression;
        if (noValueCall
            || (iteratedType
                && isa<mlir_ts::UndefinedType, mlir_ts::VoidType, mlir_ts::NullType, mlir_ts::NeverType>(iteratedType)))
        {
            auto iterated = mlirGen(forInStatementAST->expression, genContext);
            EXIT_IF_FAILED(iterated)
            if (noValueCall && V(iterated))
            {
                emitError(loc(forInStatementAST->expression)) << TSLANG_CODE(20709) << "the type of the value 'for...in' walks is not known";
                return mlir::failure();
            }

            return mlir::success();
        }

        // an enum (`for (const k in Dir)`): the keys of the object JavaScript makes of it, as Object.keys gives them -
        // `for (const k of ["0", "1", "Red", "Green"])`. It read `length` of the enum (#1850)
        if (auto enumType = dyn_cast_if_present<mlir_ts::EnumType>(iteratedType))
        {
            SmallVector<std::pair<std::string, mlir::Attribute>> entries;
            enumKeysAndValues(enumType, entries);
            NodeArray<Expression> keys;
            for (auto &entry : entries)
            {
                auto key = nf.createStringLiteral(convertUTF8toWide(entry.first));
                key->pos = forInStatementAST->expression->pos;
                key->_end = forInStatementAST->expression->_end;
                keys.push_back(key);
            }

            auto keysLiteral = nf.createArrayLiteralExpression(keys, false);
            keysLiteral->pos = forInStatementAST->expression->pos;
            keysLiteral->_end = forInStatementAST->expression->_end;
            auto forOf = nf.createForOfStatement(undefined, forInStatementAST->initializer, keysLiteral, forInStatementAST->statement);
            forOf->pos = forInStatementAST->pos;
            forOf->_end = forInStatementAST->_end;
            forOf->parent = forInStatementAST->parent;
            return mlirGen(forOf.as<Statement>(), genContext);
        }

        // a dictionary that may be missing, read from another (`for (const m in g["a"])`): `const d = g["a"]; if (d !==
        // undefined) for (const m in d) ...`; a missing one has no keys (#1699)
        if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(iteratedType);
            optionalType
            && ((dictionaryClassInfoOf(optionalType.getElementType(), genContext)
                 && forInStatementAST->expression != SyntaxKind::Identifier)
                // (an object of known fields, read from a dictionary, #2227)
                || isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType, mlir_ts::ClassType>(optionalType.getElementType())
                       && !dictionaryClassInfoOf(optionalType.getElementType(), genContext)))
        {
            auto placed = [&](auto made) {
                made->pos = forInStatementAST->expression->pos;
                made->_end = forInStatementAST->expression->_end;
                return made;
            };
            auto dictionaryName = placed(nf.createIdentifier(S(".dictionary")));
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(placed(nf.createVariableDeclaration(dictionaryName, undefined, undefined, forInStatementAST->expression)));
            auto overDictionary = nf.createForInStatement(forInStatementAST->initializer, dictionaryName, forInStatementAST->statement);
            overDictionary->pos = forInStatementAST->pos;
            overDictionary->_end = forInStatementAST->_end;
            overDictionary->parent = forInStatementAST->parent;
            auto isThere = placed(nf.createBinaryExpression(dictionaryName, nf.createToken(SyntaxKind::ExclamationEqualsEqualsToken),
                                                            nf.createIdentifier(S(UNDEFINED_NAME))));
            NodeArray<ts::Statement> statements;
            statements.push_back(placed(nf.createVariableStatement(
                undefined, placed(nf.createVariableDeclarationList(declarations, NodeFlags::Const)))));
            statements.push_back(placed(nf.createIfStatement(isThere, overDictionary, undefined)));
            return mlirGen(placed(nf.createBlock(statements)), genContext);
        }

        // ...held by a variable (`for (const k in v)` of a `v: Record<string, T> | undefined`): `if (v !== undefined) for (...)`,
        // where the variable is the dictionary. JSON.stringify of a record of records wrote {} for each (#2333)
        if (auto optionalType = dyn_cast_or_null<mlir_ts::OptionalType>(iteratedType);
            optionalType && dictionaryClassInfoOf(optionalType.getElementType(), genContext)
            && forInStatementAST->expression == SyntaxKind::Identifier && narrowedForInPosition != (int)forInStatementAST->pos)
        {
            auto placed = [&](auto made) {
                made->pos = forInStatementAST->expression->pos;
                made->_end = forInStatementAST->expression->_end;
                return made;
            };
            MLIRValueGuard<int> narrowedGuard(narrowedForInPosition);
            narrowedForInPosition = (int)forInStatementAST->pos;
            auto isThere = placed(nf.createBinaryExpression(forInStatementAST->expression,
                                                            nf.createToken(SyntaxKind::ExclamationEqualsEqualsToken),
                                                            nf.createIdentifier(S(UNDEFINED_NAME))));
            return mlirGen(placed(nf.createIfStatement(isThere, forInStatementAST, undefined)).template as<Statement>(), genContext);
        }

        // An `any` holds a value whose keys are known only at run time: its keys adapter lists them
        // (ANY_KEYS_OP_KEYS), and the loop is `for (key of <those keys>) body`. The keys are read once, before the
        // first turn, as JavaScript reads them; the body reads `x[key]` through the adapter too.
        // A dictionary's keys are its entries', listed by it (`keys`), in the order they were added.
        auto dictionary = iteratedType && dictionaryClassInfoOf(iteratedType, genContext);
        // So is the object an interface value holds: its keys, not the interface's alone (it was taken for an array, #1663).
        auto interfaceValue = iteratedType && isInterfaceOrMissing(iteratedType);
        if (interfaceValue && compileOptions.memoryModel == MemoryModelOwn)
        {
            emitError(location) << TSLANG_CODE(20710) << "'for...in' of a value of type '" << to_print(iteratedType)
                                << "' is not supported under -mm=own: the keys are those of the object it holds, known at run time only";
            return mlir::failure();
        }

        if (iteratedType && (isa<mlir_ts::AnyType, mlir_ts::UnknownType>(iteratedType) || isBoxedObject(iteratedType)
                             || interfaceValue || dictionary || isUnionOfClasses(iteratedType, genContext)))
        {
            auto iteratedLocation = loc(forInStatementAST->expression);
            auto iterated = mlirGen(forInStatementAST->expression, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(iterated)
            auto iteratedValue = V(iterated);
            ValueOrLogicalResult keys(mlir::failure());
            if (dictionary)
            {
                SmallVector<mlir::Value, 4> noOperands;
                keys = mlirGenDictionaryCall(iteratedLocation, iteratedValue, "keys", noOperands, genContext);
            }
            else
            {
                if (!isa<mlir_ts::AnyType>(iteratedValue.getType()))
                {
                    CAST(iteratedValue, iteratedLocation, getAnyType(), iteratedValue, genContext);
                }

                auto noKey = builder.create<mlir_ts::UndefOp>(iteratedLocation, getUndefinedType());
                keys = mlirGenAnyKey(iteratedLocation, iteratedValue, noKey, ANY_KEYS_OP_KEYS, genContext);
            }

            EXIT_IF_FAILED_OR_NO_VALUE(keys)

            auto keysName = StringRef(".for_in_keys");
            auto keysDeclaration = std::make_shared<VariableDeclarationDOM>(keysName, V(keys).getType(), iteratedLocation);
            declare(iteratedLocation, keysDeclaration, V(keys), genContext);

            auto forOf = nf.createForOfStatement(undefined, forInStatementAST->initializer, nf.createIdentifier(S(".for_in_keys")),
                                                 forInStatementAST->statement);
            forOf->pos = forInStatementAST->pos;
            forOf->_end = forInStatementAST->_end;
            forOf->parent = forInStatementAST->parent;
            return mlirGen(forOf.as<Statement>(), genContext);
        }

        // An object of one of several shapes (`{ a: number } | { b: string }`, the element of `[{ a: 1 }, { b: "x" }]`): the
        // loop of the shape it is, told by the union's tag, with the name narrowed to it - so the keys are that shape's, in
        // its order, and `obj[key]` is of the field's own type (#1569)
        if (auto unionType = dyn_cast_if_present<mlir_ts::UnionType>(iteratedType);
            unionType && llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                return isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ObjectType>(member); })
            && isUnionToldApartByTag(location, unionType, false, true))
        {
            auto walked = stripParentheses(forInStatementAST->expression);
            auto iterated = mlirGen(walked, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(iterated)
            auto iteratedValue = V(iterated);
            // not a name: the body can't ask for it either, the loop walks a constant of it
            if (walked != SyntaxKind::Identifier && walked != SyntaxKind::PropertyAccessExpression)
            {
                auto objectName = StringRef(".for_in_object");
                declare(location, std::make_shared<VariableDeclarationDOM>(objectName, iteratedValue.getType(), location), iteratedValue, genContext);
                walked = nf.createIdentifier(S(".for_in_object"));
            }

            auto tag = builder.create<mlir_ts::GetTypeInfoFromUnionOp>(location, getStringType(), iteratedValue);
            llvm::SmallDenseSet<uint32_t> walkedLayouts;
            for (auto member : unionType.getTypes())
            {
                // a number, a boolean, null or undefined has no keys
                if (mth.isNumericType(member) || isa<mlir_ts::BooleanType, mlir_ts::NullType, mlir_ts::UndefinedType>(member))
                {
                    continue;
                }

                // (nor is one of the same fields as another walked again: `{ t: "op", v: string } | { t: "id", v: string }`, #3110)
                if (!walkedLayouts.insert(TypeOfOpHelper::layoutIdOf(TypeOfOpHelper::typeOfBaseType(member))).second)
                {
                    continue;
                }

                auto holds = builder.create<mlir_ts::IsTypeTagOfOp>(location, getBooleanType(), tag, mlir::TypeAttr::get(member));
                auto ifOp = builder.create<mlir_ts::IfOp>(location, holds, false);
                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                {
                    SymbolTableScopeT memberScope(symbolTable);
                    SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
                    EXIT_IF_FAILED(addSafeCastStatement(walked, member, false, nullptr, genContext))

                    auto memberForIn = nf.createForInStatement(forInStatementAST->initializer, walked, forInStatementAST->statement);
                    memberForIn->pos = forInStatementAST->pos;
                    memberForIn->_end = forInStatementAST->_end;
                    memberForIn->parent = forInStatementAST->parent;
                    NodeArray<ts::Statement> statements;
                    statements.push_back(memberForIn);
                    auto memberBlock = nf.createBlock(statements);
                    memberBlock->internalFlags |= InternalFlags::ForInFieldCopy;
                    EXIT_IF_FAILED(mlirGenBranchStatement(memberBlock, genContext))
                }

                builder.setInsertionPointAfter(ifOp);
            }

            return mlir::success();
        }

        // `for (const k in shape)` of a `shape: Shape` that may be a Circle, which has keys of its own (#3067): the loop of the
        // fields known from the type where the object is of that class itself, of the keys found at run time where it is not.
        // (the flag marks the first of the two, made here)
        if (auto classType = dyn_cast_if_present<mlir_ts::ClassType>(iteratedType);
            classType && (forInStatementAST->internalFlags & InternalFlags::ForInFieldCopy) != InternalFlags::ForInFieldCopy
            && mayHoldSubclass(classType))
        {
            requestMemberTable(classType);
            auto walked = stripParentheses(forInStatementAST->expression);
            auto iterated = mlirGen(walked, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(iterated)
            auto iteratedValue = V(iterated);
            if (walked != SyntaxKind::Identifier && walked != SyntaxKind::ThisKeyword && walked != SyntaxKind::PropertyAccessExpression)
            {
                declare(location, std::make_shared<VariableDeclarationDOM>(StringRef(".for_in_object"), iteratedValue.getType(), location),
                        iteratedValue, genContext);
                walked = nf.createIdentifier(S(".for_in_object"));
            }

            auto isOfClass = mlirGenIsOfClassItself(location, iteratedValue, classType, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(isOfClass)

            auto loopOver = [&](Expression object, bool ofClassItself) {
                auto forIn = nf.createForInStatement(forInStatementAST->initializer, object, forInStatementAST->statement);
                forIn->pos = forInStatementAST->pos;
                forIn->_end = forInStatementAST->_end;
                forIn->parent = forInStatementAST->parent;
                forIn->internalFlags |= ofClassItself ? InternalFlags::ForInFieldCopy : InternalFlags::None;
                NodeArray<ts::Statement> statements;
                statements.push_back(forIn);
                auto block = nf.createBlock(statements);
                // (what its body makes, an arrow function, is its own: the other loop makes another)
                block->internalFlags |= ofClassItself ? InternalFlags::None : InternalFlags::ForInFieldCopy;
                SymbolTableScopeT loopScope(symbolTable);
                SafeTypesMapScopeT safeTypesMapScope(safeTypesMap);
                return mlirGenBranchStatement(block, genContext);
            };

            auto ifOp = builder.create<mlir_ts::IfOp>(location, V(isOfClass), true);
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
            EXIT_IF_FAILED(loopOver(walked, true))

            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            auto asAny = nf.createAsExpression(walked, nf.createToken(SyntaxKind::AnyKeyword));
            asAny->pos = forInStatementAST->expression->pos;
            asAny->_end = forInStatementAST->expression->_end;
            EXIT_IF_FAILED(loopOver(asAny, false))

            builder.setInsertionPointAfter(ifOp);
            return mlir::success();
        }

        if (forInFieldKeys(iteratedType, fieldKeys))
        {
            auto _i = nf.createIdentifier(S(".i"));
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(nf.createVariableDeclaration(_i, undefined, undefined, nf.createNumericLiteral(S("0"))));

            auto _o = nf.createIdentifier(S(".o"));
            auto objectVar = nf.createVariableDeclaration(_o, undefined, undefined, forInStatementAST->expression);
            objectVar->internalFlags |= InternalFlags::ForceConstRef;
            declarations.push_back(objectVar);

            auto initVars = nf.createVariableDeclarationList(declarations, NodeFlags::Let);

            auto count = nf.createNumericLiteral(stows(std::to_string(fieldKeys.size())));
            auto cond = nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::LessThanToken), count);
            auto incr = nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::PlusPlusToken), _i);

            // the key: the loop's own `const key` / `let key`, or a variable declared before the loop
            auto initializer = forInStatementAST->initializer;
            auto keyStatement = [&](std::string key) -> ts::Statement {
                auto keyLiteral = nf.createStringLiteral(stows(key));
                if (initializer == SyntaxKind::VariableDeclarationList)
                {
                    auto declList = initializer.as<VariableDeclarationList>();
                    auto declared = declList->declarations.front();
                    NodeArray<VariableDeclaration> keyDeclarations;
                    keyDeclarations.push_back(
                        nf.createVariableDeclaration(declared->name, undefined, declared->type, keyLiteral));
                    return nf.createVariableStatement(
                        undefined, nf.createVariableDeclarationList(keyDeclarations, declList->flags));
                }

                return nf.createExpressionStatement(nf.createBinaryExpression(
                    initializer.as<Expression>(), nf.createToken(SyntaxKind::EqualsToken), keyLiteral));
            };

            ts::Statement chain = undefined;
            for (auto index = (int)fieldKeys.size() - 1; index >= 0; index--)
            {
                NodeArray<ts::Statement> statements;
                statements.push_back(keyStatement(fieldKeys[index]));
                statements.push_back(forInStatementAST->statement);
                auto isThisField = nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::EqualsEqualsEqualsToken),
                                                             nf.createNumericLiteral(stows(std::to_string(index))));
                // (`key?: T`: only where the object has it)
                if (isOptionalField(iteratedType, fieldKeys[index]))
                {
                    isThisField = nf.createBinaryExpression(
                        isThisField, nf.createToken(SyntaxKind::AmpersandAmpersandToken),
                        nf.createBinaryExpression(
                            nf.createElementAccessExpression(_o, nf.createStringLiteral(stows(fieldKeys[index]))),
                            nf.createToken(SyntaxKind::ExclamationEqualsEqualsToken), nf.createIdentifier(S(UNDEFINED_NAME))));
                }

                auto fieldBlock = nf.createBlock(statements);
                fieldBlock->internalFlags |= InternalFlags::ForInFieldCopy;
                chain = nf.createIfStatement(isThisField, fieldBlock, chain);
            }

            NodeArray<ts::Statement> body;
            if (chain)
            {
                body.push_back(chain);
            }

            return mlirGen(nf.createForStatement(initVars, cond, incr, nf.createBlock(body)), genContext);
        }

        // init
        NodeArray<VariableDeclaration> declarations;
        auto _i = nf.createIdentifier(S(".i"));
        declarations.push_back(nf.createVariableDeclaration(_i, undefined, undefined, nf.createNumericLiteral(S("0"))));

        auto _a = nf.createIdentifier(S(".a"));
        auto arrayVar = nf.createVariableDeclaration(_a, undefined, undefined, forInStatementAST->expression);
        arrayVar->internalFlags |= InternalFlags::ForceConstRef;
        declarations.push_back(arrayVar);

        auto initVars = nf.createVariableDeclarationList(declarations, NodeFlags::Let);

        // condition
        // auto cond = nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::LessThanToken),
        // nf.createCallExpression(nf.createIdentifier(S("#_last_field")), undefined, NodeArray<Expression>(_a)));
        auto cond = nf.createBinaryExpression(_i, nf.createToken(SyntaxKind::LessThanToken),
                                              nf.createPropertyAccessExpression(_a, nf.createIdentifier(S(LENGTH_FIELD_NAME))));

        // incr
        auto incr = nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::PlusPlusToken), _i);

        // block
        NodeArray<ts::Statement> statements;

        // `for (let k in a)` declares the key; `for (k in a)` assigns a variable declared before the loop. The key is
        // a string, as in JavaScript: `k + 1` of the first is "01", and `k === "1"` is true of the second (#1792)
        Expression key = nf.createBinaryExpression(nf.createStringLiteral(S("")), nf.createToken(SyntaxKind::PlusToken), _i);
        auto initializer = forInStatementAST->initializer;
        // ...unless the loop's own key is only ever the index of the array or string iterated: then it is the index
        // itself (#1848)
        if (initializer == SyntaxKind::VariableDeclarationList && iteratedType &&
            isa<mlir_ts::ArrayType, mlir_ts::ConstArrayType, mlir_ts::StringType>(iteratedType))
        {
            auto declarations = initializer.as<VariableDeclarationList>()->declarations;
            auto name = declarations.size() == 1 ? declarations.front()->name.as<Node>() : Node();
            // (the name the iterated expression starts with: `scene` of `scene.things`; none for `this.items`)
            Node root = forInStatementAST->expression;
            while (root == SyntaxKind::ParenthesizedExpression || root == SyntaxKind::PropertyAccessExpression)
            {
                root = root == SyntaxKind::ParenthesizedExpression ? root.as<ParenthesizedExpression>()->expression
                                                                   : root.as<PropertyAccessExpression>()->expression;
            }

            auto rootName = root == SyntaxKind::Identifier ? MLIRHelper::getName(root.as<Identifier>()) : std::string();
            if (name == SyntaxKind::Identifier &&
                forInKeyOnlyIndexes(forInStatementAST->statement, MLIRHelper::getName(name.as<Identifier>()),
                                    forInStatementAST->expression, rootName))
            {
                key = _i;
            }
        }

        if (initializer == SyntaxKind::VariableDeclarationList)
        {
            auto varDeclList = initializer.as<VariableDeclarationList>();
            varDeclList->declarations.front()->initializer = key;
            statements.push_back(nf.createVariableStatement(undefined, varDeclList));
        }
        else
        {
            statements.push_back(nf.createExpressionStatement(
                nf.createBinaryExpression(initializer.as<Expression>(), nf.createToken(SyntaxKind::EqualsToken), key)));
        }

        statements.push_back(forInStatementAST->statement);
        auto block = nf.createBlock(statements);

        // final For statement
        auto forStatNode = nf.createForStatement(initVars, cond, incr, block);

        return mlirGen(forStatNode, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ForOfStatement forOfStatementAST, const GenContext &genContext)
    {
        auto location = loc(forOfStatementAST);

        // -mm=own: `for (const q of [1, 2]) { ... }` in a generator: the array is a `const` of its own first, which the
        // generator's state holds, and the loop is one over a local, below (#2111)
        if (compileOptions.memoryModel == MemoryModelOwn && genContext.allocateVarsInContextThis && !forOfStatementAST->awaitModifier
            && stripParentheses(forOfStatementAST->expression) == SyntaxKind::ArrayLiteralExpression
            && !stripParentheses(forOfStatementAST->expression).as<ArrayLiteralExpression>()->elements.empty())
        {
            NodeFactory nf(NodeFactoryFlags::None);
            // (named by its place: two loops one after the other are two arrays)
            auto literal = stripParentheses(forOfStatementAST->expression);
            auto _l = nf.createIdentifier(stows(".l" + std::to_string((int)literal->pos)));
            NodeArray<VariableDeclaration> literalDeclarations;
            literalDeclarations.push_back(nf.createVariableDeclaration(_l, undefined, undefined, literal));
            auto literalStatement =
                nf.createVariableStatement(undefined, nf.createVariableDeclarationList(literalDeclarations, NodeFlags::Const));
            for (Node node : std::initializer_list<Node>{_l, literalDeclarations.front(), literalStatement})
            {
                node->pos = literal->pos;
                node->_end = literal->_end;
            }

            SymbolTableScopeT literalScope(symbolTable);
            auto loopLabel = label;
            label = "";
            if (mlir::failed(mlirGen(literalStatement.as<Statement>(), genContext)))
            {
                return mlir::failure();
            }

            label = loopLabel;
            auto forOfLocal = nf.createForOfStatement(undefined, forOfStatementAST->initializer, _l, forOfStatementAST->statement);
            forOfLocal->pos = forOfStatementAST->pos;
            forOfLocal->_end = forOfStatementAST->_end;
            return mlirGen(forOfLocal, genContext);
        }

        // -mm=own: `for (const s of this.items) yield s` in a generator kept the field's array in the generator's
        // state across its yields, a borrow of a field stored (TSLANG 158). The field is read again at each step,
        // `for (let .i = 0; .i < this.items.length; .i++) { const s = this.items[.i]; ... }` (USER RULING 2026-11-24:
        // own only; a field assigned during the loop is followed, which JavaScript's for-of would not).
        if (compileOptions.memoryModel == MemoryModelOwn && genContext.allocateVarsInContextThis &&
            !forOfStatementAST->awaitModifier)
        {
            auto iterated = stripParentheses(forOfStatementAST->expression);
            auto root = iterated;
            while (root == SyntaxKind::PropertyAccessExpression)
            {
                root = stripParentheses(root.as<PropertyAccessExpression>()->expression);
            }

            // (and a local of the generator, which its state holds too: the loop's own name for it was a second holder of the
            // array, #2111. Not one the loop assigns: JavaScript walks the array the loop began with)
            auto ofLocal = false;
            if (iterated == SyntaxKind::Identifier)
            {
                auto localName = MLIRHelper::getName(iterated.as<Identifier>());
                auto declared = symbolTable.count(localName) ? symbolTable.lookup(localName).second : VariableDeclarationDOM::TypePtr();
                llvm::StringSet<> assignedNames;
                assignedNamesOf(forOfStatementAST->statement, assignedNames, nullptr);
                ofLocal = declared && declared->getGeneratorField() && !assignedNames.contains(localName);
            }

            auto iteratedType = ofLocal || iterated == SyntaxKind::PropertyAccessExpression && root == SyntaxKind::ThisKeyword
                                    ? evaluate(iterated, genContext)
                                    : mlir::Type();
            if (iteratedType && isa<mlir_ts::ArrayType>(iteratedType))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto _i = nf.createIdentifier(S(".i"));
                NodeArray<VariableDeclaration> declarations;
                declarations.push_back(nf.createVariableDeclaration(_i, undefined, undefined, nf.createNumericLiteral(S("0"))));
                auto initVars = nf.createVariableDeclarationList(declarations, NodeFlags::Let);
                auto cond = nf.createBinaryExpression(
                    _i, nf.createToken(SyntaxKind::LessThanToken),
                    nf.createPropertyAccessExpression(iterated, nf.createIdentifier(S(LENGTH_FIELD_NAME))));
                auto incr = nf.createPrefixUnaryExpression(nf.createToken(SyntaxKind::PlusPlusToken), _i);
                auto element = nf.createElementAccessExpression(iterated, _i);

                NodeArray<ts::Statement> statements;
                auto initializer = forOfStatementAST->initializer;
                if (initializer == SyntaxKind::VariableDeclarationList)
                {
                    auto declList = initializer.as<VariableDeclarationList>();
                    auto declared = declList->declarations.front();
                    NodeArray<VariableDeclaration> elementDeclarations;
                    elementDeclarations.push_back(
                        nf.createVariableDeclaration(declared->name, undefined, declared->type, element));
                    statements.push_back(
                        nf.createVariableStatement(undefined, nf.createVariableDeclarationList(elementDeclarations, declList->flags)));
                }
                else
                {
                    statements.push_back(nf.createExpressionStatement(
                        nf.createBinaryExpression(initializer.as<Expression>(), nf.createToken(SyntaxKind::EqualsToken), element)));
                }

                statements.push_back(forOfStatementAST->statement);
                auto forStatement = nf.createForStatement(initVars, cond, incr, nf.createBlock(statements));
                forStatement->pos = forOfStatementAST->pos;
                forStatement->_end = forOfStatementAST->_end;
                return mlirGen(forStatement, genContext);
            }
        }

        // the loop's label, handed back to the `for` the loop is made into: generating the iterated value or its
        // iterator can generate functions whose own loops would take it
        auto loopLabel = label;
        label = "";

        auto result = mlirGen(forOfStatementAST->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto exprValue = V(result);

        // -mm=own: a literal iterated straight (`for (const o of [new A(), new B()])`, a tuple built in its slot) is held by
        // a local of its own, as `const items = [...]; for (const o of items)` holds it: read from its slot, it held the
        // objects it was given and nothing owned it ("an object literal that holds a value it owns is moved only into a
        // local", TSLANG 137)
        if (compileOptions.memoryModel == MemoryModelOwn && stripParentheses(forOfStatementAST->expression) == SyntaxKind::ArrayLiteralExpression
            && isa<mlir_ts::TupleType>(exprValue.getType()) && mth.ownsHeapMemory(location, exprValue.getType())
            && canMakeOwnedTemporaryLocal(genContext))
        {
            auto loadOp = exprValue.getDefiningOp<mlir_ts::LoadOp>();
            auto slotOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (slotOp && !slotOp->hasAttr(OWNED_LOCAL_ATTR_NAME) && slotOp.getInitializer()
                && slotOp.getInitializer().getDefiningOp<mlir_ts::ConstantOp>())
            {
                exprValue = ownedTemporaryLocal(location, exprValue, genContext);
            }
        }

        // a union of tuples (`for (const e of x)` of `[number, string] | [number, string, string]`): the elements of the
        // member it holds, as an array (it was "access expression is not applicable")
        if (auto unionType = dyn_cast<mlir_ts::UnionType>(exprValue.getType()))
        {
            auto arrayValue = mlirGenUnionOfTuplesAsArray(location, exprValue, unionType, genContext);
            if (arrayValue.failed())
            {
                return mlir::failure();
            }

            if (arrayValue.value)
            {
                exprValue = V(arrayValue);
            }
        }

        // an array that may be missing, `for (const v of record["a"])`: the array, as the direct loop reads it - through the
        // library's iterator, -mm=own refused one of tuples (#2114)
        // (or one of several, `number[][] | number[]`, each walked by index alike: the library's iterator gives an element a
        // second owner, which -mm=own refused in the library's own source, #2433)
        auto isArrayOrArrays = [](mlir::Type type) {
            auto unionType = dyn_cast<mlir_ts::UnionType>(type);
            return isa<mlir_ts::ArrayType>(type)
                || (unionType && llvm::all_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::ArrayType>));
        };
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(exprValue.getType());
            optionalType && isArrayOrArrays(optionalType.getElementType()))
        {
            exprValue = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), exprValue);
        }

        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(exprValue.getType());
            optionalType && isa<mlir_ts::StringType>(optionalType.getElementType()))
        {
            exprValue = builder.create<mlir_ts::ValueOp>(location, optionalType.getElementType(), exprValue);
        }

        // `for (const c of o.text)` of a `string | null`, and of a string beside tuples, each element as an array's (#2966)
        if (isTextOrNothing(exprValue.getType())
            || (isTextOrList(location, exprValue.getType())
                && llvm::any_of(mlir::cast<mlir_ts::UnionType>(exprValue.getType()).getTypes(), llvm::IsaPred<mlir_ts::TupleType>)))
        {
            if (isTextOrNothing(exprValue.getType()))
            {
                CAST(exprValue, location, getStringType(), exprValue, genContext);
            }
            else
            {
                auto characters = textAsCharacters(location, exprValue, -1, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(characters)
                exprValue = V(characters);
            }
        }

        // `for (const x of a)` of an `any`: over whatever it holds. Taken for an array, it was over nothing of a Set, a Map, a
        // generator or an object with an iterator of its own (#2389)
        if (isa<mlir_ts::AnyType>(exprValue.getType()) && !forOfStatementAST->awaitModifier && canIterateAny(location, genContext))
        {
            auto iterated = mlirGenIteratedAny(location, exprValue, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(iterated)
            exprValue = V(iterated);
        }

        // `for (const v of floats)` over a Float32Array: v is a number, as an element read is (#2553). The loop is
        // generated from a copy whose variable says so, where the program gave it no type of its own.
        if (auto classType = dyn_cast<mlir_ts::ClassType>(exprValue.getType());
            classType && forOfStatementAST->initializer == SyntaxKind::VariableDeclarationList)
        {
            auto classInfo = getClassInfoByFullName(classType.getName().getValue());
            auto declarationList = forOfStatementAST->initializer.as<VariableDeclarationList>();
            auto floats = classInfo && classInfo->fullName.contains("TypedArray<") && !classInfo->indexes.empty()
                          && classInfo->indexes.front().indexSignature
                          && classInfo->indexes.front().indexSignature.getNumResults() == 1
                          && dyn_cast<mlir::FloatType>(classInfo->indexes.front().indexSignature.getResult(0))
                          && dyn_cast<mlir::FloatType>(classInfo->indexes.front().indexSignature.getResult(0)).getWidth() == 32;
            if (floats && declarationList->declarations.size() == 1 && !declarationList->declarations.front()->type
                && declarationList->declarations.front()->name == SyntaxKind::Identifier)
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto declaration = declarationList->declarations.front();
                auto typed = nf.createVariableDeclaration(declaration->name, undefined,
                                                          nf.createToken(SyntaxKind::NumberKeyword).as<TypeNode>(), undefined);
                NodeArray<VariableDeclaration> declarations;
                declarations.push_back(typed);
                auto typedList = nf.createVariableDeclarationList(declarations, declarationList->flags);
                auto typedLoop = nf.createForOfStatement(forOfStatementAST->awaitModifier, typedList, forOfStatementAST->expression,
                                                         forOfStatementAST->statement);
                for (auto [node, source] : std::initializer_list<std::pair<Node, Node>>{
                         {typed, declaration}, {typedList, declarationList}, {typedLoop, forOfStatementAST}})
                {
                    node->pos = source->pos;
                    node->_end = source->_end;
                }

                forOfStatementAST = typedLoop;
            }
        }

        auto skip = isArrayOrArrays(exprValue.getType())
                 || isa<mlir_ts::StringType>(exprValue.getType());
        // we need to ignore SYMBOL_ITERATOR for array to use simplier method and do not cause the stackoverflow
        if (!skip)
        {
            auto iteratorIdent = (forOfStatementAST->awaitModifier) ? SYMBOL_ASYNC_ITERATOR : SYMBOL_ITERATOR;
            if (auto iteratorType = evaluateProperty(location, exprValue, iteratorIdent, genContext))
            {
                if (auto iteratorValue = mlirGenCallThisMethod(location, exprValue, iteratorIdent, undefined, undefined, genContext))
                {
                    // one that returns nothing gives no iterator (as tsc's TS2488 has it; the compiler crashed, #1919)
                    if (!iteratorValue.value || isa<mlir_ts::VoidType>(iteratorValue.value.getType()))
                    {
                        emitError(location) << TSLANG_CODE(20875) << "the value's [Symbol." << (forOfStatementAST->awaitModifier ? "asyncIterator" : "iterator")
                                            << "]() returns nothing: it gives no iterator to loop over";
                        return mlir::failure();
                    }

                    exprValue = V(iteratorValue);
                }
            }

            auto propertyType = evaluateProperty(location, exprValue, ITERATOR_NEXT, genContext);
            if (propertyType)
            {
                label = loopLabel;
                if (mlir::succeeded(mlirGenES2015(forOfStatementAST, exprValue, genContext)))
                {
                    return mlir::success();
                }
            }
        }

        label = loopLabel;
        return mlirGenES3(forOfStatementAST, exprValue, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(LabeledStatement labeledStatementAST, const GenContext &genContext)
    {
        auto location = loc(labeledStatementAST);

        label = MLIRHelper::getName(labeledStatementAST->label);

        auto kind = (SyntaxKind)labeledStatementAST->statement;
        if (kind == SyntaxKind::EmptyStatement && StringRef(label).starts_with(GENERATOR_STATELABELPREFIX))
        {
            builder.create<mlir_ts::StateLabelOp>(location, builder.getStringAttr(label));
            return mlir::success();
        }

        auto isLoop = [](SyntaxKind kind) {
            return kind == SyntaxKind::WhileStatement || kind == SyntaxKind::DoStatement ||
                   kind == SyntaxKind::ForStatement || kind == SyntaxKind::ForInStatement ||
                   kind == SyntaxKind::ForOfStatement;
        };

        activeLabels.push_back(label);
        auto popLabel = llvm::make_scope_exit([&]() { activeLabels.pop_back(); });

        if (isLoop(kind))
        {
            return mlirGen(labeledStatementAST->statement, genContext);
        }

        // `a: b: for (...)`: both labels name the loop, which carries only the innermost one. A LabelOp
        // for `a` would make `continue a` restart its region - the loop from its initializer, skipping
        // the incrementor - so `a` becomes another name for `b` instead.
        if (kind == SyntaxKind::LabeledStatement)
        {
            auto innermost = labeledStatementAST->statement.as<LabeledStatement>();
            while ((SyntaxKind)innermost->statement == SyntaxKind::LabeledStatement)
            {
                innermost = innermost->statement.as<LabeledStatement>();
            }

            if (isLoop((SyntaxKind)innermost->statement))
            {
                // a function generated inside the loop starts with none (see mlirGenFunctionBody's activeLabels)
                auto alias = label;
                loopLabelAliases[alias] = MLIRHelper::getName(innermost->label);
                auto res = mlirGen(labeledStatementAST->statement, genContext);
                loopLabelAliases.erase(alias);
                return res;
            }
        }

        auto ownLabel = label;
        // (not the label of the first loop in it, whose `break` of this one then left that loop alone, #2935)
        label = "";
        auto labelOp = builder.create<mlir_ts::LabelOp>(location, builder.getStringAttr(ownLabel));

        // add merge block
        labelOp.addMergeBlock();
        auto *mergeBlock = labelOp.getMergeBlock();

        builder.setInsertionPointToStart(mergeBlock);

        // The labelled statement's own scope, made as mlirGenBranchStatement makes one: where a
        // `break label` or `continue label` walking outwards stops (scopeExitContinuesOutwards).
        // `isLoopBodyScope` is cleared because this context is a copy of the scope around it - one that
        // may stand in for a loop's body, and an unlabelled jump would stop here, short of the body's
        // own lists.
        GenContext labelledContext(genContext);
        labelledContext.parentBlockContext = &genContext;
        labelledContext.labelledScopeLabel = ownLabel;
        labelledContext.isLoopBodyScope = false;
        labelledContext.isSwitchScope = false;
        endSwitchHoisting(labelledContext);
        labelledContext.isUnwindCleanupScope = false;

        auto usingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
        labelledContext.usingVars = usingVars.get();

        auto ownedVars = std::make_unique<SmallVector<mlir::Value>>();
        labelledContext.ownedVars = ownedVars.get();

        // (what is narrowed in it is a value of its region)
        std::optional<SymbolTableScopeT> varScope;
        std::optional<SafeTypesMapScopeT> safeTypesMapScope;
        varScope.emplace(symbolTable);
        safeTypesMapScope.emplace(safeTypesMap);

        auto res = mlirGen(labeledStatementAST->statement, labelledContext);
        if (mlir::succeeded(res))
        {
            res = mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &labelledContext);
        }

        builder.setInsertionPointAfter(labelOp);
        safeTypesMapScope.reset();
        varScope.reset();
        if (mlir::succeeded(res) && !statementAlwaysExits(labeledStatementAST))
        {
            narrowAfter(labeledStatementAST, genContext);
        }

        return res;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(DebuggerStatement debuggerStatementAST, const GenContext &genContext)
    {
        auto location = loc(debuggerStatementAST);

        builder.create<mlir_ts::DebuggerOp>(location);
        return mlir::success();
    }

    // An unlabeled `break` needs a loop or a `switch` around it, a `continue` a loop, in the same function: one with
    // none reached the lowering as a jump to nowhere ("failed to legalize operation 'ts.Break'"). A chain of parents
    // that ends with no function or file (a statement made by the compiler) is let through.
    static bool hasEnclosingJumpTarget(Node statement, bool isContinue)
    {
        for (Node node = statement->parent; node; node = node->parent)
        {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::ForStatement:
            case SyntaxKind::ForInStatement:
            case SyntaxKind::ForOfStatement:
            case SyntaxKind::WhileStatement:
            case SyntaxKind::DoStatement:
                return true;
            case SyntaxKind::SwitchStatement:
                if (!isContinue)
                {
                    return true;
                }

                break;
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::Constructor:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::ClassStaticBlockDeclaration:
            case SyntaxKind::SourceFile:
                return false;
            default:
                break;
            }
        }

        return true;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ContinueStatement continueStatementAST, const GenContext &genContext)
    {
        auto location = loc(continueStatementAST);

        auto label = MLIRHelper::getName(continueStatementAST->label);
        if (label.empty() && !hasEnclosingJumpTarget(continueStatementAST, true))
        {
            emitError(location) << TSLANG_CODE(20051) << "A 'continue' statement can only be used within an enclosing iteration statement";
            return mlir::failure();
        }

        if (auto *yieldingFinally = yieldingFinallyOf(genContext);
            yieldingFinally && jumpLeavesYieldingFinally(false, label, *yieldingFinally, genContext))
        {
            return mlirGenJumpThroughYieldingFinally(location, false, continueStatementAST->label, *yieldingFinally, genContext);
        }

        // a `continue` to the label of a block (not a loop) starts the block again: an extension
        // TypeScript doesn't have (tests/00break_continue.ts)
        if (!label.empty() && !llvm::is_contained(activeLabels, label))
        {
            emitError(location) << TSLANG_CODE(20711) << "A 'continue' statement can only jump to a label of an enclosing statement";
            return mlir::failure();
        }
        label = resolveLoopLabelAlias(label);

        // a `for (let i ...)` body that assigns its own `i`: the value goes back to the loop's before the copy is
        // given back (GenContext::loopCopyBack)
        if (genContext.loopCopyBack && (label.empty() || label == genContext.loopCopyBackLabel))
        {
            for (auto [inner, outer] : *genContext.loopCopyBack)
            {
                auto *innerOp = inner.getDefiningOp();
                auto *here = builder.getInsertionBlock()->getParentOp();
                auto hereFunc = here && isa<mlir_ts::FuncOp>(here) ? mlir::cast<mlir_ts::FuncOp>(here)
                                                                   : (here ? here->getParentOfType<mlir_ts::FuncOp>() : mlir_ts::FuncOp());
                if (innerOp && hereFunc && innerOp->getParentOfType<mlir_ts::FuncOp>() == hereFunc)
                {
                    mlirGenLoopCopyBack(location, inner, outer);
                }
            }
        }

        EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::LoopScope, label, &genContext));

        builder.create<mlir_ts::ContinueOp>(location, builder.getStringAttr(label));
        return mlir::success();
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(BreakStatement breakStatementAST, const GenContext &genContext)
    {
        auto location = loc(breakStatementAST);

        auto label = MLIRHelper::getName(breakStatementAST->label);
        if (label.empty() && !hasEnclosingJumpTarget(breakStatementAST, false))
        {
            emitError(location) << TSLANG_CODE(20050) << "A 'break' statement can only be used within an enclosing iteration or switch statement";
            return mlir::failure();
        }

        if (auto *yieldingFinally = yieldingFinallyOf(genContext);
            yieldingFinally && label != yieldingFinally->label &&
            jumpLeavesYieldingFinally(true, label, *yieldingFinally, genContext))
        {
            return mlirGenJumpThroughYieldingFinally(location, true, breakStatementAST->label, *yieldingFinally, genContext);
        }

        if (!label.empty() && !llvm::is_contained(activeLabels, label))
        {
            emitError(location) << TSLANG_CODE(20712) << "A 'break' statement can only jump to a label of an enclosing statement";
            return mlir::failure();
        }
        label = resolveLoopLabelAlias(label);

        EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::BreakScope, label, &genContext));

        builder.create<mlir_ts::BreakOp>(location, builder.getStringAttr(label));
        return mlir::success();
    }

    SmallVector<mlir::Type> MLIRGenImpl::literalsTestedFor(Node name, Node place)
    {
        auto &parents = parentsInFile[sourceFile.operator->()];
        if (sourceFile && parents.empty())
        {
            auto &written = fieldsWrittenInFile[sourceFile.operator->()];
            auto writes = [&](Node place) {
                auto stripped = stripParentheses(place.as<Expression>());
                if (stripped == SyntaxKind::PropertyAccessExpression)
                {
                    written.insert(MLIRHelper::getName(stripped.as<PropertyAccessExpression>()->name));
                }
            };
            ts::visitWithParent(sourceFile, [&](Node node, Node parent) {
                parents[node.operator->()] = parent;
                if (node == SyntaxKind::BinaryExpression && ts::isAssignmentOperator(node.as<BinaryExpression>()->operatorToken))
                {
                    writes(node.as<BinaryExpression>()->left);
                    // (`[o.a, o.b] = ...`, `({ a: o.a } = ...)`)
                    auto left = stripParentheses(node.as<BinaryExpression>()->left);
                    if (left == SyntaxKind::ArrayLiteralExpression || left == SyntaxKind::ObjectLiteralExpression)
                    {
                        ts::visitPreorder(left, [&](Node part) {
                            if (part == SyntaxKind::PropertyAccessExpression)
                            {
                                writes(part);
                            }

                            return true;
                        });
                    }
                }
                else if (node == SyntaxKind::PrefixUnaryExpression
                         && ((SyntaxKind)node.as<PrefixUnaryExpression>()->_operator == SyntaxKind::PlusPlusToken
                             || (SyntaxKind)node.as<PrefixUnaryExpression>()->_operator == SyntaxKind::MinusMinusToken))
                {
                    writes(node.as<PrefixUnaryExpression>()->operand);
                }
                else if (node == SyntaxKind::PostfixUnaryExpression)
                {
                    writes(node.as<PostfixUnaryExpression>()->operand);
                }
                else if (node == SyntaxKind::DeleteExpression)
                {
                    writes(node.as<DeleteExpression>()->expression);
                }
            });
        }
        auto parentOf = [&](Node node) { return parents.lookup(node.operator->()); };

        SmallVector<mlir::Type> none;
        // (a name, or a field of one: `o.op`, `this.state.op`)
        std::function<std::string(Node)> placeOf = [&](Node node) -> std::string {
            auto stripped = stripParentheses(node.as<Expression>());
            if (stripped == SyntaxKind::Identifier)
            {
                return MLIRHelper::getName(stripped.as<Identifier>());
            }

            if (stripped == SyntaxKind::ThisKeyword)
            {
                return THIS_NAME;
            }

            if (stripped != SyntaxKind::PropertyAccessExpression)
            {
                return std::string();
            }

            auto object = placeOf(stripped.as<PropertyAccessExpression>()->expression);
            return object.empty() ? object : object + "." + MLIRHelper::getName(stripped.as<PropertyAccessExpression>()->name);
        };
        auto placeText = sourceFile ? placeOf(name) : std::string();
        if (placeText.empty())
        {
            return none;
        }

        // the name it starts from, and its fields, which nothing in the file writes
        SmallVector<StringRef> parts;
        StringRef(placeText).split(parts, '.');
        auto text = parts.front().str();
        auto &written = fieldsWrittenInFile[sourceFile.operator->()];
        if (llvm::any_of(llvm::drop_begin(parts), [&](StringRef field) { return written.contains(field); }))
        {
            return none;
        }

        auto isField = parts.size() > 1;
        auto isName = [&](Node node) { return placeOf(node) == placeText; };
        auto literalOf = [&](Node node) -> mlir::Type {
            auto stripped = stripParentheses(node.as<Expression>());
            if (stripped == SyntaxKind::NumericLiteral)
            {
                auto value = getNumericLiteralAttribute(stripped.as<NumericLiteral>());
                auto type = mlir::cast<mlir::TypedAttr>(value).getType();
                return mlir_ts::LiteralType::get(value, isa<mlir::FloatType>(type) ? mlir::Type(getNumberType()) : type);
            }

            return stripped == SyntaxKind::StringLiteral || stripped == SyntaxKind::NoSubstitutionTemplateLiteral
                ? mlir::Type(mlir_ts::LiteralType::get(
                      builder.getStringAttr(convertWideToUTF8(stripped.as<ts::LiteralLikeNode>()->text)), getStringType()))
                : mlir::Type();
        };

        // what a condition that holds says: `op === "a"`, `op === "a" || op === "b"`, either side of an `&&`. And one that does
        // not: `op !== "a" && op !== "b"`
        std::function<SmallVector<mlir::Type>(Node, bool)> saidByTest = [&](Node condition, bool holds) -> SmallVector<mlir::Type> {
            auto test = stripParentheses(condition.as<Expression>());
            if (test == SyntaxKind::PrefixUnaryExpression
                && (SyntaxKind)test.as<PrefixUnaryExpression>()->_operator == SyntaxKind::ExclamationToken)
            {
                return saidByTest(test.as<PrefixUnaryExpression>()->operand, !holds);
            }

            if (test != SyntaxKind::BinaryExpression)
            {
                return {};
            }

            auto binary = test.as<BinaryExpression>();
            auto op = (SyntaxKind)binary->operatorToken;
            if (op == (holds ? SyntaxKind::AmpersandAmpersandToken : SyntaxKind::BarBarToken))
            {
                auto left = saidByTest(binary->left, holds);
                return left.empty() ? saidByTest(binary->right, holds) : left;
            }

            if (op == (holds ? SyntaxKind::BarBarToken : SyntaxKind::AmpersandAmpersandToken))
            {
                auto left = saidByTest(binary->left, holds);
                auto right = saidByTest(binary->right, holds);
                if (left.empty() || right.empty())
                {
                    return {};
                }

                llvm::append_range(left, right);
                return left;
            }

            if (holds ? op != SyntaxKind::EqualsEqualsToken && op != SyntaxKind::EqualsEqualsEqualsToken
                      : op != SyntaxKind::ExclamationEqualsToken && op != SyntaxKind::ExclamationEqualsEqualsToken)
            {
                return {};
            }

            auto literal = isName(binary->left) ? literalOf(binary->right) : isName(binary->right) ? literalOf(binary->left) : mlir::Type();
            return literal ? SmallVector<mlir::Type>{literal} : SmallVector<mlir::Type>{};
        };

        auto saidBy = [&](Node condition) { return saidByTest(condition, true); };

        SmallVector<mlir::Type> said;
        Node tested;
        // `if (op !== "a" && op !== "b") return;` before the statement that reads it
        auto saidBefore = [&](NodeArray<Statement> &statements, Node statement) {
            for (auto before : statements)
            {
                if (Node(before) == statement)
                {
                    break;
                }

                if (before == SyntaxKind::IfStatement && !before.as<IfStatement>()->elseStatement
                    && statementAlwaysExits(before.as<IfStatement>()->thenStatement))
                {
                    if (auto literals = saidByTest(before.as<IfStatement>()->expression, false); !literals.empty())
                    {
                        tested = before.as<IfStatement>()->expression;
                        said = literals;
                    }
                }
            }
        };
        Node child = place ? place : name;
        for (Node node = parentOf(child); node && said.empty(); child = node, node = parentOf(node))
        {
            switch ((SyntaxKind)node)
            {
            case SyntaxKind::IfStatement:
                if (child == node.as<IfStatement>()->thenStatement)
                {
                    tested = node.as<IfStatement>()->expression;
                    said = saidBy(tested);
                }
                else if (child == node.as<IfStatement>()->elseStatement)
                {
                    tested = node.as<IfStatement>()->expression;
                    said = saidByTest(tested, false);
                }

                break;
            case SyntaxKind::Block:
                saidBefore(node.as<ts::Block>()->statements, child);
                break;
            case SyntaxKind::ConditionalExpression:
                if (child == node.as<ConditionalExpression>()->whenTrue)
                {
                    tested = node.as<ConditionalExpression>()->condition;
                    said = saidBy(tested);
                }
                else if (child == node.as<ConditionalExpression>()->whenFalse)
                {
                    tested = node.as<ConditionalExpression>()->condition;
                    said = saidByTest(tested, false);
                }

                break;
            case SyntaxKind::BinaryExpression:
                if ((SyntaxKind)node.as<BinaryExpression>()->operatorToken == SyntaxKind::AmpersandAmpersandToken
                    && child == node.as<BinaryExpression>()->right)
                {
                    tested = node.as<BinaryExpression>()->left;
                    said = saidBy(tested);
                }

                break;
            case SyntaxKind::CaseClause: {
                auto block = parentOf(node);
                auto switchStatement = block ? parentOf(block) : Node();
                if (!switchStatement || switchStatement != SyntaxKind::SwitchStatement
                    || !isName(switchStatement.as<SwitchStatement>()->expression) || child == node.as<CaseClause>()->expression)
                {
                    break;
                }

                // (with the cases before it that run on into it)
                tested = switchStatement.as<SwitchStatement>()->expression;
                for (auto clause : switchStatement.as<SwitchStatement>()->caseBlock->clauses)
                {
                    auto isCase = (SyntaxKind)clause == SyntaxKind::CaseClause;
                    auto literal = isCase ? literalOf(clause.as<CaseClause>()->expression) : mlir::Type();
                    said.push_back(literal);
                    if (Node(clause) == node)
                    {
                        break;
                    }

                    if (llvm::any_of(clause->statements, statementAlwaysExits))
                    {
                        said.clear();
                    }
                }

                if (llvm::any_of(said, [](mlir::Type type) { return !type; }))
                {
                    return none;
                }

                break;
            }
            case SyntaxKind::ArrowFunction:
                // (a name nothing assigns is what it was when the arrow was made; a field may have been changed by other code)
                if (isField)
                {
                    return none;
                }

                break;
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::Constructor:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::ClassDeclaration:
            case SyntaxKind::SourceFile:
                return none;
            default:
                break;
            }
        }

        if (said.empty())
        {
            return none;
        }

        // the same variable, and one nothing assigns
        auto &uses = usesOfSourceFile();
        if (uses.assigned.contains(text))
        {
            return none;
        }

        for (auto &binding : uses.bindings.lookup(text))
        {
            auto holds = [&](Node node) { return binding.begin <= node->pos && node->_end <= binding.end; };
            if (holds(name) != holds(tested))
            {
                return none;
            }
        }

        return said;
    }

    // the string or number a value is, with null or undefined beside it; null where it is another
    mlir::Type MLIRGenImpl::primitiveBesideNull(mlir::Type type)
    {
        if (auto optionalType = dyn_cast<mlir_ts::OptionalType>(type))
        {
            type = optionalType.getElementType();
        }

        if (auto unionType = dyn_cast<mlir_ts::UnionType>(type))
        {
            mlir::Type only;
            for (auto member : unionType.getTypes())
            {
                if (isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
                {
                    continue;
                }

                if (only)
                {
                    return mlir::Type();
                }

                only = member;
            }

            type = only;
        }

        return isa_and_nonnull<mlir_ts::StringType, mlir_ts::NumberType, mlir::IntegerType>(type) ? type : mlir::Type();
    }

    // `if (op === "push") return op;` for a `"push" | "pop"`: what the tests around a name or a field say it is, where such a
    // type is wanted (#3000, and of one that may be null or undefined, a field or a number: #3033)
    ValueOrLogicalResult MLIRGenImpl::valueAsTested(mlir::Location location, Expression place, mlir::Value value, const GenContext &genContext)
    {
        auto wanted = genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type();
        if (!wanted || !isa<mlir_ts::LiteralType, mlir_ts::UnionType>(wanted))
        {
            return V(value);
        }

        auto plain = primitiveBesideNull(value.getType());
        if (!plain || (!isStringLiteralMismatch(plain, wanted) && !isPrimitiveToLiteralUnionMismatch(plain, wanted)))
        {
            return V(value);
        }

        auto literals = literalsTestedFor(place);
        auto base = literals.empty() ? mlir::Type() : mlir::cast<mlir_ts::LiteralType>(literals.front()).getElementType();
        if (!base || isa<mlir_ts::StringType>(base) != isa<mlir_ts::StringType>(plain)
            || llvm::any_of(literals, [&](mlir::Type literal) { return mlir::cast<mlir_ts::LiteralType>(literal).getElementType() != base; }))
        {
            return V(value);
        }

        for (auto type : {plain, base})
        {
            if (value.getType() != type)
            {
                CAST(value, location, type, value, genContext);
            }
        }

        return V(builder.create<mlir_ts::CastOp>(location, literals.size() == 1 ? literals.front() : getUnionType(literals), value));
    }

    ts::ObjectLiteralExpression MLIRGenImpl::withTestedLiterals(ts::ObjectLiteralExpression objectLiteral, const GenContext &genContext)
    {
        auto receiver = genContext.receiverType ? mth.stripOptionalType(genContext.receiverType) : mlir::Type();
        if (!receiver || !isa<mlir_ts::UnionType>(receiver))
        {
            return objectLiteral;
        }

        auto made = literalsWithTested.find(objectLiteral.operator->());
        if (made != literalsWithTested.end())
        {
            return made->second.as<ts::ObjectLiteralExpression>();
        }

        NodeFactory nf(NodeFactoryFlags::None);
        NodeArray<ObjectLiteralElementLike> properties;
        auto changed = false;
        for (auto property : objectLiteral->properties)
        {
            Node value = property == SyntaxKind::ShorthandPropertyAssignment ? Node(property.as<ShorthandPropertyAssignment>()->name)
                : property == SyntaxKind::PropertyAssignment ? Node(stripParentheses(property.as<PropertyAssignment>()->initializer)) : Node();
            SmallVector<mlir::Type> literals;
            if (value && value == SyntaxKind::Identifier)
            {
                literals = literalsTestedFor(value, objectLiteral);
            }

            auto isText = [](mlir::Type literal) { return isa<mlir_ts::StringType>(mlir::cast<mlir_ts::LiteralType>(literal).getElementType()); };
            auto valueType = literals.empty() || !llvm::all_of(literals, isText) ? mlir::Type() : evaluate(value.as<Expression>(), genContext);
            if (!valueType || !isa_and_nonnull<mlir_ts::StringType>(primitiveBesideNull(valueType)))
            {
                properties.push_back(property);
                continue;
            }

            auto placed = [&](auto node) {
                node->pos = value->pos;
                node->_end = value->_end;
                return node;
            };
            NodeArray<TypeNode> types;
            for (auto literal : literals)
            {
                Node text = placed(nf.createStringLiteral(
                    convertUTF8toWide(mlir::cast<mlir::StringAttr>(mlir::cast<mlir_ts::LiteralType>(literal).getValue()).getValue().str())));
                types.push_back(placed(nf.createLiteralTypeNode(text)));
            }

            auto asserted = types.size() == 1
                ? types.front().as<LiteralTypeNode>()->literal.as<Expression>()
                : placed(nf.createAsExpression(value.as<Expression>(), placed(nf.createUnionTypeNode(types)))).template as<Expression>();
            auto assignment = placed(nf.createPropertyAssignment(property.as<PropertyAssignment>()->name, asserted));
            assignment->parent = objectLiteral;
            asserted->parent = assignment;
            properties.push_back(assignment);
            changed = true;
        }

        if (!changed)
        {
            return objectLiteral;
        }

        auto literal = nf.createObjectLiteralExpression(properties, false);
        literal->pos = objectLiteral->pos;
        literal->_end = objectLiteral->_end;
        literal->parent = objectLiteral->parent;
        literal->internalFlags = objectLiteral->internalFlags;
        literalsWithTested[objectLiteral.operator->()] = literal;
        return literal;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(SwitchStatement switchStatementAST, const GenContext &genContext)
    {
        SymbolTableScopeT varScope(symbolTable);

        {
            SmallVector<Statement> caseStatements;
            for (auto clause : switchStatementAST->caseBlock->clauses)
            {
                for (auto statement : clause.as<CaseOrDefaultClause>()->statements)
                {
                    caseStatements.push_back(statement);
                }
            }

            if (mlir::failed(checkVarOverLexical(caseStatements)))
            {
                return mlir::failure();
            }
        }

        auto location = loc(switchStatementAST);

        auto switchExpr = switchStatementAST->expression;
        // `switch ((v.type))` is `switch (v.type)`: the parentheses kept each case from narrowing `v` by its
        // discriminant ("Interface member 'foo' can't be found in interface 'Bar'")
        while (switchExpr == SyntaxKind::ParenthesizedExpression)
        {
            switchExpr = switchExpr.as<ParenthesizedExpression>()->expression;
        }

        markTested(switchExpr);
        auto result = mlirGen(switchExpr, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto switchValue = V(result);
        // `switch (c.parent)` only compares, as `===` does: a @weak field's stored pointer, not a checked read
        rawWeakFieldRead(location, switchValue, genContext);

        auto &clauses = switchStatementAST->caseBlock->clauses;

        // a case that runs on into the next: that one reads what it wrote
        SmallVector<Node> fallingThrough;
        for (auto &clause : clauses)
        {
            if (!clause->statements.empty() && !llvm::any_of(clause->statements, statementAlwaysExits))
            {
                fallingThrough.push_back(clause);
            }
        }
        if (!fallingThrough.empty() && fallingThrough.back() == clauses.back())
        {
            fallingThrough.pop_back();
        }
        widenWrittenNames(location, fallingThrough, genContext);

        // The cases' scope needs an unwind cleanup on the same terms a block does (mlirGen(Block)):
        // without one, an exception after a case's `using` was stored reached the cleanup of an
        // enclosing scope, which knows nothing of the switch's locals.
        auto declaresUsing = false;
        auto hasTypedCatch = false;
        for (auto &clause : clauses)
        {
            moveClosuresAfterWhatTheyRead(clause->statements);
            declaresUsing |= blockDeclaresUsing(clause->statements);
            hasTypedCatch |= !compileOptions.isWindows && blockHasTypedCatch(clause->statements);
        }

        mlir_ts::TryOp tryOp;
        if (declaresUsing || hasTypedCatch)
        {
            if (genContext.funcOp)
            {
                mlir_ts::FuncOp funcOp = genContext.funcOp;
                funcOp.setPersonalityAttr(builder.getBoolAttr(true));
            }

            tryOp = builder.create<mlir_ts::TryOp>(location);

            SmallVector<mlir::Type, 0> types;
            builder.createBlock(&tryOp.getBody(), {}, types);
            builder.createBlock(&tryOp.getCleanup(), {}, types);
            builder.createBlock(&tryOp.getCatches(), {}, types);
            builder.createBlock(&tryOp.getFinally(), {}, types);

            builder.setInsertionPointToStart(&tryOp.getBody().front());
        }

        auto switchOp = builder.create<mlir_ts::SwitchOp>(location, switchValue);

        GenContext switchGenContext(genContext);
        switchGenContext.allocateVarsOutsideOfOperation = true;
        // in front of the TryOp when there is one, so that its cleanup region sees the storage
        switchGenContext.currentOperation = tryOp ? tryOp.getOperation() : switchOp.getOperation();
        switchGenContext.switchCasesScope = symbolTable.getCurScope();

        // The scope the cases share, made as mlirGen(Block) makes one. The cases used to be generated
        // with a copy of the enclosing context, sharing its lists: a `using` in a case was disposed
        // at the end of the enclosing scope, by a name the switch's symbol table scope no longer
        // had, which crashed the compiler.
        switchGenContext.parentBlockContext = &genContext;
        switchGenContext.isSwitchScope = true;
        switchGenContext.switchScopeOp = tryOp ? nullptr : switchOp.getOperation();
        switchGenContext.isUnwindCleanupScope = static_cast<bool>(tryOp);
        switchGenContext.isLoopBodyScope = false;
        switchGenContext.labelledScopeLabel.clear();
        switchGenContext.isLoop = false;

        auto usingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
        switchGenContext.usingVars = usingVars.get();

        auto ownedVars = std::make_unique<SmallVector<mlir::Value>>();
        switchGenContext.ownedVars = ownedVars.get();

        // add merge block
        switchOp.addMergeBlock();
        auto *mergeBlock = switchOp.getMergeBlock();

        SmallVector<mlir::cf::CondBranchOp> pendingConditions;
        SmallVector<mlir::cf::BranchOp> pendingBranches;
        mlir::Operation *previousConditionOrFirstBranchOp = nullptr;
        mlir::Block *defaultBlock = nullptr;

        // The literals the cases compare with, when every case is one: a `default` they leave nothing for (every
        // member of the switched-on union handled) narrows to `never` - `const _x: never = s` there is the check
        // that a member added later gets a case.
        // `case undefined:` and `case null:` handle a member that is one (`T | undefined`, `source?.type` of a
        // `source` that may be undefined).
        SmallVector<mlir::Attribute> caseLiterals;
        auto everyCaseIsLiteral = true;
        auto hasUndefinedCase = false;
        auto hasNullCase = false;
        for (auto &clause : clauses)
        {
            if ((SyntaxKind)clause != SyntaxKind::CaseClause)
            {
                continue;
            }

            auto caseType = evaluate(clause.as<CaseClause>()->expression, switchGenContext);
            if (auto literalType = dyn_cast_if_present<mlir_ts::LiteralType>(caseType))
            {
                caseLiterals.push_back(literalType.getValue());
            }
            else if (isa_and_nonnull<mlir_ts::UndefinedType>(caseType))
            {
                hasUndefinedCase = true;
            }
            else if (isa_and_nonnull<mlir_ts::NullType>(caseType))
            {
                hasNullCase = true;
            }
            else
            {
                everyCaseIsLiteral = false;
            }
        }

        auto isHandledByCase = [&](mlir::Type type) {
            if (isa_and_nonnull<mlir_ts::UndefinedType>(type))
            {
                return hasUndefinedCase;
            }

            if (isa_and_nonnull<mlir_ts::NullType>(type))
            {
                return hasNullCase;
            }

            // every member of an enum
            if (auto enumType = dyn_cast_if_present<mlir_ts::EnumType>(type))
            {
                auto values = enumValuesInOrder(enumType);
                return !values.empty() && llvm::all_of(values, [&](mlir::Attribute value) { return llvm::is_contained(caseLiterals, value); });
            }

            if (isa_and_nonnull<mlir_ts::BooleanType>(type))
            {
                return llvm::is_contained(caseLiterals, mlir::Attribute(builder.getBoolAttr(true)))
                    && llvm::is_contained(caseLiterals, mlir::Attribute(builder.getBoolAttr(false)));
            }

            auto literalType = dyn_cast_if_present<mlir_ts::LiteralType>(type);
            return literalType && llvm::is_contained(caseLiterals, literalType.getValue());
        };

        // the members of a union, an optional's element's and `undefined`
        std::function<void(mlir::Type, SmallVector<mlir::Type> &)> addMembers = [&](mlir::Type type, SmallVector<mlir::Type> &members) {
            if (auto unionType = dyn_cast_if_present<mlir_ts::UnionType>(type))
            {
                for (auto member : unionType.getTypes())
                {
                    addMembers(member, members);
                }
            }
            else if (auto optionalType = dyn_cast_if_present<mlir_ts::OptionalType>(type))
            {
                addMembers(optionalType.getElementType(), members);
                members.push_back(getUndefinedType());
            }
            else if (type)
            {
                members.push_back(type);
            }
        };

        auto membersOf = [&](mlir::Type type) {
            SmallVector<mlir::Type> members;
            addMembers(type, members);
            return members;
        };

        // (not in an instance of a generic function, whose default is written for any T - see mlirGen(IfStatement))
        auto defaultHandlesNothing = everyCaseIsLiteral && (!caseLiterals.empty() || hasUndefinedCase || hasNullCase)
            && genContext.typeParamsWithArgs.empty();

        auto coversEveryMember = false;

        // to support safe cast
        std::function<void(Expression, mlir::Value)> safeCastLogic;
        if (auto switchAccess = accessByConstantName(switchExpr); switchAccess.first)
        {
            auto objAccessExpression = switchAccess.first;
            auto typeOfObject = evaluate(objAccessExpression, switchGenContext);
            auto name = switchAccess.second;

            // the discriminant of each member the switched-on object may be is one a case compares with
            if (defaultHandlesNothing)
            {
                auto fieldNameAttr = TupleFieldName(name, switchGenContext);
                auto members = membersOf(typeOfObject);
                // (a member of two kinds, `{ k: "add" | "mul"; l: number }`: each is a case, #2748)
                auto isEachHandled = [&](mlir::Type type) {
                    auto kinds = membersOf(type);
                    return !kinds.empty() && llvm::all_of(kinds, isHandledByCase);
                };
                defaultHandlesNothing = !members.empty() && llvm::all_of(members, [&](mlir::Type member) {
                    // `source?.type` of an undefined `source` is undefined
                    if (isa<mlir_ts::UndefinedType, mlir_ts::NullType>(member))
                    {
                        return isHandledByCase(member);
                    }

                    auto fieldType = fieldTypeOfUnionMember(member, name, fieldNameAttr);
                    return fieldType && isEachHandled(fieldType);
                });
            }

            coversEveryMember = defaultHandlesNothing;

            safeCastLogic = [=, &switchGenContext](Expression caseExpr, mlir::Value constVal) {
                // The narrowed binding is the case's own. This used to clear the flag on
                // switchGenContext itself, so every later case declared its variables in its own
                // symbol table scope too - gone by the time the switch's scope exit looks a
                // `using` up by name.
                GenContext safeCastGenContext(switchGenContext);
                safeCastGenContext.switchCasesScope = nullptr;
                // (nor a variable of its own in front of the switch: an assignment to the name was stored there, and lost)
                safeCastGenContext.allocateVarsOutsideOfOperation = false;

                // the default (mlirGenSwitchCase)
                if (!caseExpr)
                {
                    if (defaultHandlesNothing)
                    {
                        auto insertionPointBefore = builder.saveInsertionPoint();
                        if (mlir::failed(addSafeCastStatement(objAccessExpression, getNeverType(), false, nullptr, safeCastGenContext)))
                        {
                            builder.restoreInsertionPoint(insertionPointBefore);
                        }
                    }

                    return;
                }

                // Safe Cast
                if (mlir::failed(checkSafeCastTypeOf(switchExpr, caseExpr, false, nullptr, safeCastGenContext)))
                {
                    checkSafeCastPropertyAccessLogic(caseExpr, objAccessExpression, typeOfObject, name, constVal,
                                                     false, nullptr, safeCastGenContext);
                }
            };
        }
        else if (switchExpr == SyntaxKind::Identifier)
        {
            // `switch (v)` of a union of literals: each member one a case compares with
            auto members = membersOf(switchValue.getType());
            defaultHandlesNothing = defaultHandlesNothing && !members.empty() && llvm::all_of(members, isHandledByCase);
            coversEveryMember = defaultHandlesNothing;

            safeCastLogic = [=, &switchGenContext](Expression caseExpr, mlir::Value constVal) {
                if (caseExpr || !defaultHandlesNothing)
                {
                    return;
                }

                GenContext safeCastGenContext(switchGenContext);
                safeCastGenContext.switchCasesScope = nullptr;
                // (nor a variable of its own in front of the switch: an assignment to the name was stored there, and lost)
                safeCastGenContext.allocateVarsOutsideOfOperation = false;

                auto insertionPointBefore = builder.saveInsertionPoint();
                if (mlir::failed(addSafeCastStatement(switchExpr, getNeverType(), false, nullptr, safeCastGenContext)))
                {
                    builder.restoreInsertionPoint(insertionPointBefore);
                }
            };
        }
        else if (switchExpr == SyntaxKind::TypeOfExpression)
        {
            // `switch (typeof v) { case "string": v.length }`: v is a string in the case, as in `if (typeof v === "string")`
            // - unless the case before it runs on into it - and in the default what the cases leave of a union, when that
            // is one type
            auto operand = stripParentheses(Node(switchExpr).as<TypeOfExpression>()->expression);
            auto isName = operand == SyntaxKind::Identifier || operand == SyntaxKind::PropertyAccessExpression;
            auto operandType = isName ? evaluate(operand, switchGenContext) : mlir::Type();

            safeCastLogic = [=, &clauses, &switchGenContext](Expression caseExpr, mlir::Value constVal) {
                if (!operandType)
                {
                    return;
                }

                GenContext safeCastGenContext(switchGenContext);
                safeCastGenContext.switchCasesScope = nullptr;
                // (nor a variable of its own in front of the switch: an assignment to the name was stored there, and lost)
                safeCastGenContext.allocateVarsOutsideOfOperation = false;

                auto isOneMember = isa<mlir_ts::UnionType, mlir_ts::OptionalType>(operandType);
                if (!caseExpr)
                {
                    auto left = isOneMember ? membersOf(operandType) : SmallVector<mlir::Type>();
                    for (auto &clause : clauses)
                    {
                        if ((SyntaxKind)clause != SyntaxKind::CaseClause)
                        {
                            continue;
                        }

                        auto name = stripParentheses(clause.as<CaseClause>()->expression);
                        if (name != SyntaxKind::StringLiteral)
                        {
                            return;
                        }

                        auto text = wstos(name.as<ts::StringLiteral>()->text);
                        llvm::erase_if(left, [&](mlir::Type member) { return isTypeOfName(member, text); });
                    }

                    if (left.size() == 1)
                    {
                        auto insertionPointBefore = builder.saveInsertionPoint();
                        if (mlir::failed(addSafeCastStatement(operand, left.front(), false, nullptr, safeCastGenContext)))
                        {
                            builder.restoreInsertionPoint(insertionPointBefore);
                        }
                    }

                    return;
                }

                auto name = stripParentheses(caseExpr);
                if (name != SyntaxKind::StringLiteral)
                {
                    return;
                }

                for (auto index = 0; index < (int)clauses.size(); index++)
                {
                    if ((SyntaxKind)clauses[index] == SyntaxKind::CaseClause
                        && clauses[index].as<CaseClause>()->expression == caseExpr && previousCaseFallsThrough(clauses, index))
                    {
                        return;
                    }
                }

                // an `any` is narrowed to a primitive only; a union (an optional) to its one member of the name
                auto text = wstos(name.as<ts::StringLiteral>()->text);
                auto isPrimitive = text == "number" || text == "string" || text == "boolean" || text == "bigint";
                if (isOneMember)
                {
                    auto members = membersOf(operandType);
                    llvm::erase_if(members, [&](mlir::Type member) { return !isTypeOfName(member, text); });
                    if (members.size() == 1 && !isa<mlir_ts::UndefinedType, mlir_ts::NullType>(members.front()))
                    {
                        auto insertionPointBefore = builder.saveInsertionPoint();
                        if (mlir::failed(addSafeCastStatement(operand, members.front(), false, nullptr, safeCastGenContext)))
                        {
                            builder.restoreInsertionPoint(insertionPointBefore);
                        }
                    }
                }
                else if (isPrimitive && isa<mlir_ts::AnyType, mlir_ts::UnknownType>(operandType))
                {
                    checkSafeCastTypeOf(switchExpr, name, false, nullptr, safeCastGenContext);
                }
            };
        }
        else
        {
            safeCastLogic = [&](Expression caseExpr, mlir::Value constVal) {};
        }

        // any other value (`switch (this.kind)`, `switch (next())`), and in an instance of a generic function: by its type
        if (!coversEveryMember && everyCaseIsLiteral)
        {
            auto members = membersOf(switchValue.getType());
            coversEveryMember = !members.empty() && llvm::all_of(members, isHandledByCase);
            if (switchExpr == SyntaxKind::TypeOfExpression)
            {
                auto operand = stripParentheses(Node(switchExpr).as<TypeOfExpression>()->expression);
                auto operandMembers = membersOf(evaluate(operand, switchGenContext));
                coversEveryMember = !operandMembers.empty() && llvm::all_of(operandMembers, [&](mlir::Type member) {
                    return !isa<mlir_ts::AnyType, mlir_ts::UnknownType>(member) && llvm::any_of(caseLiterals, [&](mlir::Attribute literal) {
                        auto text = dyn_cast<mlir::StringAttr>(literal);
                        return text && isTypeOfName(member, text.getValue().str());
                    });
                });
            }
        }

        auto *switchNode = static_cast<const void *>(Node(switchStatementAST).operator->());
        if (coversEveryMember)
        {
            coveredSwitches.insert(switchNode);
        }
        else
        {
            coveredSwitches.erase(switchNode);
        }

        // the whole cases of a switch on a number
        llvm::SmallDenseSet<int64_t> selectorValues;
        mlir::Value switchSelector;
        if (isa<mlir_ts::NumberType, mlir::Float64Type>(mth.stripLiteralType(switchValue.getType())))
        {
            for (auto literal : caseLiterals)
            {
                if (auto whole = wholeNumberOf(literal))
                {
                    selectorValues.insert(*whole);
                }
            }

            if (!selectorValues.empty())
            {
                mlir::OpBuilder::InsertionGuard guard(builder);
                builder.setInsertionPoint(switchOp);
                switchSelector = mlirGenSwitchSelector(location, switchValue, selectorValues);
            }
        }

        // process without default
        for (int index = 0; index < clauses.size(); index++)
        {
            if (mlir::failed(mlirGenSwitchCase(location, switchExpr, switchValue, switchSelector, selectorValues, clauses, index, mergeBlock,
                                               defaultBlock, pendingConditions, pendingBranches,
                                               previousConditionOrFirstBranchOp, safeCastLogic, switchGenContext)))
            {
                return mlir::failure();
            }
        }

        // Every way out of a case but a jump ends in the merge block - a `break` at the end of a
        // case, the last case falling off its end, and no case matching. A `break` written
        // further in, a `continue` or a `return` has done its own share of this on the way out
        // (scopeExitContinuesOutwards) and does not come here. A `using` in a case the path did
        // not run is skipped: its storage is hoisted in front of the switch, and so is a guard
        // that only the initializer's store arms (createLocalVariable). An owned local there is
        // released as null, which is nothing to do (VariableOpLowering).
        {
            mlir::OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPoint(mergeBlock->getTerminator());
            EXIT_IF_FAILED(mlirGenScopeExit(location,
                                            tryOp ? DisposeDepth::CurrentScopeKeepAfterUse : DisposeDepth::CurrentScope,
                                            {}, &switchGenContext));
        }

        if (tryOp)
        {
            // as in mlirGenBlockWithUnwindCleanup: the cleanup does what the merge block does,
            // reached only from the unwind edge; no catch clause, no finally
            builder.setInsertionPointAfter(switchOp);
            builder.create<mlir_ts::ResultOp>(location);

            builder.setInsertionPointToStart(&tryOp.getCleanup().front());
            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &switchGenContext));
            mlirGenReleaseOwnedOnUnwind(location, switchGenContext.parentBlockContext);
            builder.create<mlir_ts::ResultOp>(location);

            builder.setInsertionPointToStart(&tryOp.getCatches().front());
            builder.create<mlir_ts::ResultOp>(location);

            builder.setInsertionPointToStart(&tryOp.getFinally().front());
            builder.create<mlir_ts::ResultOp>(location);

            builder.setInsertionPointAfter(tryOp);
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! SWITCH: " << switchOp << "\n");

        return mlir::success();
    }

    // void name(ref<target> dest, ref<source> src) { *dest = <target>*src; } - the copy function
    // of a Windows CatchableType, which the CRT calls to build a catch variable of a different
    // shape from the thrown value. See copyThunkPrefix in LLVMRTTIHelperVCWin32Const.h.
    mlir::LogicalResult MLIRGenImpl::mlirGenCatchCopyThunk(mlir::Location location, StringRef name, mlir::Type source,
                                                           mlir::Type target)
    {
        if (lookupModuleSymbol(name))
        {
            return mlir::success();
        }

        mlir::OpBuilder::InsertionGuard guard(builder);

        auto funcType = getFunctionType({mlir_ts::RefType::get(target), mlir_ts::RefType::get(source)}, {}, false);

        // Built directly rather than through mlirGenFunctionBody: a throw is usually generated
        // from inside another function, whose own return variable that helper would find in the
        // symbol table and wire into this thunk's exit.
        auto funcOp = mlir_ts::FuncOp::create(location, name, funcType);
        funcOp.setPrivate();
        // internal: every module that throws or catches the type builds the same thunk, and a
        // catch of a class another module throws failed to link (duplicate symbol). Not
        // linkonce_odr in a comdat like the records that point at it: under the Win64 JIT a
        // catch through such a thunk crashed (access violation).
        funcOp->setAttr("internal_linkage", builder.getUnitAttr());

        // its own context: the thunk is a function of its own, and has to be emitted even when
        // the throw or catch that needs it is only being generated speculatively
        GenContext thunkGenContext{};
        thunkGenContext.funcOp = funcOp;

        // A function of its own to the debugger as well. `location` is the throw or catch
        // statement's, and carries that statement's debug scope - a lexical block of the
        // function around it when the statement sits in a braced block. Left on the thunk and
        // its body, LLVM rejected the module: the thunk got a subprogram of its own while its
        // instructions still pointed into the other function's block. Same steps as
        // mlirGenFunctionLikeDeclaration: a subprogram for the thunk, the body scoped under it.
        DITableScopeT debugFuncScope(debugScope);
        if (compileOptions.generateDebugInfo)
        {
            MLIRDebugInfoHelper mdi(builder, debugScope);
            auto plainLocation = stripMetadata(location);
            funcOp->setLoc(mdi.getSubprogram(plainLocation, name, name, plainLocation, /*glue=*/true));
            location = locFuseWithScope(plainLocation);
        }

        auto &entryBlock = *funcOp.addEntryBlock();
        builder.setInsertionPointToStart(&entryBlock);

        // no return value: the Entry/Exit pair every function body is lowered from
        builder.create<mlir_ts::EntryOp>(location, mlir::Type());

        auto arguments = entryBlock.getArguments();
        auto value = builder.create<mlir_ts::LoadOp>(location, source, arguments[1]);
        // Under rc the read carries the reference the `throw` took for the exception: the box takes
        // it over rather than adding one, and the catch variable gives it back (mlirGen(TryStatement)).
        // Under own the inference makes the same move (isReadOutOfException).
        if (compileOptions.isRefCounted() && mth.ownsHeapMemory(location, source))
        {
            value->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
        }

        auto result = cast(location, target, value, thunkGenContext);
        if (result.failed_or_no_value())
        {
            eraseGeneratedFunction(funcOp);
            return mlir::failure();
        }

        // The catch object the runtime copies into holds what it is given: a box made here carries
        // a reference of its own, which goes with it rather than back at the end of the thunk.
        if (producesOwnedReference(V(result)))
        {
            consumeOwnedReference(V(result));
        }

        builder.create<mlir_ts::StoreOp>(location, V(result), arguments[0]);
        builder.create<mlir_ts::ExitOp>(location, mlir::Value());

        pushFunction(funcOp);
        return mlir::success();
    }

    void MLIRGenImpl::setCatchCopyThunkBuilder(MLIRRTTIHelperVC &rtti)
    {
        rtti.setCopyThunkBuilder([&](mlir::Location location, StringRef name, mlir::Type source, mlir::Type target) {
            return mlirGenCatchCopyThunk(location, name, source, target);
        });
    }

    // The records an exception of `type` is thrown and caught by (MLIRRTTIHelperVC::setRTTIForType):
    // globals of the module, and the copy thunks they name. They are made once for a type and a
    // module - the helper makes none that is there already - so a type they were made for is not
    // handed to the helper again: it would look each of them up by name, and place them by a scan
    // of the module, for every `throw`. False when the type can't be thrown.
    bool MLIRGenImpl::mlirGenRttiForType(mlir::Location location, mlir::Type type)
    {
        auto &made = rttiTypesOfModule[theModule.getOperation()];
        auto isMade = made.contains(type);

        // TSLANG_VERIFY_LLVM_GLOBALS_INDEX=<file>: the helper is asked all the same, and must
        // add nothing to the module
        static const char *verifyFile = std::getenv("TSLANG_VERIFY_LLVM_GLOBALS_INDEX");
        if (isMade && !verifyFile)
        {
            return true;
        }

        auto countTopLevel = [&]() { return std::distance(theModule.getBody()->begin(), theModule.getBody()->end()); };
        auto before = countTopLevel();

        MLIRRTTIHelperVC rtti(builder, theModule, compileOptions);
        RttiGlobalsScope rttiGlobalsScope(*this);
        setCatchCopyThunkBuilder(rtti);
        auto supported = rtti.setRTTIForType(location, type, [&](StringRef classFullName) { return getClassInfoByFullName(classFullName); });
        auto grew = countTopLevel() != before;
        if (grew)
        {
            // the helper's globals are made with nothing here hearing of them: the table of the
            // module's symbols (symbolsOfModule) is made again by a scan. Once per type.
            symbolsOfModule.erase(theModule.getOperation());
        }

        if (!supported)
        {
            if (isMade)
            {
                std::error_code ec;
                llvm::raw_fd_ostream out(verifyFile, ec, llvm::sys::fs::OF_Append);
                if (!ec)
                {
                    out << "MLIR generation: the exception records of " << type << " were made, and making them again fails\n";
                }
            }

            return false;
        }

        if (isMade && grew)
        {
            std::error_code ec;
            llvm::raw_fd_ostream out(verifyFile, ec, llvm::sys::fs::OF_Append);
            if (!ec)
            {
                out << "MLIR generation: the exception records of " << type << " were made, and making them again adds to the module\n";
            }
        }

        // the reference may be stale: making a copy thunk can throw, and come back here
        rttiTypesOfModule[theModule.getOperation()].insert(type);
        return true;
    }

    // Does a function inside `node` name `name`? Compared as text: a "yes" too many costs a local.
    // (by a work list: an operator chain in it may be thousands of levels deep, #1439)
    bool MLIRGenImpl::closureNames(Node node, const std::string &name)
    {
        auto found = false;
        ts::visitPreorder(node, [&](Node child) {
            if (found)
            {
                return false;
            }

            auto function = child == SyntaxKind::ArrowFunction || child == SyntaxKind::FunctionExpression ||
                            child == SyntaxKind::FunctionDeclaration || child == SyntaxKind::MethodDeclaration ||
                            child == SyntaxKind::GetAccessor || child == SyntaxKind::SetAccessor ||
                            child == SyntaxKind::Constructor || child == SyntaxKind::ClassExpression ||
                            child == SyntaxKind::ClassDeclaration;
            if (function)
            {
                ts::visitPreorder(child, [&](Node inner) {
                    found |= inner == SyntaxKind::Identifier && MLIRHelper::getName(inner.as<Identifier>()) == name;
                    return !found;
                });
            }

            return !function;
        });
        return found;
    }

    // Yes when nothing but its declaration, or the step of the `for` that declares it, assigns `name`, and every closure
    // that names it stands behind its declaration, in the scope of it: one made before (`const g = () => x; const x = 1;`),
    // a function declaration, which is made where its block begins, and a function that calls itself see it later.
    // The names are compared as text; a "no" leaves the closure with the field.
    // (`ofBox`: whatever assigns it, and a function declaration too, whose closure is made where it is named)
    bool MLIRGenImpl::generatorClosuresSeeOneValue(Node functionBody, const std::string &name, bool ofBox)
    {
        if (!functionBody || !closureNames(functionBody, name))
        {
            return false;
        }

        auto isName = [&](Node node) {
            return node == SyntaxKind::Identifier && MLIRHelper::getName(node.as<Identifier>()) == name;
        };

        // (`x`, or in the pattern of `[x, y] = ...`)
        std::function<bool(Node)> targets = [&](Node target) {
            target = stripParentheses(target.as<Expression>());
            if (target != SyntaxKind::ArrayLiteralExpression && target != SyntaxKind::ObjectLiteralExpression)
            {
                return isName(target);
            }

            auto found = false;
            ts::VisitorAST names([&](Node node) { found |= isName(node); });
            names.visit(target);
            return found;
        };

        auto hasParameter = [&](Node function) {
            auto found = false;
            ts::FuncT<> each = [&](Node child) -> Node {
                if (child == SyntaxKind::Parameter)
                {
                    SmallVector<std::string> names;
                    collectBindingPatternNames(child.as<ParameterDeclaration>()->name, names);
                    found |= isName(child.as<ParameterDeclaration>()->name) || llvm::is_contained(names, name);
                }

                return undefined;
            };
            ts::ArrayFuncT<> eachOf = [&](NodeArray<Node> array) -> Node {
                for (auto child : array)
                {
                    each(child);
                }

                return undefined;
            };
            ts::forEachChild(function, each, eachOf);
            return found;
        };

        // (a parameter of the name hides it, and the `x` of `p.x` is a property's)
        auto reads = [&](Node function) {
            auto found = false;
            std::set<int> properties;
            ts::visitPreorder(function, [&](Node node) {
                if (node == SyntaxKind::PropertyAccessExpression)
                {
                    properties.insert(node.as<PropertyAccessExpression>()->name->pos.pos);
                }

                found |= isName(node) && !properties.count(node->pos.pos);
                return !found && !hasParameter(node);
            });
            return found;
        };

        auto seesOne = true;
        // the scopes around the node visited: is `name` declared in it by now?
        llvm::SmallVector<bool, 8> declared{false};
        std::function<void(Node)> visit;
        ts::FuncT<> visitNode = [&](Node child) -> Node {
            visit(child);
            return undefined;
        };
        ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> array) -> Node {
            for (auto child : array)
            {
                visit(child);
            }

            return undefined;
        };
        visit = [&](Node node) {
            if (!node || !seesOne)
            {
                return;
            }

            switch ((SyntaxKind)node)
            {
            case SyntaxKind::ArrowFunction:
            case SyntaxKind::FunctionExpression:
            case SyntaxKind::MethodDeclaration:
            case SyntaxKind::GetAccessor:
            case SyntaxKind::SetAccessor:
            case SyntaxKind::Constructor:
            case SyntaxKind::ClassExpression:
                if (hasParameter(node))
                {
                    return;
                }

                // (a class holds what its methods read: the field)
                if ((!llvm::is_contained(declared, true) || (ofBox && node == SyntaxKind::ClassExpression)) && reads(node))
                {
                    seesOne = false;
                    return;
                }

                break;
            case SyntaxKind::FunctionDeclaration:
            case SyntaxKind::ClassDeclaration:
                if ((!ofBox || node != SyntaxKind::FunctionDeclaration) && reads(node))
                {
                    seesOne = false;
                    return;
                }

                break;
            case SyntaxKind::VariableDeclaration: {
                auto declaration = node.as<VariableDeclaration>();
                visit(declaration->name);
                visit(declaration->initializer);
                SmallVector<std::string> names;
                collectBindingPatternNames(declaration->name, names);
                declared.back() = declared.back() || isName(declaration->name) || llvm::is_contained(names, name);
                return;
            }
            case SyntaxKind::VariableDeclarationList: {
                // a `var` of a block or a loop is the function's, one for all turns: declared where the function begins,
                // and assigned here
                auto list = node.as<VariableDeclarationList>();
                if (declared.size() > 2 && (list->flags & (NodeFlags::BlockScoped | NodeFlags::Using)) == NodeFlags::None)
                {
                    for (auto declaration : list->declarations)
                    {
                        SmallVector<std::string> names;
                        collectBindingPatternNames(declaration->name, names);
                        if (isName(declaration->name) || llvm::is_contained(names, name))
                        {
                            seesOne = ofBox;
                            declared.front() = true;
                        }
                    }
                }

                break;
            }
            case SyntaxKind::BinaryExpression: {
                auto binary = node.as<BinaryExpression>();
                seesOne = ofBox || !ts::isAssignmentOperator(binary->operatorToken) || !targets(binary->left);
                break;
            }
            case SyntaxKind::PrefixUnaryExpression: {
                auto unary = node.as<PrefixUnaryExpression>();
                seesOne = ofBox || (unary->_operator != SyntaxKind::PlusPlusToken && unary->_operator != SyntaxKind::MinusMinusToken)
                          || !targets(unary->operand);
                break;
            }
            case SyntaxKind::PostfixUnaryExpression:
                seesOne = ofBox || !targets(node.as<PostfixUnaryExpression>()->operand);
                break;
            case SyntaxKind::ForOfStatement: {
                auto initializer = node.as<ForOfStatement>()->initializer;
                seesOne = ofBox || initializer == SyntaxKind::VariableDeclarationList || !targets(initializer);
                break;
            }
            case SyntaxKind::ForInStatement: {
                auto initializer = node.as<ForInStatement>()->initializer;
                seesOne = ofBox || initializer == SyntaxKind::VariableDeclarationList || !targets(initializer);
                break;
            }
            default:
                break;
            }

            auto opensScope = node == SyntaxKind::Block || node == SyntaxKind::CaseBlock || node == SyntaxKind::CatchClause ||
                              node == SyntaxKind::ForStatement || node == SyntaxKind::ForOfStatement ||
                              node == SyntaxKind::ForInStatement;
            if (opensScope)
            {
                declared.push_back(false);
            }

            if (node == SyntaxKind::ForStatement)
            {
                auto forStatement = node.as<ForStatement>();
                visit(forStatement->initializer);
                visit(forStatement->condition);
                // the step gives the next turn a variable of its own
                if (!declared.back() || closureNames(forStatement->incrementor, name))
                {
                    visit(forStatement->incrementor);
                }

                visit(forStatement->statement);
            }
            else
            {
                ts::forEachChild(node, visitNode, visitArray);
            }

            if (opensScope)
            {
                declared.pop_back();
            }
        };
        visit(functionBody);
        return seesOne;
    }

    MLIRGenImpl::GeneratorCapture MLIRGenImpl::generatorCaptureOf(mlir::Location location, mlir::Type type, StringRef variableName,
                                                                  const GenContext &genContext)
    {
        auto name = variableName.str();
        if (!Node(genContext.functionBody) || variableName.starts_with(".") || !type)
        {
            return GeneratorCapture::Field;
        }

        // (not a value a closure could change in place, a tuple or a @value class's; -mm=own copies only what has no owner)
        auto stripped = mth.stripOptionalType(type);
        auto unionType = dyn_cast<mlir_ts::UnionType>(stripped);
        auto types = unionType ? unionType.getTypes() : llvm::ArrayRef<mlir::Type>(stripped);
        auto changedInPlace = llvm::any_of(types, llvm::IsaPred<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ValueType,
                                                                mlir_ts::ConstArrayType, mlir_ts::ConstArrayValueType>);
        auto own = compileOptions.memoryModel == MemoryModelOwn;
        // (one declared where the function begins is given its value later, and a closure made before that has its box too)
        auto hoisted = !!genContext.declareIntoScope;
        if (!hoisted && !changedInPlace && (!own || !mth.ownsHeapMemory(location, type)) && generatorClosuresSeeOneValue(genContext.functionBody, name))
        {
            return GeneratorCapture::Value;
        }

        // (under -mm=own a box two closures share would have two owners: they borrow the generator's field)
        return !own && (hoisted ? closureNames(genContext.functionBody, name) : generatorClosuresSeeOneValue(genContext.functionBody, name, true))
                   ? GeneratorCapture::Box
                   : GeneratorCapture::Field;
    }

    mlir_ts::ObjectType MLIRGenImpl::variableBoxType(mlir::Type type)
    {
        mlir_ts::FieldInfo field{MLIRHelper::TupleFieldName("value", builder.getContext()), type, false, mlir_ts::AccessLevel::Public};
        return mlir_ts::ObjectType::get(mlir_ts::TupleType::get(builder.getContext(), {field}));
    }

    mlir::Value MLIRGenImpl::makeVariableBox(mlir::Location location, mlir::Type type, mlir::Value value)
    {
        auto tupleType = mlir::cast<mlir_ts::TupleType>(variableBoxType(type).getStorageType());
        return boxTupleAsObject(location, builder.create<mlir_ts::CreateTupleOp>(location, tupleType, mlir::ValueRange{value}));
    }

    mlir::Value MLIRGenImpl::loadVariableBox(mlir::Location location, const VariablePairT &variable)
    {
        if (!isa<mlir_ts::RefType>(variable.first.getType()))
        {
            return variable.first;
        }

        return builder.create<mlir_ts::LoadOp>(location, variable.second->getBoxType(), variable.first);
    }

    mlir::Value MLIRGenImpl::placeInBox(mlir::Location location, const VariablePairT &variable)
    {
        auto boxType = mlir::cast<mlir_ts::ObjectType>(variable.second->getBoxType());
        auto valueType = mlir::cast<mlir_ts::TupleType>(boxType.getStorageType()).getType(0);
        return builder.create<mlir_ts::PropertyRefOp>(location, mlir_ts::RefType::get(valueType),
                                                      loadVariableBox(location, variable), builder.getI32IntegerAttr(0));
    }

    void MLIRGenImpl::renewLoopVariableBoxes(mlir::Location location, ForStatement forStatementAST)
    {
        if (forStatementAST->initializer != SyntaxKind::VariableDeclarationList
            || (forStatementAST->initializer.as<VariableDeclarationList>()->flags & NodeFlags::Let) != NodeFlags::Let)
        {
            return;
        }

        llvm::StringSet<> done;
        for (auto declaration : forStatementAST->initializer.as<VariableDeclarationList>()->declarations)
        {
            SmallVector<std::string> names;
            if (declaration->name == SyntaxKind::Identifier)
            {
                names.push_back(MLIRHelper::getName(declaration->name));
            }
            else
            {
                collectBindingPatternNames(declaration->name, names);
            }

            for (auto &name : names)
            {
                auto variable = symbolTable.count(name) ? symbolTable.lookup(name) : VariablePairT();
                if (!variable.first || !variable.second || !variable.second->getBoxType() || !done.insert(name).second)
                {
                    continue;
                }

                auto place = placeInBox(location, variable);
                auto type = mlir::cast<mlir_ts::RefType>(place.getType()).getElementType();
                auto box = makeVariableBox(location, type, builder.create<mlir_ts::LoadOp>(location, type, place));
                if (compileOptions.tracksOwnership())
                {
                    consumeOwnedReference(box);
                    builder.create<mlir_ts::ReleaseSlotOp>(location, variable.first);
                }

                builder.create<mlir_ts::StoreOp>(location, box, variable.first);
            }
        }
    }

    // -mm=own, `throw e` of a generator's variable (mlirGen(ThrowStatement)): may the throw take what `e` holds, leaving
    // the variable a number? Yes when nothing can read it afterwards: the throw is in no `try` of the generator, which
    // it then ends, or the generator names `e` nowhere else but to assign it (`e = x`, its declaration) and no loop
    // brings the throw round again with the same variable (a loop around the throw is around the declaration too).
    // The names are compared as text, whatever they are (a property, a variable of a closure), and a throw the
    // compiler made is not in the body: a "no" too many leaves the throw as it was.
    static bool throwMayTakeGeneratorVariable(Node functionBody, ThrowStatement throwStatementAST, const std::string &name)
    {
        auto isName = [&](Node node) {
            return node == SyntaxKind::Identifier && MLIRHelper::getName(node.as<Identifier>()) == name;
        };

        auto found = false;
        auto foundInTry = false;
        auto read = false;
        auto tryDepth = 0;
        // the loops around the node visited, and those around the declaration last met
        llvm::SmallVector<Node, 4> loops;
        llvm::SmallVector<Node, 4> declarationLoops;
        auto declared = false;
        auto loopsShared = false;
        std::function<void(Node)> visit;
        ts::FuncT<> visitNode = [&](Node child) -> Node {
            visit(child);
            return undefined;
        };
        ts::ArrayFuncT<> visitArray = [&](NodeArray<Node> array) -> Node {
            for (auto child : array)
            {
                visit(child);
            }

            return undefined;
        };
        visit = [&](Node node) {
            if (!node)
            {
                return;
            }

            if (node == throwStatementAST)
            {
                found = true;
                foundInTry = tryDepth > 0;
                loopsShared = declared && loops.size() <= declarationLoops.size() &&
                              std::equal(loops.begin(), loops.end(), declarationLoops.begin());
                return;
            }

            if (isName(node))
            {
                read = true;
                return;
            }

            if (node == SyntaxKind::BinaryExpression)
            {
                auto binary = node.as<BinaryExpression>();
                if (binary->operatorToken == SyntaxKind::EqualsToken && isName(binary->left))
                {
                    visit(binary->right);
                    return;
                }
            }

            if (node == SyntaxKind::VariableDeclaration)
            {
                auto declaration = node.as<VariableDeclaration>();
                if (isName(declaration->name))
                {
                    declared = true;
                    declarationLoops = loops;
                    visit(declaration->initializer);
                    return;
                }
            }

            auto isTry = node == SyntaxKind::TryStatement;
            auto isLoop = node == SyntaxKind::ForStatement || node == SyntaxKind::ForInStatement ||
                          node == SyntaxKind::ForOfStatement || node == SyntaxKind::WhileStatement ||
                          node == SyntaxKind::DoStatement;
            tryDepth += isTry ? 1 : 0;
            if (isLoop)
            {
                loops.push_back(node);
            }

            ts::forEachChild(node, visitNode, visitArray);
            if (isLoop)
            {
                loops.pop_back();
            }

            tryDepth -= isTry ? 1 : 0;
        };
        visit(functionBody);
        return found && (!foundInTry || (!read && loopsShared));
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(ThrowStatement throwStatementAST, const GenContext &genContext)
    {
        auto location = loc(throwStatementAST);

        // -mm=own: `throw e` of a generator's own variable holding an `any` (`catch (x) { e = x; } yield 1; throw e;`).
        // The variable is a field of the generator, and a throw can't take what a field holds: it took a copy, which
        // own can't make of an `any` holding an object ("cannot copy an 'any' that holds an object" at run time). The
        // value is exchanged into a local of next() first, which the throw moves, as a function's local is moved:
        // `{ let T: any = <any>0; [T, e] = [e, T]; throw T; }` - where nothing can read `e` after the throw
        // (throwMayTakeGeneratorVariable). A parameter or an outer function's variable is not a field of this kind
        if (auto thrown = stripParentheses(throwStatementAST->expression);
            compileOptions.memoryModel == MemoryModelOwn && genContext.allocateVarsInContextThis && thrown == SyntaxKind::Identifier)
        {
            auto name = MLIRHelper::getName(thrown.as<Identifier>());
            auto storage = symbolTable.count(name) ? symbolTable.lookup(name).first : mlir::Value();
            auto storageType = storage ? dyn_cast<mlir_ts::RefType>(storage.getType()) : mlir_ts::RefType();
            if (storageType && isa<mlir_ts::AnyType>(storageType.getElementType()) && storage.getDefiningOp<mlir_ts::PropertyRefOp>() &&
                enclosingFunction(storage) == enclosingFunction(builder.getInsertionBlock()) &&
                throwMayTakeGeneratorVariable(genContext.functionBody, throwStatementAST, name))
            {
                NodeFactory nf(NodeFactoryFlags::None);
                auto placed = [&](auto node) {
                    node->pos = throwStatementAST->pos;
                    node->_end = throwStatementAST->_end;
                    return node;
                };
                auto takenName = ".thrown" + std::to_string(throwStatementAST->pos);
                auto taken = [&]() { return nf.createIdentifier(stows(takenName)); };
                auto variable = [&]() { return nf.createIdentifier(stows(name)); };
                auto anyType = [&]() { return nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(); };

                auto takenDeclaration = nf.createVariableDeclaration(
                    taken(), undefined, anyType(),
                    nf.createTypeAssertion(anyType(), nf.createNumericLiteral(S("0"), TokenFlags::None)));
                takenDeclaration->internalFlags |= InternalFlags::StackLocal;
                NodeArray<VariableDeclaration> takenDeclarations;
                takenDeclarations.push_back(takenDeclaration);

                NodeArray<Expression> targets;
                targets.push_back(taken());
                targets.push_back(variable());
                NodeArray<Expression> values;
                values.push_back(variable());
                values.push_back(taken());

                NodeArray<Statement> statements;
                statements.push_back(
                    placed(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(takenDeclarations, NodeFlags::Let))));
                statements.push_back(placed(nf.createExpressionStatement(nf.createBinaryExpression(
                    nf.createArrayLiteralExpression(targets, false), nf.createToken(SyntaxKind::EqualsToken),
                    nf.createArrayLiteralExpression(values, false)))));
                statements.push_back(placed(nf.createThrowStatement(taken())));
                return mlirGen(placed(nf.createBlock(statements, false)).as<Statement>(), genContext);
            }
        }

        auto result = mlirGen(throwStatementAST->expression, genContext);
        EXIT_IF_FAILED_OR_NO_VALUE(result)
        auto exception = V(result);
        // a number kind that has no exception record is thrown as the `number` it is in JavaScript: the `index` of
        // `s.length`, an i8, an f16. An si64 (`5000000000`, `c ? s.length : 0`) as well: it has the record of a bigint,
        // and was caught as one. An i64 or u64, which only a program that names it has, keeps that record.
        // A character (`s[0]`) is a string
        {
            auto thrownType = mth.stripLiteralType(exception.getType());
            if (auto enumType = dyn_cast<mlir_ts::EnumType>(thrownType))
            {
                thrownType = mth.stripLiteralType(enumType.getElementType());
            }

            auto intType = dyn_cast<mlir::IntegerType>(thrownType);
            auto floatType = dyn_cast<mlir::FloatType>(thrownType);
            auto asNumber = isa<mlir::IndexType>(thrownType) ||
                            (intType && intType.getWidth() != 32 && (intType.getWidth() != 64 || intType.isSigned())) ||
                            (floatType && floatType.getWidth() != 32 && floatType.getWidth() != 64);
            if (asNumber || isa<mlir_ts::CharType>(thrownType))
            {
                auto thrown = cast(location, asNumber ? mlir::Type(getNumberType()) : mlir::Type(getStringType()), exception, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(thrown)
                exception = V(thrown);
            }
        }

        // an object shape, an array, an interface... (`throw { code: 1 }`, `throw e` of a `{ foo } & { baz }`) has no
        // exception record of its own ("Not supported type in throw"): it is thrown boxed, as an `any` - what a
        // catch variable is. An `unknown` too: a caught error kept and thrown again (#1866)
        if (isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::ArrayType, mlir_ts::ConstArrayType,
                mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::UnionType, mlir_ts::NullType,
                mlir_ts::UndefinedType, mlir_ts::UnknownType, mlir_ts::OptionalType, mlir_ts::SymbolType,
                mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(
                mth.stripLiteralType(exception.getType())))
        {
            // a literal widened first, as a variable keeps it (`{ code: 7 }` read back as a `{ code: number }`)
            if (auto wideType = mth.wideStorageType(exception.getType()); wideType != exception.getType())
            {
                auto widened = cast(location, wideType, exception, genContext);
                EXIT_IF_FAILED_OR_NO_VALUE(widened)
                exception = V(widened);
            }

            auto boxed = cast(location, getAnyType(), exception, genContext);
            EXIT_IF_FAILED_OR_NO_VALUE(boxed)
            exception = V(boxed);
        }

        // The exception leaves every scope from here out to the nearest TryOp body, and those
        // scopes have no landing pad of their own to release their locals from - the function's
        // body, a `catch` clause's enclosing scopes. So the throw gives them back itself, as a
        // `return` would, and first takes a reference for the exception, as a `return` does for
        // its caller: `throw s` must not be freed by the release of `s`. The catch clause takes that
        // reference over (mlirGen(TryStatement)) and gives it back where it ends; where the clause
        // cannot own it - an exception out of it could land in this function - it leaks rather than
        // dangles.
        mlirGenRetainCaptured(location, mlir::ValueRange{exception}, /*atLastUse=*/true);
        mlirGenReleaseOwnedOnUnwind(location, &genContext);

        auto throwOp = builder.create<mlir_ts::ThrowOp>(location, exception);

        if (!genContext.allowPartialResolve)
        {
            if (!mlirGenRttiForType(location, exception.getType()))
            {
                emitError(location) << TSLANG_CODE(20328) << "Not supported type in throw";
                return mlir::failure();
            }
        }

        return mlir::success();
    }

    // the function the insertion point is in: a jump redirected by a YieldingFinally is one of its own function's
    mlir::Operation *MLIRGenImpl::currentFunctionOp()
    {
        auto *block = builder.getInsertionBlock();
        if (!block || !block->getParent())
        {
            return nullptr;
        }

        // up the regions by hand: one that is being built (an `await`'s async.execute, its body generated in the op's
        // builder) is attached to nothing yet, where getParentOfType crashed (TSLANG 213)
        for (auto *region = block->getParent(); region;)
        {
            auto *parentOp = region->getParentOp();
            if (!parentOp)
            {
                return nullptr;
            }

            if (auto funcOp = mlir::dyn_cast<mlir_ts::FuncOp>(parentOp))
            {
                return funcOp;
            }

            region = parentOp->getParentRegion();
        }

        return nullptr;
    }

    YieldingFinally *MLIRGenImpl::yieldingFinallyOf(const GenContext &genContext)
    {
        auto *yieldingFinally = genContext.yieldingFinally;
        if (!yieldingFinally)
        {
            return nullptr;
        }

        // (in an op being built, the function generated is the context's)
        auto *funcOp = currentFunctionOp();
        if (!funcOp)
        {
            funcOp = genContext.funcOp;
        }

        return yieldingFinally->funcOp == funcOp ? yieldingFinally : nullptr;
    }

    // `try { ...; yield ...; } finally { ...; yield ...; }` in a generator. The finally is not the try's finally
    // region: TryOpLowering copies that for each way out of the try, the copy on the unwind leg inside an
    // exception handler, and a resume lands in one copy only. Here it is code of its own after the try, once:
    //
    //     let M = 0, E: any = <any>0;
    //     L: { try { <try> catch <catch> } catch (X) { E = X; M = 1; } }
    //     <finally>
    //     if (M == 1) throw E;
    //     if (M == 2) return this.R2; ...  if (M == k) break label; ...
    //
    // Each `return` in the try or the catch clause (and the one return() makes at a resume point), and each
    // `break` or `continue` out of them, sets M and leaves L instead (yieldingFinallyOf, YieldingFinally). A
    // `return`'s value is kept in a variable of the generator, which lives between turns.
    mlir::LogicalResult MLIRGenImpl::mlirGenTryWithYieldingFinally(TryStatement tryStatementAST, const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto base = std::string("$fin") + std::to_string(tryStatementAST->pos);

        YieldingFinally yieldingFinally;
        yieldingFinally.label = base + "_l";
        yieldingFinally.mode = base + "_m";
        yieldingFinally.slotPrefix = base + "_r";
        yieldingFinally.funcOp = currentFunctionOp();

        auto ident = [&](const std::string &name) { return nf.createIdentifier(stows(name)); };
        auto number = [&](int value) { return nf.createNumericLiteral(stows(std::to_string(value)), TokenFlags::None); };
        auto placed = [&](auto node) {
            node->pos = tryStatementAST->pos;
            node->_end = tryStatementAST->_end;
            return node;
        };
        auto assign = [&](const std::string &name, Expression value) {
            return placed(nf.createExpressionStatement(
                nf.createBinaryExpression(ident(name), nf.createToken(SyntaxKind::EqualsToken), value)));
        };
        auto declare = [&](const std::string &name, Expression init) {
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(nf.createVariableDeclaration(ident(name), undefined, undefined, init));
            return placed(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(declarations, NodeFlags::Let)));
        };
        auto modeIs = [&](int value) {
            return nf.createBinaryExpression(ident(yieldingFinally.mode), nf.createToken(SyntaxKind::EqualsEqualsEqualsToken),
                                             number(value));
        };

        auto excName = base + "_e";
        auto caughtName = base + "_x";

        // not a generator's next(), whose variables are fields of the generator (`this.<slot>`): a `finally` that
        // awaits. A `return`'s value goes into a local declared here, in front of the try; one around this try that
        // has one already holds it for both (a `return` goes on through its finally too)
        yieldingFinally.inGenerator = genContext.allocateVarsInContextThis;
        if (!yieldingFinally.inGenerator)
        {
            if (auto *outer = yieldingFinallyOf(genContext); outer && !outer->valueSlot.empty())
            {
                yieldingFinally.valueSlot = outer->valueSlot;
            }
            else if (auto returnVar = symbolTable.lookup(RETURN_VARIABLE_NAME).first)
            {
                if (auto refType = dyn_cast<mlir_ts::RefType>(returnVar.getType()))
                {
                    yieldingFinally.valueSlot = base + "_v";
                    auto valueType = refType.getElementType();
                    auto declaredType = registerVariable(
                        loc(tryStatementAST), yieldingFinally.valueSlot, false, VariableType::Let,
                        [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                            return {valueType, mlir::Value(), TypeProvided::Yes};
                        },
                        genContext);
                    if (!declaredType)
                    {
                        return mlir::failure();
                    }
                }
            }
        }

        EXIT_IF_FAILED(mlirGen(declare(yieldingFinally.mode, number(0)), genContext));
        // (a number in it, not `<any>undefined`, as the generator's own `.thrown`)
        EXIT_IF_FAILED(mlirGen(declare(excName, nf.createTypeAssertion(nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(), number(0))),
                               genContext));

        // the try and its catch clause, without the finally
        NodeArray<Statement> innerStatements;
        if (tryStatementAST->catchClause)
        {
            innerStatements.push_back(placed(nf.createTryStatement(tryStatementAST->tryBlock, tryStatementAST->catchClause, undefined)));
        }
        else
        {
            innerStatements.push_back(tryStatementAST->tryBlock);
        }

        // what they throw, kept for after the finally
        // (-mm=own in a generator, where E is a field of the generator, exchanged with the catch variable: `E = X` took
        // a copy of what X holds, which own can't make of an `any` holding an object; X gets E's number, and its
        // release frees nothing)
        auto ownGeneratorFields = yieldingFinally.inGenerator && compileOptions.memoryModel == MemoryModelOwn;
        auto exchange = [&](const std::string &left, const std::string &right) {
            NodeArray<Expression> targets;
            targets.push_back(ident(left));
            targets.push_back(ident(right));
            NodeArray<Expression> values;
            values.push_back(ident(right));
            values.push_back(ident(left));
            return placed(nf.createExpressionStatement(nf.createBinaryExpression(
                nf.createArrayLiteralExpression(targets, false), nf.createToken(SyntaxKind::EqualsToken),
                nf.createArrayLiteralExpression(values, false))));
        };

        NodeArray<Statement> caughtStatements;
        caughtStatements.push_back(ownGeneratorFields ? exchange(excName, caughtName) : assign(excName, ident(caughtName)));
        caughtStatements.push_back(assign(yieldingFinally.mode, number(1)));
        auto catchAll = nf.createCatchClause(nf.createVariableDeclaration(ident(caughtName), undefined, undefined, undefined),
                                             placed(nf.createBlock(caughtStatements, false)));
        auto outerTry = placed(nf.createTryStatement(placed(nf.createBlock(innerStatements, false)), catchAll, undefined));

        NodeArray<Statement> labelledStatements;
        labelledStatements.push_back(outerTry);
        auto labelled = placed(nf.createLabeledStatement(ident(yieldingFinally.label), placed(nf.createBlock(labelledStatements, false))));

        {
            GenContext bodyGenContext(genContext);
            bodyGenContext.yieldingFinally = &yieldingFinally;
            EXIT_IF_FAILED(mlirGen(labelled, bodyGenContext));
        }

        // the finally, once, where a yield can resume
        EXIT_IF_FAILED(mlirGen(tryStatementAST->finallyBlock, genContext));

        // then the way out the try took. -mm=own: in a generator E is a field of the generator, and the throw can't
        // take what a field holds (an `any` holding an object was copied, which stopped the program): it is exchanged
        // into a local of next() first, `{ let T: any = <any>0; [T, E] = [E, T]; throw T; }`, as the generator's own
        // `this.thrown` is (mlirGenGeneratorResumeChecks). A local E is moved by the throw itself
        Statement throwCaught = placed(nf.createThrowStatement(ident(excName)));
        if (ownGeneratorFields)
        {
            auto takenName = base + "_t";
            auto anyType = [&]() { return nf.createToken(SyntaxKind::AnyKeyword).as<TypeNode>(); };
            auto takenDeclaration =
                nf.createVariableDeclaration(ident(takenName), undefined, anyType(), nf.createTypeAssertion(anyType(), number(0)));
            takenDeclaration->internalFlags |= InternalFlags::StackLocal;
            NodeArray<VariableDeclaration> takenDeclarations;
            takenDeclarations.push_back(takenDeclaration);

            NodeArray<Statement> takeStatements;
            takeStatements.push_back(
                placed(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(takenDeclarations, NodeFlags::Let))));
            takeStatements.push_back(exchange(takenName, excName));
            takeStatements.push_back(placed(nf.createThrowStatement(ident(takenName))));
            throwCaught = placed(nf.createBlock(takeStatements, false));
        }

        EXIT_IF_FAILED(mlirGen(placed(nf.createIfStatement(modeIs(1), throwCaught, undefined)), genContext));

        for (auto [index, exit] : llvm::enumerate(yieldingFinally.exits))
        {
            Statement statement;
            switch (exit.kind)
            {
            case YieldingFinallyExit::Return:
            {
                // in a `try` around this one whose finally yields too: on through its finally, with the same slot
                if (auto *outer = yieldingFinallyOf(genContext))
                {
                    auto code = 2 + (int)outer->exits.size();
                    outer->exits.push_back(exit);
                    NodeArray<Statement> forward;
                    forward.push_back(assign(outer->mode, number(code)));
                    forward.push_back(placed(nf.createBreakStatement(ident(outer->label))));
                    statement = placed(nf.createBlock(forward, false));
                    break;
                }

                Expression value = undefined;
                if (!exit.slot.empty() && !yieldingFinally.inGenerator)
                {
                    value = ident(exit.slot);
                }
                // (while the generator's variables are being found, the slot is not one of its fields yet)
                else if (!exit.slot.empty() && !genContext.passResult)
                {
                    value = nf.createPropertyAccessExpression(nf.createToken(SyntaxKind::ThisKeyword), ident(exit.slot));
                }

                auto returnStatement = placed(nf.createReturnStatement(value));
                returnStatement->internalFlags = (InternalFlags)exit.internalFlags;
                statement = returnStatement;
                break;
            }
            case YieldingFinallyExit::Break:
                statement = placed(nf.createBreakStatement(exit.label.empty() ? Identifier(undefined) : ident(exit.label)));
                break;
            case YieldingFinallyExit::Continue:
                statement = placed(nf.createContinueStatement(exit.label.empty() ? Identifier(undefined) : ident(exit.label)));
                break;
            }

            EXIT_IF_FAILED(mlirGen(placed(nf.createIfStatement(modeIs(2 + (int)index), statement, undefined)), genContext));
        }

        return mlir::success();
    }

    // A `return` in the try or catch clause of a YieldingFinally: its value kept, its way out recorded, and the
    // labelled block left - the finally runs before the return is made.
    mlir::LogicalResult MLIRGenImpl::mlirGenReturnThroughYieldingFinally(ReturnStatement returnStatementAST,
                                                                          YieldingFinally &yieldingFinally,
                                                                          const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto code = 2 + (int)yieldingFinally.exits.size();
        auto placed = [&](auto node) {
            node->pos = returnStatementAST->pos;
            node->_end = returnStatementAST->_end;
            return node;
        };

        YieldingFinallyExit exit{YieldingFinallyExit::Return, "", "", (unsigned)returnStatementAST->internalFlags};
        NodeArray<Statement> statements;
        if (returnStatementAST->expression)
        {
            // -mm=own: the value kept for after the finally is a field of the generator, and what it returns is then a
            // borrow of it - one that owns nothing (a number, a boolean) only, for now
            // (not return()'s at a resume point, `return this.thrown`: under -mm=own a generator has return() only for a
            // T that owns nothing)
            auto isReturnOfResume = returnStatementAST->expression == SyntaxKind::PropertyAccessExpression &&
                MLIRHelper::getName(returnStatementAST->expression.as<PropertyAccessExpression>()->name) == GENERATOR_THROWN_NAME;
            // (a `finally` that awaits keeps it in a local of the function, which owns it as any local does)
            if (!yieldingFinally.inGenerator)
            {
                if (!yieldingFinally.valueSlot.empty())
                {
                    exit.slot = yieldingFinally.valueSlot;
                    statements.push_back(placed(nf.createExpressionStatement(nf.createBinaryExpression(
                        nf.createIdentifier(stows(exit.slot)), nf.createToken(SyntaxKind::EqualsToken), returnStatementAST->expression))));
                }
                else
                {
                    // a function returning nothing (`return f();` of a `void` f): the call, then nothing to return
                    statements.push_back(placed(nf.createExpressionStatement(returnStatementAST->expression)));
                }
            }
            else if (compileOptions.memoryModel == MemoryModelOwn && !isReturnOfResume)
            {
                auto valueType = evaluate(returnStatementAST->expression, genContext);
                if (valueType && mth.ownsHeapMemory(loc(returnStatementAST), valueType))
                {
                    emitError(loc(returnStatementAST)) << TSLANG_CODE(20713)
                        << "-mm=own: a value of type '" << to_print(valueType)
                        << "' returned through a finally block that yields is not supported yet: return it after the "
                           "try statement, or yield it";
                    return mlir::failure();
                }
            }

            if (yieldingFinally.inGenerator)
            {
                exit.slot = yieldingFinally.slotPrefix + std::to_string(yieldingFinally.exits.size());
                NodeArray<VariableDeclaration> declarations;
                declarations.push_back(nf.createVariableDeclaration(nf.createIdentifier(stows(exit.slot)), undefined, undefined,
                                                                    returnStatementAST->expression));
                statements.push_back(placed(nf.createVariableStatement(undefined, nf.createVariableDeclarationList(declarations, NodeFlags::Let))));
            }
        }

        statements.push_back(placed(nf.createExpressionStatement(nf.createBinaryExpression(
            nf.createIdentifier(stows(yieldingFinally.mode)), nf.createToken(SyntaxKind::EqualsToken),
            nf.createNumericLiteral(stows(std::to_string(code)), TokenFlags::None)))));
        statements.push_back(placed(nf.createBreakStatement(nf.createIdentifier(stows(yieldingFinally.label)))));

        yieldingFinally.exits.push_back(exit);
        return mlirGen(placed(nf.createBlock(statements, false)), genContext);
    }

    // Whether a `break` (isBreak) or `continue` to `label` leaves the labelled block of a YieldingFinally: it gets
    // there before the loop, switch or label it goes to. A context is a copy of the one around it, so the innermost
    // one already tells.
    bool MLIRGenImpl::jumpLeavesYieldingFinally(bool isBreak, const std::string &label,
                                                const YieldingFinally &yieldingFinally, const GenContext &genContext)
    {
        for (auto *context = &genContext; context; context = context->parentBlockContext)
        {
            if (label.empty())
            {
                if (context->isLoopBodyScope || (isBreak && context->isSwitchScope))
                {
                    return false;
                }
            }
            else if ((context->isLoopBodyScope && context->loopBodyLabel == label) || context->labelledScopeLabel == label)
            {
                return false;
            }

            if (context->labelledScopeLabel == yieldingFinally.label)
            {
                return true;
            }
        }

        return false;
    }

    mlir::LogicalResult MLIRGenImpl::mlirGenJumpThroughYieldingFinally(mlir::Location location, bool isBreak, Identifier label,
                                                                        YieldingFinally &yieldingFinally,
                                                                        const GenContext &genContext)
    {
        NodeFactory nf(NodeFactoryFlags::None);
        auto code = 2 + (int)yieldingFinally.exits.size();
        yieldingFinally.exits.push_back(
            {isBreak ? YieldingFinallyExit::Break : YieldingFinallyExit::Continue, MLIRHelper::getName(label), "", 0});

        NodeArray<Statement> statements;
        statements.push_back(nf.createExpressionStatement(nf.createBinaryExpression(
            nf.createIdentifier(stows(yieldingFinally.mode)), nf.createToken(SyntaxKind::EqualsToken),
            nf.createNumericLiteral(stows(std::to_string(code)), TokenFlags::None))));
        statements.push_back(nf.createBreakStatement(nf.createIdentifier(stows(yieldingFinally.label))));
        auto block = nf.createBlock(statements, false);
        LocationHelper lh(builder.getContext());
        auto [pos, _end] = lh.getSpan(location);
        block->pos = pos;
        block->_end = _end;
        for (auto statement : statements)
        {
            statement->pos = pos;
            statement->_end = _end;
        }

        return mlirGen(block, genContext);
    }

    mlir::LogicalResult MLIRGenImpl::mlirGen(TryStatement tryStatementAST, const GenContext &genContext)
    {
        if (!!(tryStatementAST->internalFlags & InternalFlags::YieldInFinally))
        {
            return mlirGenTryWithYieldingFinally(tryStatementAST, genContext);
        }

        auto location = loc(tryStatementAST);

        // An `await` in a `finally`: the finally ran from the try's cleanup, copied for each way out of the try (one
        // copy in the exception handler), where an await can't be - the lowering failed on the try ("failed to
        // legalize operation 'ts.Try' that was explicitly marked illegal"). It is code of its own after the try, as a
        // finally that yields is (mlirGenTryWithYieldingFinally), where an await is as in any other code (TSLANG 213).
        if (tryStatementAST->finallyBlock)
        {
            auto awaits = false;
            ts::FilterVisitorSkipFuncsAST<Node> awaitVisitor(SyntaxKind::AwaitExpression, [&](Node) { awaits = true; });
            awaitVisitor.visit(tryStatementAST->finallyBlock);
            if (awaits)
            {
                return mlirGenTryWithYieldingFinally(tryStatementAST, genContext);
            }
        }

        // the catch binding belongs to its clause, not the enclosing block: without its own scope
        // a second `catch (e)` in the same block was reported as a redeclaration of the first
        SymbolTableScopeT catchVarScope(symbolTable);

        std::string varName;
        auto catchClause = tryStatementAST->catchClause;

        // `catch ({ x })`, `catch ([a, b])`: what was caught is held by a hidden variable, and the clause destructures
        // it first, as `let { x } = caught;` (with the pattern taken as a name of no letters, the clause failed
        // without an error)
        auto catchPattern = catchClause && catchClause->variableDeclaration
                                    && (catchClause->variableDeclaration->name == SyntaxKind::ObjectBindingPattern
                                        || catchClause->variableDeclaration->name == SyntaxKind::ArrayBindingPattern)
                                ? catchClause->variableDeclaration->name
                                : DeclarationName();
        auto catchPatternName = std::string(".caught.pattern");

        // Under rc and own the caught value is the catch variable's (USER RULING 2026-11-17): the
        // `throw` took a reference for the exception, and the catch takes that reference over - on
        // Windows the copy thunk boxes it into an `any`, on Itanium SaveCatchVar does - into a slot
        // of its own (`.caught`, unowned, as a catch variable was). The clause then declares the
        // variable as one of its own locals, given that slot's value and its reference, so it is
        // released where the clause ends, on a `return` or a `break` out of it, or moved like any
        // local; a `catch {}` declares a hidden one.
        //
        // A clause has no cleanup of its own, so an exception out of a call in it leaves the value
        // behind when it lands somewhere else in this function: in the `try`'s own `finally`, or in
        // the cleanup of a `try` around it or of a block wrapped for its unwind cleanup (a clause's
        // locals are lost there, the same way). Those give it back: the finally's unwind copy
        // releases the slot (below), and the enclosing unwind scope holds it in its list, the slot
        // hoisted in front of that scope's TryOp. It is null until the clause fills it, and null
        // again after each release of it (CAUGHT_VALUE_ATTR_NAME), so a release already made on the
        // way out (`throw` in the clause, its end, a `return`) is not made twice.
        const GenContext *unwindScope = nullptr;
        for (auto *context = &genContext; context != nullptr; context = context->parentBlockContext)
        {
            if (context->isUnwindCleanupScope)
            {
                unwindScope = context;
                break;
            }
        }

        auto ownsCaught = compileOptions.tracksOwnership() && catchClause && catchClause->block &&
                          (!unwindScope || (unwindScope->ownedVars != nullptr && unwindScope->unwindCleanupOp != nullptr));
        // A catch variable a closure of the clause reads is a cell of the heap, not a slot of the frame: `catch (x) {
        // const f = () => x.code; f(); }`. Without ownership tracking the handler fills the variable itself, which
        // takes a slot, and the closure read something else ("Can't cast from any type"). Under rc and own the cell
        // was released where the clause ends and again by the cleanup of a `try` around it - a slot is emptied by its
        // release, a cell can't be (a crash on wasm). The variable is then declared by the clause's block, as a
        // pattern's names are: `let x = <holder>;`, and the block gives it back
        if (!catchPattern && catchClause && catchClause->block && catchClause->variableDeclaration &&
            catchClause->variableDeclaration->name == SyntaxKind::Identifier &&
            closureNames(catchClause->block, MLIRHelper::getName(catchClause->variableDeclaration->name)))
        {
            catchPattern = catchClause->variableDeclaration->name;
        }

        mlir::Value caughtSlot;
        // `catch (e: unknown)` is `catch (e)`: every exception is caught, kept as an `any` is (#1709)
        if (catchClause && catchClause->variableDeclaration && catchClause->variableDeclaration->type
            && catchClause->variableDeclaration->type == SyntaxKind::UnknownKeyword)
        {
            catchClause->variableDeclaration->type = undefined;
        }

        auto caughtOwned = std::make_unique<SmallVector<mlir::Value>>();
        auto caughtUsing = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
        std::string caughtName;
        mlir::Type caughtType;
        if (ownsCaught)
        {
            auto varDecl = catchClause->variableDeclaration;
            caughtName = catchPattern ? catchPatternName
                         : varDecl    ? MLIRHelper::getName(varDecl->name)
                                      : std::string(".caught.value");
            caughtType = varDecl && varDecl->type ? getType(varDecl->type, genContext) : getAnyType();
            varName = ".caught";
            GenContext catchVariableGenContext(genContext);
            catchVariableGenContext.declaringCatchVariable = true;
            // a local of the function's frame even in a generator's next() (not a field of the generator object):
            // the exception is copied into it by the catch's handler, which takes a slot of the frame, and it lives
            // in one turn only - a yield in a catch is an error (YieldInCatch). As a field, its use crashed
            catchVariableGenContext.allocateVarsInContextThis = false;
            auto declaredType = registerVariable(
                location, varName, false, VariableType::Let,
                [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                    return {caughtType, mlir::Value(), TypeProvided::Yes};
                },
                catchVariableGenContext);
            if (!declaredType)
            {
                return mlir::failure();
            }
        }
        else if (catchClause)
        {
            auto varDecl = catchClause->variableDeclaration;

            if (varDecl && catchPattern)
            {
                varName = catchPatternName;
                GenContext catchVariableGenContext(genContext);
                catchVariableGenContext.declaringCatchVariable = true;
                catchVariableGenContext.allocateVarsInContextThis = false;
                auto patternType = varDecl->type ? getType(varDecl->type, genContext) : getAnyType();
                auto declaredType = registerVariable(
                    location, varName, false, VariableType::Let,
                    [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                        return {patternType, mlir::Value(), TypeProvided::Yes};
                    },
                    catchVariableGenContext);
                if (!declaredType)
                {
                    return mlir::failure();
                }
            }
            else if (varDecl)
            {
                varName = MLIRHelper::getName(varDecl->name);
                GenContext catchVariableGenContext(genContext);
                catchVariableGenContext.declaringCatchVariable = true;
            // a local of the function's frame even in a generator's next() (not a field of the generator object):
            // the exception is copied into it by the catch's handler, which takes a slot of the frame, and it lives
            // in one turn only - a yield in a catch is an error (YieldInCatch). As a field, its use crashed
            catchVariableGenContext.allocateVarsInContextThis = false;
                if (mlir::failed(mlirGen(varDecl, VariableType::Let, catchVariableGenContext)))
                {
                    return mlir::failure();
                }
            }
        }

        if (genContext.funcOp)
        {
            mlir_ts::FuncOp funcOp = genContext.funcOp;
            funcOp.setPersonalityAttr(builder.getBoolAttr(true));
        }

        auto tryOp = builder.create<mlir_ts::TryOp>(location);

        GenContext tryGenContext(genContext);
        endSwitchHoisting(tryGenContext);
        // TODO: why do I need to allocate variables outside of "try" block?
        // well - short answer: to get access to vars in nested blocks for example 'cleanup'
        tryGenContext.allocateScopeOwnedVarsOutsideOfOperation = true;
        tryGenContext.currentOperation = tryOp;

        // The scope around the `try` as its body and catch clause see it on the way out, when it
        // has a `finally`: a `return`, `break` or `continue` from either stops here, and the
        // finally's copy for that jump disposes and releases the rest
        // (GenContext::finallyGuardScope). A copy of tryGenContext, because the finally itself is
        // generated in tryGenContext, and a jump in the finally is not one this finally runs
        // after.
        SmallVector<std::pair<bool, std::string>> finallyEscapingJumps;
        GenContext finallyGuardGenContext(tryGenContext);
        if (tryStatementAST->finallyBlock)
        {
            finallyGuardGenContext.finallyGuardScope = &finallyGuardGenContext;
            finallyGuardGenContext.finallyEscapingJumps = &finallyEscapingJumps;
        }

        SmallVector<mlir::Type, 0> types;

        /*auto *body =*/builder.createBlock(&tryOp.getBody(), {}, types);
        /*auto cleanup =*/builder.createBlock(&tryOp.getCleanup(), {}, types);
        /*auto *catches =*/builder.createBlock(&tryOp.getCatches(), {}, types);
        /*auto *finallyBlock =*/builder.createBlock(&tryOp.getFinally(), {}, types);

        {
            // body
            builder.setInsertionPointToStart(&tryOp.getBody().front());

            // prepare custom scope
            SymbolTableScopeT varScope(symbolTable);
            GenContext tryBodyGenContext(tryGenContext);
            tryBodyGenContext.parentBlockContext = &finallyGuardGenContext;

            // as in mlirGen(Block): this is the block's own scope, so it is where a break or
            // continue walking outwards stops
            tryBodyGenContext.isLoopBodyScope = tryGenContext.isLoop;
            tryBodyGenContext.loopBodyLabel = tryGenContext.loopLabel;
            tryBodyGenContext.labelledScopeLabel.clear();
            tryBodyGenContext.isSwitchScope = false;
            // where the unwind leg of a wrapped scope inside stops (mlirGenReleaseOwnedOnUnwind)
            tryBodyGenContext.isUnwindCleanupScope = true;
            tryBodyGenContext.unwindCleanupOp = tryOp;
            tryBodyGenContext.isLoop = false;
            auto usingVars = std::make_unique<SmallVector<ts::VariableDeclarationDOM::TypePtr>>();
            tryBodyGenContext.usingVars = usingVars.get();

            auto ownedVars = std::make_unique<SmallVector<mlir::Value>>();
            tryBodyGenContext.ownedVars = ownedVars.get();
            takeLoopBodyCells(tryGenContext, tryBodyGenContext);

            // an await's: its body is the awaited expression (mlirGen(AwaitExpression))
            if (awaitTryBody && tryStatementAST == awaitTryStatement)
            {
                auto awaitedExpression = std::move(awaitTryBody);
                awaitTryBody = nullptr;
                EXIT_IF_FAILED(awaitedExpression(tryBodyGenContext))
            }
            else
            {
                moveClosuresAfterWhatTheyRead(tryStatementAST->tryBlock.as<ts::Block>()->statements);
                auto result = mlirGenNoScopeVarsAndDisposable(tryStatementAST->tryBlock, tryBodyGenContext);
                EXIT_IF_FAILED(result)
            }

            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScopeKeepAfterUse, {}, &tryBodyGenContext));

            // terminator
            builder.create<mlir_ts::ResultOp>(location);

            // cleanup
            builder.setInsertionPointToStart(&tryOp.getCleanup().front());
            // dispose what "using" declared and release what the body's locals took; their
            // storage was hoisted out in front of the TryOp so it dominates this region too
            EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &tryBodyGenContext));

            // terminator
            builder.create<mlir_ts::ResultOp>(location);
        }

        // the clause and the finally read what the body wrote before it was left
        widenWrittenNames(location, {Node(tryStatementAST->tryBlock)}, genContext);

        // the clause's block, taking a catch pattern apart first: `let { x } = <holder>;`, `holder` the variable holding
        // what was caught. A statement of the block, so the names it binds are the block's locals, given back on each
        // way out of it - an exception too (bound in the clause, -mm=rc kept them on the unwind leg of a `finally`)
        auto catchBlockOf = [&](StringRef holder) -> ts::Block {
            auto block = catchClause->block;
            moveClosuresAfterWhatTheyRead(block->statements);
            if (!catchPattern)
            {
                return block;
            }

            NodeFactory nf(NodeFactoryFlags::None);
            auto holderIdentifier = nf.createIdentifier(stows(holder.str()));
            holderIdentifier->pos = catchPattern->pos;
            holderIdentifier->_end = catchPattern->_end;
            auto declaration = nf.createVariableDeclaration(catchPattern, undefined, undefined, holderIdentifier);
            declaration->pos = catchPattern->pos;
            declaration->_end = catchPattern->_end;
            NodeArray<VariableDeclaration> declarations;
            declarations.push_back(declaration);
            auto declarationList = nf.createVariableDeclarationList(declarations, NodeFlags::Let);
            declarationList->pos = catchPattern->pos;
            declarationList->_end = catchPattern->_end;
            auto statement = nf.createVariableStatement(undefined, declarationList);
            statement->pos = catchPattern->pos;
            statement->_end = catchPattern->_end;

            NodeArray<Statement> statements;
            statements.push_back(statement);
            for (auto blockStatement : block->statements)
            {
                statements.push_back(blockStatement);
            }

            auto patternBlock = nf.createBlock(statements, true);
            patternBlock->pos = block->pos;
            patternBlock->_end = block->_end;
            return patternBlock;
        };

        // catches
        builder.setInsertionPointToStart(&tryOp.getCatches().front());
        if (catchClause && catchClause->block)
        {
            tryOp->setAttr(HAS_CATCH_ATTR_NAME, builder.getUnitAttr());

            auto location = loc(catchClause->block);
            if (!varName.empty())
            {
                MLIRCodeLogic mcl(builder, compileOptions);
                auto varInfo = resolveIdentifier(location, varName, tryGenContext);
                auto varRef = mcl.GetReferenceFromValue(location, varInfo);
                builder.create<mlir_ts::CatchOp>(location, varRef);

                if (!genContext.allowPartialResolve)
                {
                    if (!mlirGenRttiForType(location, varInfo.getType()))
                    {
                        emitError(location) << TSLANG_CODE(20714) << "Not supported type in catch";
                        return mlir::failure();
                    }
                }
            }

            // With a finally, an exception out of the catch clause unwinds into the finally's
            // unwind copy, which releases the scopes around the `try` (below) - so a `throw` in
            // the clause must stop short of them, as it does at a TryOp's body
            GenContext catchGenContext(finallyGuardGenContext);
            if (tryStatementAST->finallyBlock)
            {
                catchGenContext.isUnwindCleanupScope = true;
                // its list is the scope's around the `try`, given back by that scope's own TryOp
                // when there is one (kept from the copy), and by the finally's unwind copy
                if (!catchGenContext.unwindCleanupOp)
                {
                    catchGenContext.unwindCleanupOp = tryOp;
                }
                catchGenContext.finallyGuardScope = &catchGenContext;
            }

            if (ownsCaught)
            {
                // the clause's own scope, holding the caught value, around the clause's block
                GenContext clauseGenContext(catchGenContext);
                clauseGenContext.parentBlockContext = &catchGenContext;
                clauseGenContext.ownedVars = caughtOwned.get();
                clauseGenContext.usingVars = caughtUsing.get();
                clauseGenContext.isLoopBodyScope = false;
                clauseGenContext.loopBodyLabel.clear();
                clauseGenContext.labelledScopeLabel.clear();
                clauseGenContext.isSwitchScope = false;
                clauseGenContext.isUnwindCleanupScope = false;
                clauseGenContext.isLoop = false;

                // the clause's variable, given what was caught and the reference it came with
                auto caughtValue = resolveIdentifier(location, varName, tryGenContext);
                if (!caughtValue)
                {
                    return mlir::failure();
                }

                if (auto *readOp = caughtValue.getDefiningOp())
                {
                    readOp->setAttr(OWNED_RESULT_ATTR_NAME, builder.getUnitAttr());
                }

                // (in front of the enclosing unwind scope's TryOp, whose cleanup releases it too)
                GenContext declarationGenContext(clauseGenContext);
                // a local of the frame in a generator's next() too, as `.caught` is: the clause runs in one turn (a
                // yield in it is an error). As a field of the generator, `e = x` of a generator's `e` read one field
                // into another - a copy, which -mm=own can't make of an `any` holding an object - where a local is moved
                declarationGenContext.allocateVarsInContextThis = false;
                declarationGenContext.declaringCaughtValue = true;
                if (unwindScope)
                {
                    declarationGenContext.currentOperation = unwindScope->unwindCleanupOp;
                }

                auto declaredType = registerVariable(
                    location, caughtName, false, VariableType::Let,
                    [&](mlir::Location, const GenContext &) -> TypeValueInitType {
                        return {caughtType, caughtValue, TypeProvided::Yes};
                    },
                    declarationGenContext);
                if (!declaredType)
                {
                    return mlir::failure();
                }

                if ((static_cast<bool>(tryStatementAST->finallyBlock) || unwindScope != nullptr) && !caughtOwned->empty())
                {
                    caughtSlot = caughtOwned->back();
                    if (auto varOp = caughtSlot.getDefiningOp<mlir_ts::VariableOp>())
                    {
                        varOp->setAttr(CAUGHT_VALUE_ATTR_NAME, builder.getUnitAttr());
                    }

                    if (unwindScope)
                    {
                        unwindScope->ownedVars->push_back(caughtSlot);
                    }
                }

                auto result = mlirGen(catchBlockOf(caughtName), clauseGenContext);
                EXIT_IF_FAILED(result)
                EXIT_IF_FAILED(mlirGenScopeExit(location, DisposeDepth::CurrentScope, {}, &clauseGenContext));
            }
            else
            {
                auto result = mlirGen(catchBlockOf(varName), catchGenContext);
                EXIT_IF_FAILED(result)
            }
        }

        // terminator
        builder.create<mlir_ts::ResultOp>(location);

        // finally
        builder.setInsertionPointToStart(&tryOp.getFinally().front());
        if (tryStatementAST->finallyBlock)
        {
            auto result = mlirGen(tryStatementAST->finallyBlock, tryGenContext);
            EXIT_IF_FAILED(result)

            // The copy of the finally that runs on the unwind leg resumes the exception past the
            // `try`, so it is the last chance the scopes around it get, up to the nearest TryOp
            // body, as in a catch-less TryOp's cleanup. It cannot be the cleanup region itself:
            // that runs before the finally, which may still read them. Marked unwind-only, so
            // TryOpLowering drops them from the copies normal completion, `return` and `break`
            // run, where those scopes are still live.
            mlirGenReleaseOwnedOnUnwind(location, &tryGenContext, /*unwindOnly=*/true);

            // ...and the catch clause's caught value, which an exception out of the clause leaves
            // the clause with: null when the exception came from the body, or after the clause gave
            // it back itself
            if (caughtSlot && isOwnedLocalSlot(caughtSlot))
            {
                // (emptied after, as every release of it is: a `try` around may release it again)
                releaseScopeOwnedVars(location, SmallVector<mlir::Value>{caughtSlot}, UNWIND_ONLY_ATTR_NAME);
            }

            // And the copy a `return` from the body or the catch clause runs: the rest of that
            // `return`'s scope exit, which it left for after the finally (finallyGuardScope).
            // Marked return-only, so TryOpLowering drops it from the other copies.
            EXIT_IF_FAILED(mlirGenScopeExitAfterFinally(location, DisposeDepth::FullStack, {}, &tryGenContext,
                                                        RETURN_ONLY_ATTR_NAME, builder.getUnitAttr()));

            // The same for each place a `break` or `continue` from them goes, marked with that
            // place, so TryOpLowering keeps it in the copy that jump runs and no other
            for (auto &[isBreak, label] : finallyEscapingJumps)
            {
                auto key = std::string(isBreak ? JUMP_ONLY_BREAK_KEY : JUMP_ONLY_CONTINUE_KEY) + label;
                EXIT_IF_FAILED(mlirGenScopeExitAfterFinally(
                    location, isBreak ? DisposeDepth::BreakScope : DisposeDepth::LoopScope, label, &tryGenContext,
                    JUMP_ONLY_ATTR_NAME, builder.getStringAttr(key)));
            }
        }

        // terminator
        builder.create<mlir_ts::ResultOp>(location);

        builder.setInsertionPointAfter(tryOp);
        return mlir::success();
    }

} // namespace mlirgen
} // namespace typescript
