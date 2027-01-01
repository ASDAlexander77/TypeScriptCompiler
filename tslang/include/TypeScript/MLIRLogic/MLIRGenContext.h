#ifndef MLIR_TYPESCRIPT_MLIRGENCONTEXT_H_
#define MLIR_TYPESCRIPT_MLIRGENCONTEXT_H_

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#include "TypeScript/DOM.h"
#include "TypeScript/MLIRLogic/MLIRGenStore.h"
#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "parser_types.h"

#include <numeric>

using namespace ::typescript;
using namespace ts;
namespace mlir_ts = mlir::typescript;

using llvm::ArrayRef;
using llvm::cast;
using llvm::dyn_cast;
using llvm::dyn_cast_or_null;
using llvm::isa;
using llvm::SmallVector;
using llvm::StringRef;
using llvm::Twine;

// These types are shared across the MLIRGen translation units (see MLIRGenImpl.h),
// so they need external linkage — an anonymous namespace would give each TU its own type.
namespace typescript
{

struct PassResult
{
    PassResult() : functionReturnTypeShouldBeProvided(false)
    {
    }

    mlir::Type functionReturnType;
    bool functionReturnTypeShouldBeProvided;
    // a `return;` without a value: with value returns as well, the function returns T | undefined
    bool hasBareReturn = false;
    // a `return e` whose value could not be made in this (partial) run: what the other returns give is not the type
    bool hasUnresolvedReturn = false;
    // every value returned so far is an object made in its `return` (processReturnType, #2190)
    bool returnsOnlyNewObjects = true;
    // a function called by name anywhere in the body is not known yet: what it captures is to be captured too (#2104)
    bool hasUnresolvedCall = false;
    // a generator's next(): its {value, done} is Iterator<T>'s, so a finished one's undefined value is not in T
    bool iteratorResult = false;
    llvm::StringMap<ts::VariableDeclarationDOM::TypePtr> outerVariables;
    // where the function first uses each of them, for the errors about the capture
    llvm::StringMap<mlir::LocationAttr> outerVariableUses;
    SmallVector<mlir_ts::FieldInfo> extraFieldsInThisContext;
};

// GenContext is passed by const reference and copied for nested scopes. A few places
// const_cast it and write into the caller's copy on purpose, so that code generated *later*
// in that scope sees the value. Each one is marked `NOTE: upward mailbox`:
//   - generatedStatements: class field initializers queued by member processing, drained
//     once when the constructor body is generated (clearing the copy makes it process-once);
//   - typeAliasMap: a synthesized safe-cast alias must resolve in the following statements;
//   - thisType: an explicit `this: T` parameter must reach the prototype chain above;
//   - usingVars: set to null once the scope's `using` variables are disposed;
//   - allocateVarsOutsideOfOperation/currentOperation: armed by `__switchstate` for the
//     statements that follow it.
// A write is visible only to contexts copied from the mutated one after the write. Replacing
// these with explicit channels (a shared pending-statements object, a function-scope alias
// registry, returning the `this` type and the switch state) is still open.
// `with (obj) body`: a name in the body that is a property of obj's static type is that property of the
// local holding obj. One per `with`, the enclosing one's in `outer`.
struct WithScope
{
    std::string objectName;
    mlir::Type objectType;
    // the body's text, in positions of the source: only names written in it resolve to the object
    int bodyPos;
    int bodyEnd;
    // the function the `with` is in: a parameter of a function inside the body hides a property
    const void *funcProto;
    // the source file the body is in: a node of another (an import, a generic's declaration) is not in it
    const void *sourceFile;
    // the variables and parameters declared in the body (their VariableDeclarationDOMs): one the name
    // resolves to hides the object's property of that name
    llvm::DenseSet<const void *> declaredVars;
    std::shared_ptr<WithScope> outer;
};

// A `try` of a generator whose `finally` yields (mlirGenTryWithYieldingFinally): its body and catch clause are
// generated in a labelled block, and each way out of them other than its end - a `return` (and the one return()
// makes at a resume point), a `break` or `continue` out of the `try` - records which it was in the mode variable
// and leaves the block; the finally is generated once after it, as code of its own a yield can resume in, and
// then each recorded way out is taken. A `return`'s value is kept in a variable of the generator (`slot`).
struct YieldingFinallyExit
{
    enum Kind { Return, Break, Continue } kind;
    std::string label;
    std::string slot;
    unsigned internalFlags = 0;
};

struct YieldingFinally
{
    std::string label;
    std::string mode;
    std::string slotPrefix;
    // not a generator (a `finally` that awaits, TSLANG 213): a `return`'s value is kept in this local of the function,
    // declared in front of the `try` (a variable declared in it would not be seen after it), and returned from there;
    // none in a function that returns nothing, where a `return f()` calls f and returns nothing
    bool inGenerator = true;
    std::string valueSlot;
    mlir::Operation *funcOp = nullptr;
    llvm::SmallVector<YieldingFinallyExit> exits;
};

struct GenContext
{
    GenContext() = default;

    void clearScopeVars()
    {
        passResult = nullptr;
        capturedVars = nullptr;
        capturesInClass = false;
        usingVars = nullptr;
        ownedVars = nullptr;
        isUnwindCleanupScope = false;
        unwindCleanupOp = nullptr;
        switchScopeOp = nullptr;

        currentOperation = nullptr;
        generatorSwitchOperation = nullptr;
        allocateVarsOutsideOfOperation = false;
        allocateScopeOwnedVarsOutsideOfOperation = false;
        bindingParamPatterns = false;
    }

    void clearReceiverTypes()
    {
        receiverType = mlir::Type();
        receiverFuncType = mlir::Type();
    }

    // erases the IR collected during a dummy run (cleanup lists, dummy funcOp) and detaches from it;
    // the lists, passResult and state are owned by the stack frame that set them, not by GenContext
    void clean()
    {
        if (cleanUps)
        {
            for (auto op : *cleanUps)
            {
                op->dropAllDefinedValueUses();
                op->dropAllUses();
                op->dropAllReferences();
                op->erase();
            }

            cleanUps->clear();
            cleanUps = nullptr;
        }

        if (cleanUpOps)
        {
            for (auto op : *cleanUpOps)
            {
                op->dropAllDefinedValueUses();
                op->dropAllUses();
                op->dropAllReferences();
                op->erase();
            }

            cleanUpOps->clear();
            cleanUpOps = nullptr;
        }

        passResult = nullptr;
        state = nullptr;

        cleanFuncOp();
    }

    void cleanFuncOp()
    {
        if (funcOp)
        {
            funcOp->dropAllDefinedValueUses();
            funcOp->dropAllUses();
            funcOp->dropAllReferences();
            funcOp->erase();
        }
    }

    void stop() const
    {
        if (stopProcess) return;
        stopProcess = true;
        if (rootContext) rootContext->stop();
    }

    bool isStopped() const
    {
        return stopProcess || rootContext && rootContext->stopProcess;
    }

    bool allowPartialResolve = false;
    bool dummyRun = false;
    // the module's discovery pass (mlirDiscoverAllDependencies), and what it generates: copied with the context, not
    // carried into a function's return-type dry run, which starts a context of its own
    bool moduleDiscovery = false;
    bool allowConstEval = false;
    bool allocateVarsInContextThis = false;
    bool allocateVarsOutsideOfOperation = false;
    // Hoist the storage of scope-owned locals - the ones a `using` declares and the ones that
    // own a heap reference - out in front of `currentOperation`, instead of leaving it inside
    // the region it was declared in. A `TryOp`'s cleanup region is a sibling of its body, so
    // storage declared in the body does not dominate it; hoisting is what lets the unwind leg
    // dispose and release what the body's scope owes.
    bool allocateScopeOwnedVarsOutsideOfOperation = false;
    // a catch clause's variable is being declared: the landing pad writes it, not an initializer, so it
    // starts with nothing in it (MLIRGenImpl::adjustLocalVariableType)
    bool declaringCatchVariable = false;
    // the variable a clause's code reads what was caught from is being declared: no closure captures it (one that is
    // captured is declared by the clause's block)
    bool declaringCaughtValue = false;
    // a `let x: C;` statement is being declared, written with a type and no value: under -mm=own one of a class or a
    // string starts empty and owns what it is given, as under rc (USER RULING 2026-11-28), and one of a union that owns
    // heap memory starts at its type's default in every model (MLIRGenImpl::adjustLocalVariableType)
    bool declaringLetWithoutValue = false;
    // ...and a `for (x of xs)` or `for (x in o)` after it gives it its values (MLIRGenImpl::noteUnassignedLetReads)
    bool letAssignedByLoopHead = false;
    // a function's prologue is destructuring a parameter (`function f([a = mk(1)]: N[])`): no scope owns anything yet
    // (ownedVars is null), and -mm=own's slot for a pattern default that makes a new value is the frame's, given back
    // at the function's exit (MLIRGenImpl::ownPatternDefaultSlot, mlirGenFunctionBody)
    bool bindingParamPatterns = false;
    // the array pattern an array literal is taken apart by (`const [a, b] = [1, "a"]`, `[x, y] = [y, x]`): the literal is
    // a tuple there, as tsc types it, not an array of the union of its elements (USER DECISION 2026-12-01). Each
    // element is given the pattern it is taken apart by, or none
    Node destructuringPattern;
    // ...or what it is given to takes a tuple of type parameters (`new Pairs([["one", 1]])` of `[K, V][]`): a tuple too
    bool arrayLiteralAsTuple = false;
    // ...even of elements of one type: `["err", "e" + n] as const`, whose "err" tells it from `["ok", n]` (#2974)
    bool arrayLiteralAsTaggedTuple = false;
    bool forceDiscover = false;
    bool discoverParamsOnly = false;
    // in a function expression met by the module's discovery pass, and what is in it: a local of the module's code is not
    // one there, so what a function in it captures is not known either (#2746)
    bool inModuleDiscoveryExpression = false;
    // the symbol scope the cases of a `switch` share: what is declared directly in a case is visible in the later ones,
    // so declare() puts it there and not in the case's own scope, which holds its narrowings. A name declared further
    // in - in a block, a loop, a catch or a function of the case - stays in its own scope (#2615)
    void *switchCasesScope = nullptr;
    mlir::Operation *currentOperation = nullptr;
    // a generator's `__switchstate` (armed with currentOperation): a local of its body is a field of the
    // generator object, and its storage goes in front of the switch, which every resume point follows - not in
    // front of a `try` it is declared in (currentOperation there), which the resume points inside it don't
    mlir::Operation *generatorSwitchOperation = nullptr;
    mlir_ts::FuncOp funcOp;
    // in a dry run, whose function has no result yet: the type its declaration gives for it, and that function
    TypeNode dryRunReturnType;
    // ...or, with none written, what the type it is made for says it returns
    mlir::Type dryRunReceiverResult;
    mlir::Operation *dryRunReturnTypeOf = nullptr;
    // funcOp's `return` statements evaluate their value and drop it (an arrow given to a function
    // type that returns nothing, see FunctionPrototypeDOM::discardsReturnValue)
    bool discardReturnValue = false;
    // The function a root's own statements are generated in when they are held back from the
    // module level (generateGlobalEntryCode): its variables are still the module's, and an
    // exported one is exported (#448). A function nested in them has a funcOp of its own.
    mlir_ts::FuncOp rootStatementsFuncOp;
    // A `const` of such a statement whose value is a function (`const a = () => b()`): it is the module's, a
    // global named by it, as it is with no top-level code beside it, so the module's functions call it by name.
    bool rootFunctionConst = false;
    // Such a statement was a `const` (its flags are patched to a `var`'s unless a value is an arrow): what it
    // declares is stored once, where it is declared (WRITTEN_ONCE_GLOBAL_ATTR_NAME, TSLANG 191)
    bool rootStatementWasConst = false;
    FunctionPrototypeDOM::TypePtr funcProto;
    // the prototype of the function whose body is generated: its parameters are `arguments`
    FunctionPrototypeDOM::TypePtr bodyFuncProto;
    // ...and that function is an arrow, which has no `arguments` of its own
    bool bodyIsArrow = false;
    // an arrow called where it is written (`(() => { this.a = 1; })()`), and arrows so called in it: the
    // name of the function it runs inside - a constructor writes its class's readonly fields in such an
    // arrow too, as tsc has it (checkReadonlyFieldAssignment). Empty in any other function.
    std::string immediatelyCalledIn;
    // The `var`s of the function whose body is generated (mlirGenFunctionBody): a `var` belongs to its
    // function, not to the block it is written in, and a second declaration of it is an assignment.
    // `functionVars` names the ones declared so far; one that could not be declared before the body
    // (its type is not known there) is declared when it is reached, into the function's symbol scope
    // (`functionVarScope`), with the function's context (`functionVarContext`) and its storage after
    // the function's prologue (`functionVarAnchor`, the last prologue op, or null for the block's start).
    llvm::StringSet<> *functionVars = nullptr;
    // the body of the function being made (constLiteralFieldsWritten)
    Node functionBody;
    // the positions of the `var` declarations written directly in the body (not in a block of it)
    llvm::DenseSet<int> *functionTopLevelVars = nullptr;
    void *functionVarScope = nullptr;
    const GenContext *functionVarContext = nullptr;
    mlir::Operation *functionVarAnchor = nullptr;
    mlir::Block *functionVarBlock = nullptr;
    // declare() puts the name in this symbol scope instead of the current one
    void *declareIntoScope = nullptr;
    llvm::StringMap<ts::VariableDeclarationDOM::TypePtr> *capturedVars = nullptr;
    // ...held by the instance (`this`) of the class this is a member of (ClassInfo::capturedVars)
    bool capturesInClass = false;
    llvm::SmallVector<ts::VariableDeclarationDOM::TypePtr> *usingVars = nullptr;
    // Storage of the locals declared in this scope that took a reference of their own and owe
    // a release on the way out. Filled unconditionally, whatever the memory model: what it
    // drives are `ts.RetainSlot`/`ts.ReleaseSlot` pairs, which erase whole in a collected
    // build (see TypeScriptOps.td).
    //
    // The storage value is held directly rather than the declaration, so that scope exit
    // releases the slot the retain was paired with. Resolving the name again, as the `using`
    // list has to, would find whichever declaration shadows it at the exit point.
    llvm::SmallVector<mlir::Value> *ownedVars = nullptr;
    mlir::Type thisType;
    mlir_ts::ClassType thisClassType;
    // in a static member `this` is the class itself (thisType), with no variable for an arrow to capture: an
    // arrow made there keeps thisType (mlirGen(ArrowFunction))
    bool staticThis = false;
    // a parameter's default value evaluated for the parameter's type (mlirGenParameters): an arrow met there is
    // discovered again where it is generated (isEvaluatedExpression)
    bool evaluatingParameterDefault = false;
    mlir::Type receiverFuncType;
    // the numeric result of the base class's method a method overrides without a return type of its own
    // (`f() { return 3; }`, s32, for `f(): number`): its vtable slot calls it as the base's; for that
    // declaration only, not for a function nested in it
    mlir::Type overriddenReturnType;
    const void *overriddenReturnFor = nullptr;

    // the result type of the function literal given to `map`, where the array asked for says it (mapCallbackResult)
    mlir::Type callbackResultType;
    const void *callbackResultFor = nullptr;

    // the function literal given for a parameter: its result is what the parameter's type says (mlirGenOperand)
    const void *argumentFunction = nullptr;
    mlir::Type receiverType;
    // the innermost `with` around the code generated (WithScope)
    std::shared_ptr<WithScope> withScope;
    mlir::StringRef receiverName;
    bool isGlobalVarReceiver = false;
    // the type written for the module variable whose initializer is next generated (`const a: T = { m() { return
    // a.v; } }`): the name is that type while the initializer is generated (createGlobalVariableInitialization)
    mlir::Type globalWrittenType;
    // set while generating the initializer of an exported var/let - lets a
    // nested object-literal's method-like properties (processObjectFunctionLike)
    // know they must be forced to public/external linkage, since their
    // function pointer is reachable only indirectly through the exported
    // global's data, not by name; left private, the linker can strip them and
    // the boxed global ends up with a null method slot cross-module.
    bool isExportVarReceiver = false;
    PassResult *passResult = nullptr;
    mlir::SmallVector<mlir::Block *> *cleanUps = nullptr;
    mlir::SmallVector<mlir::Operation *> *cleanUpOps = nullptr;
    NodeArray<Statement> generatedStatements;
    llvm::StringMap<mlir::Type> typeAliasMap;
    llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;
    ArrayRef<mlir::Value> callOperands;
    int *state = nullptr;
    bool disableSpreadParams = false;
    // the rest arguments being made are console.log's (log, info, warn, error, debug, trace): each is made a
    // string in the form console.log prints (`[ 1, 'a' ]`, `{ a: 1 }`: mlirGenInspectString), not String()'s.
    // Only for the arguments themselves: what they are made of is generated without it.
    bool inspectArguments = false;
    const GenContext* parentBlockContext = nullptr;
    const GenContext* rootContext = nullptr;
    // Set by a loop on the context it hands its body, and inherited by every context copied
    // from it - so it answers "somewhere inside a loop", not "is the loop".
    bool isLoop = false;
    // the label of the loop that set `isLoop`, handed to its body (see loopBodyLabel)
    std::string loopLabel;
    // With isLoopBodyScope: the label of the loop this is the body of. Kept apart from `loopLabel`
    // because a loop's context is a copy of the scope around it and stands in for that scope in the
    // walk outwards - it overwrites `loopLabel` for its own body, and keeps this for the scope it copies.
    std::string loopBodyLabel;
    // Set on the scope of a labelled statement that is not a loop (`a: { ... }`): where a
    // `break a` or `continue a` walking outwards stops.
    std::string labelledScopeLabel;
    // Set by the block that becomes the loop's own body scope, and cleared for anything nested
    // further in. That is the distinction a `break` or `continue` needs: it owes a dispose and
    // a release to every scope between itself and the loop, so the walk outwards can only stop
    // at the loop's own scope - and `isLoop` alone reads true for all of them, which is what
    // made a `break` written inside an `if` skip the lot.
    bool isLoopBodyScope = false;
    // With isLoop, set by a `for (let i ...)` whose body has an `i` of its own each iteration (a closure in it
    // captures it): the storage of those copies, which the scope that becomes the loop's body scope lists
    // among its own (takeLoopBodyCells). A captured copy is a cell, and is given back with that scope - at
    // the end of every iteration, and at a `break` or `continue` - as a captured local declared in it is.
    // Declared before the body's scope existed, it was listed nowhere: every iteration leaked its cell.
    llvm::SmallVector<mlir::Value> *loopBodyCells = nullptr;
    // With it, the copies and the loop's variables they were made from (copy, variable): a body that assigns its
    // copy gives the value back to the loop's at a `continue` to the loop and at the end of the body, so the next
    // iteration starts from it (ECMAScript CreatePerIterationEnvironment copies the last iteration's bindings).
    // Cleared by every loop for its own body; `loopCopyBackLabel` is the loop's label.
    llvm::SmallVector<std::pair<mlir::Value, mlir::Value>> *loopCopyBack = nullptr;
    std::string loopCopyBackLabel;
    // Set on the scope of a `switch` - the one its cases share - and cleared, as isLoopBodyScope
    // is, for every scope nested in it. An unlabelled `break` walking outwards stops here; a
    // `continue` passes through it to the loop.
    bool isSwitchScope = false;
    // Set on a scope that is the body of a TryOp - a `try` statement's, or the catch-less one
    // wrapped around a block or a switch for its `using` - and cleared, as isSwitchScope is, for
    // every scope nested in it. An exception leaving such a scope lands on that TryOp's own
    // landing pad, whose cleanup region gives back what the scope owns; the unwind leg of a
    // scope nested further in releases the scopes between, and stops here
    // (mlirGenReleaseOwnedOnUnwind).
    bool isUnwindCleanupScope = false;
    // The TryOp whose cleanup gives back that scope's ownedVars, kept by every context made from
    // it (the nearest such TryOp around). Copies of the context made for a `try` nested in the
    // scope keep isUnwindCleanupScope and the list, but get that try as their currentOperation:
    // storage hoisted for the list goes in front of this op, not that one.
    mlir::Operation *unwindCleanupOp = nullptr;
    // On a switch's scope (isSwitchScope) that has no TryOp: the SwitchOp, in front of which the storage of the variables of
    // its cases stands
    mlir::Operation *switchScopeOp = nullptr;
    // Points at itself on the context that stands, in the walk outwards, for the scope around a
    // `try` with a `finally` - the parent of its body's scope, and its catch clause's context. A
    // `return`, `break` or `continue` from inside the body or the catch that gets this far
    // disposes and releases the scopes up to here and no further: the finally still runs first,
    // and it can read the scopes from here outwards, so the copy of the finally that the jump
    // runs disposes and releases them once it is done (mlirGenScopeExitAfterFinally). A pointer
    // rather than a flag, so that it needs no clearing: every context copied from this one points
    // at this one, not at itself.
    const GenContext *finallyGuardScope = nullptr;
    // On a finallyGuardScope: the `break`s (true) and `continue`s (false), by label, that stopped
    // there - one entry for each place they go, and the finally gets the rest of the scope exit
    // for each. Shared by the body's guard and the catch clause's, which is a copy of it.
    mlir::SmallVector<std::pair<bool, std::string>> *finallyEscapingJumps = nullptr;
    // In a `try` of a generator whose `finally` yields: where its ways out go (YieldingFinally)
    YieldingFinally *yieldingFinally = nullptr;
    // In the loop a `yield*` makes over a delegate that has `return`: the variable holding it, whose return() a
    // return() of the generator calls first at that yield (mlirGenGeneratorResumeChecks)
    const char *yieldStarDelegate = nullptr;
    // ...and where a throw() of the generator at that yield is handed to the delegate's throw() (TSLANG 183): the
    // variable its result goes to, in place of the delegate's next(), and the flag that says next() is not called
    const char *yieldStarResult = nullptr;
    const char *yieldStarSkipNext = nullptr;
    // ...and whether that delegate has `return` (one with `throw` only is held for its throw(), TSLANG 186)
    bool yieldStarHasReturn = true;
    // out-of-band cancellation signal; mutable so stop() stays callable through the const& threading
    mutable bool stopProcess = false;
    mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> *postponedMessages = nullptr;
    bool specialization = false;
    // TODO: special hack to detect initializing specialized class and see that generic methods are not initialized at the same time
    bool instantiateSpecializedFunction = false;
    llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> *inferTypes = nullptr;
};

struct ValueOrLogicalResult 
{
    ValueOrLogicalResult() : result(mlir::success()), value(mlir::Value()) {};
    ValueOrLogicalResult(mlir::LogicalResult result) : result(result) {};
    ValueOrLogicalResult(mlir::Value value) : result(mlir::success()), value(value) {};

    mlir::LogicalResult result;
    mlir::Value value;

    operator bool()
    {
        return mlir::succeeded(result);
    }

    bool failed()
    {
        return mlir::failed(result);
    }

    bool failed_or_no_value()
    {
        return failed() || !value;
    }

    operator mlir::LogicalResult()
    {
        return result;
    } 

    operator mlir::Value()
    {
        return value;
    }    
};

} // namespace typescript

#endif // MLIR_TYPESCRIPT_MLIRGENCONTEXT_H_
