#ifndef MLIR_TYPESCRIPT_DOM_H_
#define MLIR_TYPESCRIPT_DOM_H_

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"

#include <memory>
#include <string>
#include <vector>

#include "parser.h"

using namespace llvm;
namespace mlir_ts = mlir::typescript;

namespace ts
{

class VariableDeclarationDOM
{
    std::string name;
    mlir::Type type;
    mlir::Location loc;
    Expression initValue;
    mlir_ts::FuncOp functionScope;
    bool captured;
    bool ignoreCapturing;
    bool _using;
    bool captureByValue;
    mlir::Value disposeGuard;
    // a generator's local narrowed by a test: a view of the local's own storage, read and cast
    // to this type at each read (addSafeCastStatement)
    mlir::Type narrowedType;
    size_t narrowedAt = 0;
    bool assignedByCalls = false;
    std::shared_ptr<VariableDeclarationDOM> narrowedVariable;
    const void *narrowedInFunction = nullptr;
    // a `const` declared before its initializer is given (a function in it reads the const): a variable that
    // is assigned once, by the declaration, and refuses any other assignment
    bool constAssignedOnce = false;
    bool provisionalSelf = false;
    // a `const` with no type written: the kinds of literal its initializer chooses from (MLIRGenImpl::LiteralKinds),
    // which a `let` given the const widens (#1763)
    unsigned wideningLiterals = 0;
    bool generatorField = false;
    // a generator's variable kept in a box (MLIRGenImpl::GeneratorCapture::Box): the box's type, an object of one field
    mlir::Type boxType;
    // a `let`/`const` of a block of the module's code as the module's discovery saw it: a name of that block only
    bool moduleBlockLocal = false;

  public:
    using TypePtr = std::shared_ptr<VariableDeclarationDOM>;

    // the symbol scope the name was put in (MLIRGenImpl::declare): only compared with that of a later one, while both are open
    const void *declaredInScope = nullptr;

    // a `const` that holds a function written there: its `name` and `length` (MLIRGenImpl::WrittenFunction, #2161)
    std::string functionName;
    int functionLength = -1;
    // a block's `const` that holds a generic function, as the module's discovery saw it: the function's symbol
    std::string genericFunctionSymbol;
    // a `const` of `Promise.reject(e)`, which holds e (MLIRGenImpl::isRejectedPromise, #2305)
    bool rejectedPromise = false;
    // a `const` of `typeof x`: compared with a name as `typeof x` is (MLIRGenImpl::isTypeOfRead, #2887)
    bool holdsTypeOf = false;

    // no type written, and integer literals to infer it from: where they are in the value. "" is the variable itself
    // (`let s = 0`), "[]" the elements of a list, ".n" a field of an object literal, ".t[]" the elements of a list in one
    // Each with the declaration that has the integer, and its place there, for a file generated again with a `number` in it
    // (MLIRGenImpl::wholeNumberKey): of `const b = a;` and `const r = g[1];` those of `a` and `g`
    struct IntegerPlace
    {
        std::string place;
        std::string key;
        std::string placeOfKey;
    };
    std::vector<IntegerPlace> integerPlaces;

    VariableDeclarationDOM(StringRef name, mlir::Type type, mlir::Location loc, Expression initValue = undefined)
        : name(name), type(type), loc(loc), initValue(initValue), captured(false), ignoreCapturing(false), _using(false),
        captureByValue(false), readWrite(false),
        atomic(false), ordering(0), syncscope(StringRef()), volatile_(false),
        nonTemporal(false), invariant(false)
    {
    }

    StringRef getName() const
    {
        return name;
    }

    const mlir::Type &getType() const
    {
        return type;
    }
    void setType(mlir::Type type_)
    {
        type = type_;
    }

    const mlir::Location &getLoc() const
    {
        return loc;
    }

    const Expression &getInitValue() const
    {
        return initValue;
    }
    bool hasInitValue()
    {
        return !!initValue;
    }

    bool getReadWriteAccess() const
    {
        return readWrite;
    }
    void setReadWriteAccess(bool value = true)
    {
        readWrite = value;
    }

    // A closure captures this read-write variable by value, not its cell: `this` of a @value class's
    // method, which nothing assigns and whose value cannot change. A `ref` to a @value type named
    // `this` in a capture is then only ever the constructor's slot (MLIRTypeHelper::
    // isValueConstructorThisCapture).
    bool getCaptureByReference() const
    {
        return readWrite && !captureByValue;
    }
    void setCaptureByValue(bool value = true)
    {
        captureByValue = value;
    }

    // A generator's variable: a field of the generator object, kept between its turns. A closure that
    // captures it by reference holds the field's address, not a cell's.
    bool getGeneratorField() const
    {
        return generatorField;
    }
    // A generator's variable its closures share and something assigns: the generator's field holds a box of it, made anew
    // each time the variable is declared, and a closure takes the box (#2688). `getType` is the variable's own type.
    mlir::Type getBoxType() const
    {
        return boxType;
    }
    void setBoxType(mlir::Type value)
    {
        boxType = value;
    }

    void setGeneratorField(bool value = true)
    {
        generatorField = value;
    }

    // A module's variable that a function assigns: a call may give it another value (MLIRGenImpl::addSafeCastStatement)
    bool getAssignedByCalls() const
    {
        return assignedByCalls;
    }
    void setAssignedByCalls(bool value = true)
    {
        assignedByCalls = value;
    }

    bool getModuleBlockLocal() const
    {
        return moduleBlockLocal;
    }
    void setModuleBlockLocal(bool value = true)
    {
        moduleBlockLocal = value;
    }

    unsigned getWideningLiterals() const
    {
        return wideningLiterals;
    }
    void setWideningLiterals(unsigned value)
    {
        wideningLiterals = value;
    }

    // a function's own name while its type is being found
    bool getProvisionalSelf() const
    {
        return provisionalSelf;
    }

    void setProvisionalSelf(bool value)
    {
        provisionalSelf = value;
    }

    bool getConstAssignedOnce() const
    {
        return constAssignedOnce;
    }
    void setConstAssignedOnce(bool value = true)
    {
        constAssignedOnce = value;
    }

    bool getCaptured() const
    {
        return captured;
    }
    void setCaptured(bool value = true)
    {
        captured = value;
    }

    bool getIgnoreCapturing()
    {
        return ignoreCapturing;
    }
    void setIgnoreCapturing(bool value = true)
    {
        ignoreCapturing = value;
    }

    bool getUsing() const
    {
        return _using;
    }
    void setUsing(bool value = true)
    {
        _using = value;
    }

    // A boolean slot saying whether this `using` declaration currently holds something that
    // still owes a `[Symbol.dispose]()`. Only a declaration whose storage was hoisted out in
    // front of a TryOp has one, because only that shape has a cleanup region able to dispose
    // it a second time or before the first time. See mlirGenDisposeOne.
    mlir::Value getDisposeGuard() const
    {
        return disposeGuard;
    }

    mlir::Type getNarrowedType() const
    {
        return narrowedType;
    }
    void setNarrowedType(mlir::Type value)
    {
        narrowedType = value;
    }

    // MLIRGenImpl::codeRunCount where it was narrowed
    size_t getNarrowedAt() const
    {
        return narrowedAt;
    }
    void setNarrowedAt(size_t value)
    {
        narrowedAt = value;
    }

    // The variable a narrowed name reads afresh: a function's own local a closure assigns, or a module's (getAssignedByCalls)
    const std::shared_ptr<VariableDeclarationDOM> &getNarrowedVariable() const
    {
        return narrowedVariable;
    }
    void setNarrowedVariable(std::shared_ptr<VariableDeclarationDOM> value)
    {
        narrowedVariable = value;
    }

    // The function whose test narrowed the name: only there is it narrowed, as a closure runs later. (Before what a closure
    // captures is known, the variable it reads is the outer function's own, and is no sign of where the test was)
    const void *getNarrowedInFunction() const
    {
        return narrowedInFunction;
    }
    void setNarrowedInFunction(const void *value)
    {
        narrowedInFunction = value;
    }
    void setDisposeGuard(mlir::Value value)
    {
        disposeGuard = value;
    }

    void setAtomic(int ordering_, StringRef syncscope_)
    {
        atomic = true;
        ordering = ordering_;
        syncscope = syncscope_;
    }
    bool getAtomic() const
    {
        return atomic;
    }
    int getOrdering() const
    {
        return ordering;
    }
    StringRef getSyncScope() const
    {
        return syncscope;
    }

    bool getVolatile() const
    {
        return volatile_;
    }
    void setVolatile(bool value = true)
    {
        volatile_ = value;
    };

    bool getNonTemporal() const
    {
        return nonTemporal;
    }
    void setNonTemporal(bool value = true)
    {
        nonTemporal = value;
    };

    bool getInvariant() const
    {
        return invariant;
    }
    void setInvariant(bool value = true)
    {
        invariant = value;
    };

    // A global that holds the address of the variable rather than the variable: another module's,
    // imported from its library (-shared) - reads and writes go through it to the library's own
    bool getIndirect() const
    {
        return indirect;
    }
    void setIndirect(bool value = true)
    {
        indirect = value;
    }

  protected:
    bool indirect = false;
    bool readWrite;
    bool atomic;
    int ordering;
    StringRef syncscope;
    bool volatile_;
    bool nonTemporal;
    bool invariant;
};

class FunctionParamDOM : public VariableDeclarationDOM
{
  public:
    using TypePtr = std::shared_ptr<FunctionParamDOM>;

    FunctionParamDOM(StringRef name, mlir::Type type, mlir::Location loc, bool isOptional = false, bool isMultiArgsParam = false,
                     Expression initValue = undefined, Node bindingPattern = undefined)
        : VariableDeclarationDOM(name, type, loc, initValue), processed(false), isOptional(isOptional), isMultiArgsParam(isMultiArgsParam),
          bindingPattern(bindingPattern)
    {
    }

    bool getIsOptional()
    {
        return isOptional;
    }

    bool getIsMultiArgsParam()
    {
        return isMultiArgsParam;
    }

    Node getBindingPattern()
    {
        return bindingPattern;
    }

    // a method's `this` with a type written for it (`doSomething(this: Example)`) other than its class: what the
    // body sees `this` as (USER RULING on #1469)
    mlir::Type getWrittenThisType()
    {
        return writtenThisType;
    }

    void setWrittenThisType(mlir::Type type)
    {
        writtenThisType = type;
    }

    bool processed;

  private:
    bool isOptional;
    bool isMultiArgsParam;
    Node bindingPattern;
    mlir::Type writtenThisType;
};

class FunctionPrototypeDOM
{
    std::string name;
    std::string nameWithoutNamespace;
    std::vector<FunctionParamDOM::TypePtr> params;
    mlir_ts::FunctionType funcType;
    mlir::Type returnType;
    bool discovered;
    bool hasCapturedVars;
    bool hasExtraFields;
    bool isGenericFunction;
    bool noBody;
    // an arrow or function expression with no return type of its own, given to a function type
    // that returns nothing: what its `return` statements return is evaluated and dropped
    bool discardsReturnValue;

  public:
    using TypePtr = std::shared_ptr<FunctionPrototypeDOM>;

    FunctionPrototypeDOM(StringRef name, std::vector<FunctionParamDOM::TypePtr> params)
        : name(name.str()), params(params), funcType(), returnType(), discovered(false), hasCapturedVars(false), hasExtraFields(false), isGenericFunction(false), noBody(false), discardsReturnValue(false)
    {
    }

    StringRef getName() const
    {
        return name;
    }

    StringRef getNameWithoutNamespace() const
    {
        return nameWithoutNamespace;
    }
    void setNameWithoutNamespace(StringRef nameWithoutNamespace_)
    {
        nameWithoutNamespace = nameWithoutNamespace_.str();
    }

    // ArrayRef should not be "&" or "*"
    ArrayRef<FunctionParamDOM::TypePtr> getParams() const
    {
        return params;
    }

    bool isMultiArgs()
    {
        return params.size() > 0 && params.back()->getIsMultiArgsParam();
    }

    const mlir_ts::FunctionType &getFuncType() const
    {
        return funcType;
    }
    void setFuncType(mlir_ts::FunctionType funcType_)
    {
        funcType = funcType_;
    }    

    const mlir::Type &getReturnType() const
    {
        return returnType;
    }
    void setReturnType(mlir::Type returnType_)
    {
        returnType = returnType_;
    }

    bool getDiscovered() const
    {
        return discovered;
    }
    void setDiscovered(bool discovered_)
    {
        discovered = discovered_;
    }

    bool getDiscardsReturnValue() const
    {
        return discardsReturnValue;
    }
    void setDiscardsReturnValue(bool discardsReturnValue_)
    {
        discardsReturnValue = discardsReturnValue_;
    }

    bool getHasCapturedVars() const
    {
        return hasCapturedVars;
    }
    void setHasCapturedVars(bool hasCapturedVars_)
    {
        hasCapturedVars = hasCapturedVars_;
    }

    bool getHasExtraFields() const
    {
        return hasExtraFields;
    }
    void setHasExtraFields(bool hasExtraFields_)
    {
        hasExtraFields = hasExtraFields_;
    }

    bool getIsGeneric() const
    {
        return isGenericFunction;
    }
    void setIsGeneric(bool isGenericFunction_)
    {
        isGenericFunction = isGenericFunction_;
    }    

    bool getNoBody() const
    {
        return noBody;
    }
    void setNoBody(bool noBody_)
    {
        noBody = noBody_;
    }
};

class TypeParameterDOM
{
    std::string name;
    TypeNode constraint;
    TypeNode _default;
    bool _hasConstraint;
    bool _hasDefault;

  public:
    using TypePtr = std::shared_ptr<TypeParameterDOM>;

    TypeParameterDOM(std::string name) : name(name), _hasConstraint(false), _hasDefault(false)
    {
    }

    StringRef getName() const
    {
        return name;
    }

    void setConstraint(TypeNode constraint_)
    {
        _hasConstraint = constraint_;
        constraint = constraint_;
    }

    TypeNode getConstraint()
    {
        return constraint;
    }

    bool hasConstraint()
    {
        return _hasConstraint;
    }    

    void setDefault(TypeNode default_)
    {
        _hasDefault = default_;
        _default = default_;
    }

    TypeNode getDefault()
    {
        return _default;
    }

    bool hasDefault()
    {
        return _hasDefault;
    }    
};

} // namespace ts

#endif // MLIR_TYPESCRIPT_DOM_H_