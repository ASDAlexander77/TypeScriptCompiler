
#ifndef MLIR_TYPESCRIPT_MLIRGENLOGIC_MLIRDEFINES_H_
#define MLIR_TYPESCRIPT_MLIRGENLOGIC_MLIRDEFINES_H_

#include "TypeScript/DOM.h"

#include "llvm/ADT/ScopedHashTable.h"

#define EXIT_IF_FAILED_OR_NO_VALUE(value)                                                                                                  \
    if (value.failed_or_no_value())                                                                                                        \
    {                                                                                                                                      \
        return value;                                                                                                                      \
    }                                                                                                                                      

#define EXIT_IF_FAILED(value)                                                                                                              \
    if (value.failed())                                                                                                                    \
    {                                                                                                                                      \
        return mlir::failure();                                                                                                            \
    }

#define VALIDATE(value, loc)                                                                                                               \
    if (!value)                                                                                                                            \
    {                                                                                                                                      \
        if (!genContext.allowPartialResolve)                                                                                               \
        {                                                                                                                                  \
            emitError(loc) << TSLANG_CODE(20042) << "expression has no result";                                                                                    \
        }                                                                                                                                  \
                                                                                                                                           \
        return mlir::failure();                                                                                                            \
    }

#define VALIDATE_FUNC_BOOL(calledFuncType)                                                                                                  \
    (mth.hasReturnTypeFromFuncRef(calledFuncType) && !mth.getReturnTypeFromFuncRef(calledFuncType))

#define VALIDATE_FUNC(calledFuncType, loc)                                                                                                  \
    if (VALIDATE_FUNC_BOOL(calledFuncType))                                                                                                 \
    {                                                                                                                                       \
        if (genContext.allowPartialResolve)                                                                                                 \
        {                                                                                                                                   \
            emitError(loc) << TSLANG_CODE(20043) << "function type result is not valid";                                                                            \
        }                                                                                                                                   \
                                                                                                                                            \
        return mlir::failure();                                                                                                             \
    }            

using VariablePairT = std::pair<mlir::Value, ts::VariableDeclarationDOM::TypePtr>;
using SymbolTableScopeT = llvm::ScopedHashTableScope<StringRef, VariablePairT>;

// see MLIRGenImpl::boundRefMaterializedCache
using BoundRefCacheScopeT = llvm::ScopedHashTableScope<mlir::Value, mlir::Value>;

typedef std::pair<mlir::Type, StringRef> SafeTypeKeyType;
// the type a test narrowed a place to, and how much of the function that may run other code was made before it
// (MLIRGenImpl::codeRunCount)
struct NarrowedPlaceType
{
    mlir::Type type;
    size_t codeRunBefore = 0;
    // tested for its truth, and read as it is declared (`if (o.p) o.p.v` of a `p: C | null`): the type is what is there, asked
    // for where a member of it is read
    bool presentOnly = false;
};
using SafeTypesMapScopeT = llvm::ScopedHashTableScope<SafeTypeKeyType, NarrowedPlaceType>;

#endif // MLIR_TYPESCRIPT_MLIRGENLOGIC_MLIRDEFINES_H_