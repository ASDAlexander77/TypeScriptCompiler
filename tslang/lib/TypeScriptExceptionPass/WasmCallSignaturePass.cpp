#include "TypeScript/Pass/WasmCallSignaturePass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

namespace
{

// The wasm values a value of the type is passed in: a struct or an array is passed by its members
void appendWasmTypes(Type *type, const DataLayout &layout, SmallVectorImpl<Type *> &result)
{
    if (auto *structType = dyn_cast<StructType>(type))
    {
        for (auto *element : structType->elements())
        {
            appendWasmTypes(element, layout, result);
        }

        return;
    }

    if (auto *arrayType = dyn_cast<ArrayType>(type))
    {
        for (uint64_t i = 0; i < arrayType->getNumElements(); i++)
        {
            appendWasmTypes(arrayType->getElementType(), layout, result);
        }

        return;
    }

    if (type->isPointerTy())
    {
        type = layout.getIntPtrType(type);
    }

    if (type->isIntegerTy())
    {
        auto &context = type->getContext();
        auto bits = type->getIntegerBitWidth();
        if (bits <= 32)
        {
            result.push_back(Type::getInt32Ty(context));
            return;
        }

        for (unsigned done = 0; done < bits; done += 64)
        {
            result.push_back(Type::getInt64Ty(context));
        }

        return;
    }

    result.push_back(type);
}

// The result's types first, then a null, then those of the parameters. A result of more than one value is written where
// a first parameter points
SmallVector<Type *, 16> wasmSignature(FunctionType *functionType, const DataLayout &layout)
{
    SmallVector<Type *, 16> signature;
    auto *resultType = functionType->getReturnType();
    if (!resultType->isVoidTy())
    {
        appendWasmTypes(resultType, layout, signature);
    }

    auto isResultInMemory = signature.size() > 1;
    if (isResultInMemory)
    {
        signature.clear();
    }

    signature.push_back(nullptr);
    if (isResultInMemory)
    {
        appendWasmTypes(PointerType::getUnqual(functionType->getContext()), layout, signature);
    }

    for (auto *param : functionType->params())
    {
        appendWasmTypes(param, layout, signature);
    }

    return signature;
}

bool hasAggregate(FunctionType *functionType)
{
    return functionType->getReturnType()->isAggregateType() ||
           any_of(functionType->params(), [](Type *param) { return param->isAggregateType(); });
}

} // namespace

PreservedAnalyses ts::WasmCallSignaturePass::run(Module &M, ModuleAnalysisManager &)
{
    auto &layout = M.getDataLayout();

    SmallVector<CallBase *, 8> invalidCalls;
    for (auto &function : M)
    {
        auto *functionType = function.getFunctionType();
        for (auto *user : function.users())
        {
            auto *call = dyn_cast<CallBase>(user);
            if (!call || call->getCalledOperand() != &function)
            {
                continue;
            }

            auto *callType = call->getFunctionType();
            if (callType == functionType || callType->isVarArg() || functionType->isVarArg() ||
                !(hasAggregate(callType) || hasAggregate(functionType)))
            {
                // the same type, or one LLVM repairs
                continue;
            }

            if (wasmSignature(callType, layout) != wasmSignature(functionType, layout))
            {
                invalidCalls.push_back(call);
            }
        }
    }

    // a call that follows another of them in its block is removed with what follows that one
    SmallVector<WeakTrackingVH, 8> calls(invalidCalls.begin(), invalidCalls.end());
    for (auto &handle : calls)
    {
        if (auto *call = dyn_cast_or_null<CallBase>(static_cast<Value *>(handle)))
        {
            changeToUnreachable(call);
        }
    }

    return calls.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
}
