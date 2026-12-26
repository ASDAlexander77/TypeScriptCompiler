#include "TypeScript/Pass/ConstructorFieldsPass.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

namespace
{

// the longest constructor looked at, and the most fields told of one
const unsigned MaxInstructions = 2000;
const unsigned MaxFields = 8;

// a field of `this` that holds `value` - a constant or an argument of the constructor - when it returns
struct Field
{
    StoreInst *store;
    int64_t offset;
};

// what `pointer` is taken from: `self` (on some way), something else, or not told
enum class From { Self, Other, Unknown };

From takenFrom(const Value *pointer, const Value *self)
{
    // (through the phis and selects on the way)
    SmallVector<const Value *, 4> objects;
    getUnderlyingObjects(pointer, objects);
    auto result = From::Other;
    for (auto *object : objects)
    {
        if (object == self)
        {
            return From::Self;
        }

        if (isa<PHINode>(object) || isa<SelectInst>(object))
        {
            result = From::Unknown;
        }
    }

    return result;
}

// Whether `instruction` may write the object `self` points to. The object is one just made, that nothing else has
// the address of (the callers checked are those, and the constructor does not give it away): a write through a
// pointer not taken from `self`, and a call given none, cannot reach it.
bool mayWriteSelf(const Instruction &instruction, const Value *self)
{
    const Value *address = nullptr;
    if (auto *store = dyn_cast<StoreInst>(&instruction))
    {
        address = store->getPointerOperand();
    }
    else if (auto *exchange = dyn_cast<AtomicRMWInst>(&instruction))
    {
        address = exchange->getPointerOperand();
    }
    else if (auto *exchange = dyn_cast<AtomicCmpXchgInst>(&instruction))
    {
        address = exchange->getPointerOperand();
    }

    if (address)
    {
        return takenFrom(address, self) != From::Other;
    }

    // (a barrier, of a count taken down, orders what other threads see and writes nothing; nor does the pad
    // a handler starts with)
    if (isa<FenceInst>(instruction) || instruction.isEHPad())
    {
        return false;
    }

    auto *call = dyn_cast<CallBase>(&instruction);
    return !call || any_of(call->args(), [&](const Use &argument) {
        return argument->getType()->isPointerTy() && takenFrom(argument, self) != From::Other;
    });
}

void fieldsOf(Function &constructor, FunctionAnalysisManager &fam, SmallVectorImpl<Field> &fields)
{
    if (constructor.isDeclaration() || constructor.arg_empty() || !constructor.getArg(0)->getType()->isPointerTy() ||
        constructor.isVarArg() || constructor.getInstructionCount() > MaxInstructions)
    {
        return;
    }

    auto *self = constructor.getArg(0);
    // (the constructor keeps the address of the object nowhere)
    // (its address may be looked at - compared with null - but not kept: what can be written through)
    if (capturesAnyProvenance(PointerMayBeCaptured(self, CaptureComponents::Provenance, capturesAnyProvenance).WithRet))
    {
        return;
    }

    const auto &layout = constructor.getDataLayout();
    SmallVector<ReturnInst *, 2> returns;
    SmallVector<Field, 8> stored;
    for (auto &instruction : instructions(constructor))
    {
        if (auto *returned = dyn_cast<ReturnInst>(&instruction))
        {
            returns.push_back(returned);
        }

        auto *store = dyn_cast<StoreInst>(&instruction);
        auto *value = store ? store->getValueOperand() : nullptr;
        if (!store || !store->isSimple() || !value->getType()->isIntegerTy() || !(isa<ConstantInt>(value) || isa<Argument>(value)))
        {
            continue;
        }

        APInt offset(layout.getIndexTypeSizeInBits(store->getPointerOperandType()), 0);
        if (store->getPointerOperand()->stripAndAccumulateConstantOffsets(layout, offset, true) == self && !offset.isNegative())
        {
            stored.push_back({store, offset.getSExtValue()});
        }
    }

    if (stored.empty() || returns.empty())
    {
        return;
    }

    auto &dt = fam.getResult<DominatorTreeAnalysis>(constructor);
    auto &loops = fam.getResult<LoopAnalysis>(constructor);
    auto &aa = fam.getResult<AAManager>(constructor);
    for (auto &field : stored)
    {
        if (fields.size() == MaxFields)
        {
            break;
        }

        if (!all_of(returns, [&](ReturnInst *returned) { return dt.dominates(field.store, returned); }))
        {
            continue;
        }

        // nothing that may come after the store writes the field
        auto place = MemoryLocation::get(field.store);
        auto written = false;
        for (auto &instruction : instructions(constructor))
        {
            if (&instruction == field.store || !instruction.mayWriteToMemory() || !mayWriteSelf(instruction, self) ||
                !isModSet(aa.getModRefInfo(&instruction, place)))
            {
                continue;
            }

            if (isPotentiallyReachable(field.store, &instruction, nullptr, &dt, &loops))
            {
                written = true;
                break;
            }
        }

        if (!written)
        {
            fields.push_back(field);
        }
    }
}

} // namespace

PreservedAnalyses ts::ConstructorFieldsPass::run(Module &M, ModuleAnalysisManager &MAM)
{
    auto &fam = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
    auto changed = false;
    for (auto &constructor : M)
    {
        // (a constructor by its name: `Class.constructor`, `Class.constructor#1` for one of several)
        if (!constructor.getName().contains(".constructor") || constructor.use_empty())
        {
            continue;
        }

        SmallVector<CallBase *, 8> calls;
        for (auto *user : constructor.users())
        {
            auto *call = dyn_cast<CallBase>(user);
            if (call && call->getCalledFunction() == &constructor && call->getFunction() != &constructor &&
                call->arg_size() == constructor.arg_size() && !call->isMustTailCall())
            {
                calls.push_back(call);
            }
        }

        if (calls.empty())
        {
            continue;
        }

        SmallVector<Field, MaxFields> fields;
        fieldsOf(constructor, fam, fields);
        if (fields.empty())
        {
            continue;
        }

        for (auto *call : calls)
        {
            Instruction *after = nullptr;
            if (auto *invoke = dyn_cast<InvokeInst>(call))
            {
                // (the way on from the call alone: another way into that block has not made the object)
                auto *next = invoke->getNormalDest();
                after = next->getSinglePredecessor() ? &*next->getFirstInsertionPt() : nullptr;
            }
            else
            {
                after = call->getNextNode();
            }

            // the object is one the caller has just made and given to nothing before this call
            auto *object = getUnderlyingObject(call->getArgOperand(0));
            if (!after || !isNoAliasCall(object) ||
                capturesAnyProvenance(PointerMayBeCapturedBefore(object, /*ReturnCaptures=*/true, call,
                                                                 &fam.getResult<DominatorTreeAnalysis>(*call->getFunction()),
                                                                 /*IncludeI=*/false, CaptureComponents::Provenance, capturesAnyProvenance)))
            {
                continue;
            }

            IRBuilder<> builder(after);
            for (auto &field : fields)
            {
                Value *value = field.store->getValueOperand();
                if (auto *argument = dyn_cast<Argument>(value))
                {
                    value = call->getArgOperand(argument->getArgNo());
                }

                if (value->getType() != field.store->getValueOperand()->getType())
                {
                    continue;
                }

                auto *address = builder.CreatePtrAdd(call->getArgOperand(0), builder.getInt64(field.offset));
                auto *told = builder.CreateAlignedStore(value, address, field.store->getAlign());
                told->setMetadata(LLVMContext::MD_tbaa, field.store->getMetadata(LLVMContext::MD_tbaa));
                changed = true;
            }
        }
    }

    if (!changed)
    {
        return PreservedAnalyses::all();
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
