#include "TypeScript/Pass/HeldObjectLoadsPass.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace llvm;

namespace
{

// what stands for the object of a null pointer: every field read through it is 0
const unsigned ZeroBlockBytes = 64;

StringRef tagName(const Instruction *access)
{
    auto *tag = access ? access->getMetadata(LLVMContext::MD_tbaa) : nullptr;
    auto *type = tag && tag->getNumOperands() > 1 ? dyn_cast_or_null<MDNode>(tag->getOperand(1)) : nullptr;
    auto *name = type && type->getNumOperands() > 0 ? dyn_cast<MDString>(type->getOperand(0)) : nullptr;
    return name ? name->getString() : StringRef();
}

bool isObjectField(const Instruction *access)
{
    return tagName(access) == "object field";
}

// a read of a class instance, a Shared box or an array: what it reads through is a reference of that kind
bool readsObject(const Instruction *access)
{
    auto name = tagName(access);
    return name == "object field" || name == "shared value" || name == "array header";
}

// the object at `base` is there at `at`: a local, a global, or one read or written on every way to `at` - as far as
// `end` bytes from `base`, or anywhere in it when both that access and this one are of a class instance's fields
bool isThere(Value *base, int64_t end, bool field, Instruction *at, const DominatorTree &DT, const DataLayout &DL)
{
    if (isa<AllocaInst>(base) || isa<GlobalVariable>(base))
    {
        return true;
    }

    SmallVector<std::pair<Value *, int64_t>, 8> work{{base, 0}};
    for (unsigned budget = 64; !work.empty() && budget > 0; budget--)
    {
        auto [pointer, offset] = work.pop_back_val();
        for (auto *user : pointer->users())
        {
            auto *access = dyn_cast<Instruction>(user);
            if (!access)
            {
                continue;
            }

            Type *accessed = nullptr;
            if (auto *load = dyn_cast<LoadInst>(access); load && load->getPointerOperand() == pointer)
            {
                accessed = load->getType();
            }
            else if (auto *store = dyn_cast<StoreInst>(access); store && store->getPointerOperand() == pointer)
            {
                accessed = store->getValueOperand()->getType();
            }

            if (accessed)
            {
                auto covers = offset + (int64_t)DL.getTypeStoreSize(accessed).getFixedValue() >= end;
                if ((covers || (field && isObjectField(access))) && DT.dominates(access, at))
                {
                    return true;
                }
            }
            else if (auto *element = dyn_cast<GetElementPtrInst>(access))
            {
                APInt step(DL.getIndexTypeSizeInBits(element->getType()), 0);
                if (element->getPointerOperand() == pointer && element->accumulateConstantOffset(DL, step))
                {
                    work.push_back({element, offset + step.getSExtValue()});
                }
            }
        }
    }

    return false;
}

} // namespace

PreservedAnalyses ts::HeldObjectLoadsPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &LI = FAM.getResult<LoopAnalysis>(F);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &AA = FAM.getResult<AAManager>(F);
    const auto &DL = F.getDataLayout();

    GlobalVariable *zeros = nullptr;
    auto zeroBlock = [&]() {
        if (!zeros)
        {
            auto *type = ArrayType::get(Type::getInt8Ty(F.getContext()), ZeroBlockBytes);
            zeros = F.getParent()->getGlobalVariable("__ts_zero_block", true);
            if (!zeros)
            {
                zeros = new GlobalVariable(*F.getParent(), type, true, GlobalValue::InternalLinkage,
                                           ConstantAggregateZero::get(type), "__ts_zero_block");
                zeros->setAlignment(Align(16));
            }
        }

        return zeros;
    };

    auto changed = false;
    // (the innermost first: what is put in front of it is then inside the loop around it)
    auto loops = LI.getLoopsInPreorder();
    for (auto *loop : reverse(loops))
    {
        auto *preheader = loop->getLoopPreheader();
        if (!preheader)
        {
            // (a loop entered straight from a test - a copy another pass made - gets a block of its own in front)
            preheader = InsertPreheaderForLoop(loop, &DT, &LI, nullptr, /*PreserveLCSSA=*/false);
            changed |= preheader != nullptr;
        }

        if (!preheader)
        {
            continue;
        }

        SmallVector<StoreInst *, 8> stores;
        SmallVector<LoadInst *, 16> loads;
        auto writes = false;
        for (auto *block : loop->blocks())
        {
            for (auto &instruction : *block)
            {
                if (auto *store = dyn_cast<StoreInst>(&instruction))
                {
                    stores.push_back(store);
                    writes |= !store->isSimple();
                }
                else if (auto *load = dyn_cast<LoadInst>(&instruction))
                {
                    loads.push_back(load);
                }
                else if (instruction.mayWriteToMemory() || instruction.mayThrow())
                {
                    writes = true;
                }
            }
        }

        if (writes)
        {
            continue;
        }

        auto *at = preheader->getTerminator();
        SmallVector<BasicBlock *, 4> exiting;
        loop->getExitingBlocks(exiting);
        for (auto again = true; again;)
        {
            again = false;
            for (auto *&load : loads)
            {
                if (!load || !load->isSimple() || !(load->getType()->isPointerTy() || load->getType()->isIntegerTy()))
                {
                    continue;
                }

                APInt offset(DL.getIndexTypeSizeInBits(load->getPointerOperandType()), 0);
                auto *base = load->getPointerOperand()->stripAndAccumulateConstantOffsets(DL, offset, true);
                if (!loop->isLoopInvariant(base))
                {
                    continue;
                }

                auto start = offset.getSExtValue();
                auto end = start + (int64_t)DL.getTypeStoreSize(load->getType()).getFixedValue();
                if (start < 0 || end > ZeroBlockBytes)
                {
                    continue;
                }

                auto place = MemoryLocation::get(load);
                if (any_of(stores, [&](StoreInst *store) { return !AA.isNoAlias(MemoryLocation::get(store), place); }))
                {
                    continue;
                }

                IRBuilder<> builder(at);
                Value *from = nullptr;
                // (a read every round comes to before it can leave the loop is made in the first round anyway:
                // the loop calls nothing, so nothing stops it on the way there)
                auto everyRound = all_of(exiting, [&](BasicBlock *block) { return DT.dominates(load->getParent(), block); });
                if (everyRound || isThere(base, end, isObjectField(load), at, DT, DL))
                {
                    from = base;
                }
                else if (held && readsObject(load))
                {
                    from = builder.CreateSelect(builder.CreateIsNull(base), zeroBlock(), base);
                }
                else
                {
                    continue;
                }

                auto *address = start ? builder.CreatePtrAdd(from, builder.getInt64(start)) : from;
                auto *early = builder.CreateAlignedLoad(load->getType(), address, load->getAlign());
                early->setMetadata(LLVMContext::MD_tbaa, load->getMetadata(LLVMContext::MD_tbaa));
                early->takeName(load);
                load->replaceAllUsesWith(early);
                load->eraseFromParent();
                load = nullptr;
                again = changed = true;
            }
        }
    }

    if (!changed)
    {
        return PreservedAnalyses::all();
    }

    // (a preheader may have been made: the tree and the loops are kept up to date, nothing else is promised)
    PreservedAnalyses preserved;
    preserved.preserve<DominatorTreeAnalysis>();
    preserved.preserve<LoopAnalysis>();
    return preserved;
}
