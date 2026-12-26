#include "TypeScript/Pass/CarriedFieldPass.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"

using namespace llvm;

namespace
{

// the block of zero bytes a null `any` is read as (AnyLogic::boxOf)
constexpr auto NULL_BOX = ".null_any_box";
// in an `any`'s box, where its tag is: the name in a type's descriptor
constexpr int64_t TAG_OFFSET = 8;
// a type's descriptor, which holds its name
constexpr auto TYPE_DESCRIPTOR = "td_";
// frees a block: it reads and writes no field
constexpr auto BLOCK_FREE = "__tslang_heap_free";
constexpr unsigned MAX_STEPS = 16;
constexpr unsigned MAX_SLOTS = 4;

class Promotion
{
    Function &F;
    Loop &L;
    DominatorTree &DT;
    LoopInfo &LI;
    AAResults &AA;
    GlobalVariable *nullBox;
    const DataLayout &layout;

    // the field's address, the same all through the loop
    Value *slot;
    MemoryLocation where;
    // the reads and stores of it in the loop
    SmallVector<Instruction *, 8> accesses;
    // the values the field holds: read from it, stored into it, and the phis and selects of those
    SmallPtrSet<Value *, 16> carried;
    // the calls that may read or write it
    SmallVector<CallBase *, 4> clobbers;
    SmallVector<BasicBlock *, 4> exits;

  public:
    Promotion(Function &F, Loop &L, DominatorTree &DT, LoopInfo &LI, AAResults &AA, GlobalVariable *nullBox, Value *slot)
        : F(F), L(L), DT(DT), LI(LI), AA(AA), nullBox(nullBox), layout(F.getDataLayout()), slot(slot),
          where(slot, LocationSize::precise(layout.getPointerSize()))
    {
    }

    bool analyse()
    {
        auto *preheader = L.getLoopPreheader();
        auto *latch = L.getLoopLatch();
        if (!preheader || !latch)
        {
            return false;
        }

        SmallPtrSet<Value *, 8> stored;
        auto everyPass = false;
        for (auto *block : L.blocks())
        {
            // (a handler in the loop goes on in it with the field as the call that threw left it)
            if (block->isEHPad())
            {
                return false;
            }

            for (auto &instruction : *block)
            {
                auto *load = dyn_cast<LoadInst>(&instruction);
                auto *store = dyn_cast<StoreInst>(&instruction);
                if (load && load->getPointerOperand() == slot)
                {
                    if (!load->isSimple() || !load->getType()->isPointerTy())
                    {
                        return false;
                    }

                    accesses.push_back(load);
                }
                else if (store && store->getPointerOperand() == slot)
                {
                    if (!store->isSimple() || !store->getValueOperand()->getType()->isPointerTy() || store->getValueOperand() == slot)
                    {
                        return false;
                    }

                    accesses.push_back(store);
                    stored.insert(store->getValueOperand());
                    everyPass |= DT.dominates(block, latch);
                }
            }
        }

        // stored on every pass: what is stored where the loop is left is what the field would hold there
        if (!everyPass)
        {
            return false;
        }

        collectCarried(stored);

        // an `any`: read through the block a null one is read as
        auto isAny = any_of(nullBox->users(), [&](User *user) {
            auto *select = dyn_cast<SelectInst>(user);
            return select && select->getFunction() == &F
                   && (carried.count(select->getTrueValue()) || carried.count(select->getFalseValue()));
        });
        if (!isAny)
        {
            return false;
        }

        // the field is there to be read before the loop: it is read or stored there, with no call after that
        if (!readBefore(preheader))
        {
            return false;
        }

        for (auto *block : L.blocks())
        {
            for (auto &instruction : *block)
            {
                if (is_contained(accesses, &instruction) || !instruction.mayReadOrWriteMemory())
                {
                    continue;
                }

                if (auto *call = dyn_cast<CallBase>(&instruction))
                {
                    if (isQuiet(call))
                    {
                        continue;
                    }

                    // stored before it and read after it: not on every pass, which would be all there is now
                    auto *invoke = dyn_cast<InvokeInst>(call);
                    if (DT.dominates(block, latch) || call->isMustTailCall() || isa<CallBrInst>(call)
                        || (invoke && (!L.contains(invoke->getNormalDest()) || invoke->getNormalDest()->isEHPad())))
                    {
                        return false;
                    }

                    clobbers.push_back(call);
                    continue;
                }

                if (isa<FenceInst>(instruction))
                {
                    continue;
                }

                Value *pointer = nullptr;
                if (auto *load = dyn_cast<LoadInst>(&instruction))
                {
                    pointer = load->getPointerOperand();
                }
                else if (auto *store = dyn_cast<StoreInst>(&instruction))
                {
                    pointer = store->getPointerOperand();
                }
                else if (auto *atomic = dyn_cast<AtomicRMWInst>(&instruction))
                {
                    pointer = atomic->getPointerOperand();
                }
                else if (auto *exchange = dyn_cast<AtomicCmpXchgInst>(&instruction))
                {
                    pointer = exchange->getPointerOperand();
                }

                if (!pointer || !isApart(&instruction, pointer))
                {
                    return false;
                }
            }
        }

        // where the loop is left: after a call that threw, which had the field stored before it, or to a block of
        // code only the loop goes to
        L.getUniqueExitBlocks(exits);
        for (auto *exit : exits)
        {
            if (exit->isEHPad())
            {
                continue;
            }

            if (any_of(predecessors(exit), [&](BasicBlock *from) { return !L.contains(from); }))
            {
                return false;
            }
        }

        return true;
    }

    void change()
    {
        auto *type = PointerType::getUnqual(F.getContext());
        auto read = [&](BasicBlock::iterator at) { return new LoadInst(type, slot, "", false, layout.getPointerABIAlignment(0), at); };
        auto write = [&](Value *value, BasicBlock::iterator at) {
            return new StoreInst(value, slot, false, layout.getPointerABIAlignment(0), at);
        };

        // Reads and stores that change nothing as the loop is now, put where the field has to hold its value: those
        // of them that are among `accesses` go when the field is carried, and leave the others with what is carried
        auto *before = read(L.getLoopPreheader()->getTerminator()->getIterator());
        for (auto *call : clobbers)
        {
            auto *held = read(call->getIterator());
            accesses.push_back(held);
            write(held, call->getIterator());

            // (after a call that may throw: where only that call goes on to)
            auto *invoke = dyn_cast<InvokeInst>(call);
            auto *next = invoke ? invoke->getNormalDest() : nullptr;
            if (next && !next->getSinglePredecessor())
            {
                next = SplitEdge(invoke->getParent(), next, &DT, &LI);
            }

            auto after = next ? next->getFirstInsertionPt() : std::next(call->getIterator());
            auto *found = read(after);
            accesses.push_back(write(found, after));
        }

        for (auto *exit : exits)
        {
            if (!exit->isEHPad())
            {
                auto at = exit->getFirstInsertionPt();
                auto *held = read(at);
                accesses.push_back(held);
                write(held, at);
            }
        }

        SSAUpdater updater;
        LoadAndStorePromoter promoter(ArrayRef<const Instruction *>(accesses.data(), accesses.size()), updater);
        updater.AddAvailableValue(L.getLoopPreheader(), before);
        promoter.run(accesses);
        if (before->use_empty())
        {
            before->eraseFromParent();
        }
    }

  private:
    void collectCarried(const SmallPtrSetImpl<Value *> &stored)
    {
        for (auto *value : stored)
        {
            carried.insert(value);
        }

        for (auto *user : slot->users())
        {
            auto *load = dyn_cast<LoadInst>(user);
            if (load && load->getPointerOperand() == slot && load->getFunction() == &F)
            {
                carried.insert(load);
            }
        }

        auto isOne = [&](Value *value) { return carried.count(value) || isa<ConstantPointerNull>(value); };
        SmallVector<Value *, 16> work(carried.begin(), carried.end());
        while (!work.empty())
        {
            auto *value = work.pop_back_val();
            for (auto *user : value->users())
            {
                auto *phi = dyn_cast<PHINode>(user);
                auto *select = dyn_cast<SelectInst>(user);
                if ((phi && all_of(phi->incoming_values(), [&](Use &from) { return isOne(from.get()); }))
                    || (select && isOne(select->getTrueValue()) && isOne(select->getFalseValue())))
                {
                    if (carried.insert(user).second)
                    {
                        work.push_back(user);
                    }
                }
            }
        }
    }

    bool readBefore(BasicBlock *preheader)
    {
        auto found = false;
        for (auto &instruction : *preheader)
        {
            auto *load = dyn_cast<LoadInst>(&instruction);
            auto *store = dyn_cast<StoreInst>(&instruction);
            if ((load && load->getPointerOperand() == slot) || (store && store->getPointerOperand() == slot))
            {
                found = true;
            }
            else if (isa<CallBase>(instruction) && !isa<IntrinsicInst>(instruction))
            {
                found = false;
            }
        }

        return found;
    }

    // a call that neither reads nor writes the field, and does not leave the function with it out of date
    bool isQuiet(CallBase *call)
    {
        if (isa<InvokeInst>(call) || isa<CallBrInst>(call))
        {
            return false;
        }

        if (isa<DbgInfoIntrinsic>(call) || isa<LifetimeIntrinsic>(call))
        {
            return true;
        }

        // makes a block or frees one
        auto *callee = call->getCalledFunction();
        auto kind = call->getFnAttr(Attribute::AllocKind);
        if ((kind.isValid() && (kind.getAllocKind() & AllocFnKind::Alloc) != AllocFnKind::Unknown)
            || (kind.isValid() && (kind.getAllocKind() & AllocFnKind::Free) != AllocFnKind::Unknown)
            || (callee && callee->getName() == BLOCK_FREE))
        {
            return true;
        }

        return call->doesNotThrow() && !isModOrRefSet(AA.getModRefInfo(call, where));
    }

    // the address `pointer` is of, as an offset into a box the field holds
    std::optional<int64_t> inBox(Value *pointer)
    {
        int64_t offset = 0;
        for (unsigned step = 0; step < MAX_STEPS; step++)
        {
            if (carried.count(pointer))
            {
                return offset;
            }

            if (auto *address = dyn_cast<GetElementPtrInst>(pointer))
            {
                APInt by(layout.getIndexTypeSizeInBits(address->getType()), 0);
                if (!address->accumulateConstantOffset(layout, by))
                {
                    return std::nullopt;
                }

                offset += by.getSExtValue();
                pointer = address->getPointerOperand();
                continue;
            }

            // (a null one is read as a block of zero bytes)
            auto *select = dyn_cast<SelectInst>(pointer);
            if (select && isa<Constant>(select->getTrueValue()) != isa<Constant>(select->getFalseValue()))
            {
                pointer = isa<Constant>(select->getTrueValue()) ? select->getFalseValue() : select->getTrueValue();
                continue;
            }

            return std::nullopt;
        }

        return std::nullopt;
    }

    // the tag of a box made in this function (one made to be an operand, and released after): where a type's name
    // was stored into a new block
    bool isTagOfNew(Value *pointer)
    {
        auto *call = dyn_cast<CallBase>(getUnderlyingObject(pointer));
        auto kind = call ? call->getFnAttr(Attribute::AllocKind) : Attribute();
        if (!kind.isValid() || (kind.getAllocKind() & AllocFnKind::Alloc) == AllocFnKind::Unknown)
        {
            return false;
        }

        return any_of(pointer->users(), [&](User *user) {
            auto *store = dyn_cast<StoreInst>(user);
            auto *name = store && store->getPointerOperand() == pointer ? dyn_cast<Constant>(store->getValueOperand()) : nullptr;
            auto *descriptor = name && name->getType()->isPointerTy() ? dyn_cast<GlobalVariable>(name->stripInBoundsConstantOffsets()) : nullptr;
            return descriptor && descriptor->getName().starts_with(TYPE_DESCRIPTOR);
        });
    }

    // memory that is not the field: a box the field holds, the type's name a box's tag points at, or what LLVM knows
    // to be apart
    bool isApart(Instruction *access, Value *pointer)
    {
        if (inBox(pointer))
        {
            return true;
        }

        if (auto *load = dyn_cast<LoadInst>(access))
        {
            auto *from = pointer;
            for (unsigned step = 0; step < MAX_STEPS; step++)
            {
                if (auto *address = dyn_cast<GetElementPtrInst>(from))
                {
                    from = address->getPointerOperand();
                    continue;
                }

                auto *select = dyn_cast<SelectInst>(from);
                if (select && isa<Constant>(select->getTrueValue()) != isa<Constant>(select->getFalseValue()))
                {
                    from = isa<Constant>(select->getTrueValue()) ? select->getFalseValue() : select->getTrueValue();
                    continue;
                }

                break;
            }

            auto *tag = dyn_cast<LoadInst>(from);
            if (tag && (inBox(tag->getPointerOperand()) == TAG_OFFSET || isTagOfNew(tag->getPointerOperand())))
            {
                return true;
            }

            return AA.isNoAlias(MemoryLocation::get(load), where);
        }

        if (auto *store = dyn_cast<StoreInst>(access))
        {
            return AA.isNoAlias(MemoryLocation::get(store), where);
        }

        // (the count of a box made here, taken down)
        if (auto *atomic = dyn_cast<AtomicRMWInst>(access))
        {
            return AA.isNoAlias(MemoryLocation::get(atomic), where);
        }

        if (auto *exchange = dyn_cast<AtomicCmpXchgInst>(access))
        {
            return AA.isNoAlias(MemoryLocation::get(exchange), where);
        }

        return false;
    }
};

} // namespace

PreservedAnalyses ts::CarriedFieldPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto *nullBox = F.getParent()->getNamedGlobal(NULL_BOX);
    if (!nullBox || nullBox->use_empty())
    {
        return PreservedAnalyses::all();
    }

    auto &LI = FAM.getResult<LoopAnalysis>(F);
    if (LI.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &AA = FAM.getResult<AAManager>(F);
    auto changed = false;
    // the inner loops first
    auto loops = LI.getLoopsInPreorder();
    for (auto *loop : reverse(loops))
    {
        SmallVector<Value *, 4> slots;
        for (auto *block : loop->blocks())
        {
            for (auto &instruction : *block)
            {
                auto *store = dyn_cast<StoreInst>(&instruction);
                if (!store || !store->getValueOperand()->getType()->isPointerTy())
                {
                    continue;
                }

                auto *slot = store->getPointerOperand();
                auto *made = dyn_cast<Instruction>(slot);
                if ((made && loop->contains(made)) || (isa<Constant>(slot) && !isa<GlobalVariable>(slot)) || is_contained(slots, slot))
                {
                    continue;
                }

                if (slots.size() < MAX_SLOTS)
                {
                    slots.push_back(slot);
                }
            }
        }

        for (auto *slot : slots)
        {
            Promotion promotion(F, *loop, DT, LI, AA, nullBox, slot);
            if (promotion.analyse())
            {
                promotion.change();
                changed = true;
            }
        }
    }

    if (!changed)
    {
        return PreservedAnalyses::all();
    }

    PreservedAnalyses preserved;
    preserved.preserve<DominatorTreeAnalysis>();
    preserved.preserve<LoopAnalysis>();
    return preserved;
}
