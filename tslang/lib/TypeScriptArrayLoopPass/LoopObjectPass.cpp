#include "TypeScript/Pass/LoopObjectPass.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Transforms/Scalar/CorrelatedValuePropagation.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/SCCP.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/Local.h"

#include <map>
#include <tuple>

using namespace llvm;

namespace
{

// more than these are left as they are
constexpr unsigned MAX_PHIS = 16;
constexpr unsigned MAX_FIELDS = 32;

bool isFree(const CallBase &call)
{
    auto *callee = call.getCalledFunction();
    if (!callee || call.arg_size() != 1)
    {
        return false;
    }

    auto kind = call.getFnAttr(Attribute::AllocKind);
    return (kind.isValid() && (kind.getAllocKind() & AllocFnKind::Free) != AllocFnKind::Unknown)
           || callee->getName() == "__tslang_heap_free" || callee->getName() == "GC_free";
}

// the size of the block `value` makes: a new one of a known size, on the heap or in the frame; none for another value
std::optional<int64_t> blockSize(const DataLayout &layout, const Value *value)
{
    if (auto *local = dyn_cast<AllocaInst>(value))
    {
        auto size = local->getAllocationSize(layout);
        return size && !size->isScalable() ? std::optional<int64_t>(size->getFixedValue()) : std::nullopt;
    }

    auto *call = dyn_cast<CallInst>(value);
    if (!call || !call->getCalledFunction())
    {
        return std::nullopt;
    }

    auto kind = call->getFnAttr(Attribute::AllocKind);
    if (!kind.isValid() || (kind.getAllocKind() & AllocFnKind::Alloc) == AllocFnKind::Unknown
        || (kind.getAllocKind() & AllocFnKind::Aligned) != AllocFnKind::Unknown)
    {
        return std::nullopt;
    }

    int64_t size = 1;
    for (auto &argument : call->args())
    {
        auto *constant = dyn_cast<ConstantInt>(argument);
        if (!constant || constant->getValue().getActiveBits() > 24)
        {
            return std::nullopt;
        }

        size *= constant->getSExtValue();
    }

    return size;
}

// a use of a block's memory, `offset` bytes from the pointer it is found from
struct Access
{
    Instruction *instruction;
    int64_t offset;
    // of what is written; the whole block's for a free
    int64_t size;
    bool reads;
    bool writes;
    bool frees = false;
};

struct Uses
{
    SmallVector<Access, 16> accesses;
    // compares with null
    SmallVector<ICmpInst *, 2> nullTests;
    // the pointers made of it, and marks of a local's life
    SmallSetVector<Instruction *, 16> pointers;
};

struct Site
{
    Instruction *block;
    int64_t size;
};

struct Incoming
{
    // one of the two
    PHINode *phi = nullptr;
    Instruction *site = nullptr;
    int64_t offset = 0;
};

// The phis that carry one another's objects, and the blocks those are.
class Web
{
    Function &function;
    const DataLayout &layout;
    SmallSetVector<PHINode *, 8> phis;
    MapVector<Instruction *, int64_t> sites;
    MapVector<Value *, Uses> uses;

  public:
    Web(Function &function) : function(function), layout(function.getDataLayout())
    {
    }

    bool contains(PHINode *phi) const
    {
        return phis.contains(phi);
    }

    // whether all there is to the objects is seen here
    bool collect(PHINode *first)
    {
        phis.insert(first);
        unsigned siteIndex = 0;
        // (the uses of an object may be further phis)
        for (unsigned index = 0; index < phis.size() || siteIndex < sites.size();)
        {
            if (index == phis.size())
            {
                if (!collectUses(sites.begin()[siteIndex++].first))
                {
                    return false;
                }

                continue;
            }

            if (phis.size() > MAX_PHIS)
            {
                return false;
            }

            auto *phi = phis[index++];
            for (unsigned way = 0; way < phi->getNumIncomingValues(); way++)
            {
                auto from = incomingOf(phi, way);
                auto *end = phi->getIncomingBlock(way)->getTerminator();
                // (nothing is read there)
                if (end->isEHPad() || phi->getIncomingBlock(way)->isEHPad())
                {
                    return false;
                }

                if (from.phi)
                {
                    phis.insert(from.phi);
                }
                else if (from.site)
                {
                    sites.insert({from.site, *blockSize(layout, from.site)});
                }
                else
                {
                    return false;
                }
            }

            if (!collectUses(phi))
            {
                return false;
            }
        }

        return true;
    }

    // Each load of a carried object's field is of the value the object had when it was carried here
    bool carryFields()
    {
        // the fields of each phi to carry: those read through it, and those another phi carries on
        MapVector<PHINode *, SmallSetVector<std::pair<int64_t, Type *>, 8>> fields;
        SmallVector<std::pair<PHINode *, std::pair<int64_t, Type *>>, 16> worklist;
        SmallVector<std::tuple<PHINode *, int64_t, LoadInst *>, 16> reads;
        auto need = [&](PHINode *phi, int64_t offset, Type *type) {
            if (fields[phi].insert({offset, type}))
            {
                worklist.push_back({phi, {offset, type}});
            }
        };

        for (auto *phi : phis)
        {
            for (auto &access : uses[phi].accesses)
            {
                if (auto *load = dyn_cast<LoadInst>(access.instruction))
                {
                    // (one read again after a change of it stays: the first read may leave no way to that place)
                    if (isWrittenBefore(phi, access.offset, access.size, load))
                    {
                        continue;
                    }

                    reads.push_back({phi, access.offset, load});
                    need(phi, access.offset, load->getType());
                }
            }
        }

        if (worklist.empty())
        {
            return false;
        }

        for (unsigned index = 0; index < worklist.size(); index++)
        {
            if (index > MAX_FIELDS)
            {
                return false;
            }

            auto [phi, field] = worklist[index];
            auto size = static_cast<int64_t>(layout.getTypeStoreSize(field.second).getFixedValue());
            for (unsigned way = 0; way < phi->getNumIncomingValues(); way++)
            {
                auto from = incomingOf(phi, way);
                auto *end = phi->getIncomingBlock(way)->getTerminator();
                auto offset = field.first + from.offset;
                if (from.phi)
                {
                    if (isWrittenBefore(from.phi, offset, size, end))
                    {
                        return false;
                    }

                    need(from.phi, offset, field.second);
                }
                // (the object's memory is there to be read, and still its)
                else if (offset < 0 || offset + size > sites[from.site] || isFreedBefore(from.site, end))
                {
                    return false;
                }
            }
        }

        std::map<std::tuple<PHINode *, int64_t, Type *>, PHINode *> carried;
        for (auto &[phi, field] : worklist)
        {
            carried[{phi, field.first, field.second}] =
                PHINode::Create(field.second, phi->getNumIncomingValues(), "carried", phi->getIterator());
        }

        for (auto &[phi, field] : worklist)
        {
            auto *value = carried[{phi, field.first, field.second}];
            SmallDenseMap<BasicBlock *, Value *> read;
            for (unsigned way = 0; way < phi->getNumIncomingValues(); way++)
            {
                auto *block = phi->getIncomingBlock(way);
                // (a switch may come from one block in several ways)
                auto &from = read[block];
                if (!from)
                {
                    auto incoming = incomingOf(phi, way);
                    auto offset = field.first + incoming.offset;
                    if (incoming.phi)
                    {
                        from = carried[{incoming.phi, offset, field.second}];
                    }
                    else if (auto *stored = storedValue(incoming.site, offset, field.second, block->getTerminator()))
                    {
                        from = stored;
                    }
                    else
                    {
                        IRBuilder<> builder(block->getTerminator());
                        auto *place = builder.CreateGEP(builder.getInt8Ty(), incoming.site, builder.getInt64(offset));
                        from = builder.CreateAlignedLoad(field.second, place, Align(1));
                    }
                }

                value->addIncoming(from, block);
            }
        }

        for (auto &[phi, offset, load] : reads)
        {
            load->replaceAllUsesWith(carried[{phi, offset, load->getType()}]);
            load->eraseFromParent();
        }

        for (auto *phi : phis)
        {
            // a new object is no null
            for (auto *test : uses[phi].nullTests)
            {
                test->replaceAllUsesWith(ConstantInt::getBool(test->getType(), test->getPredicate() == ICmpInst::ICMP_NE));
                test->eraseFromParent();
            }
        }

        return true;
    }

    // objects that are only written and freed are not made
    bool eraseUnread()
    {
        for (auto &[value, used] : uses)
        {
            if (!used.nullTests.empty() || any_of(used.accesses, [](const Access &access) { return access.reads; }))
            {
                return false;
            }
        }

        SmallVector<Instruction *, 32> dead;
        for (auto &[value, used] : uses)
        {
            for (auto &access : used.accesses)
            {
                dead.push_back(access.instruction);
            }

            dead.append(used.pointers.begin(), used.pointers.end());
        }

        dead.append(phis.begin(), phis.end());
        for (auto &site : sites)
        {
            dead.push_back(site.first);
        }

        for (auto *instruction : dead)
        {
            instruction->dropAllReferences();
        }

        for (auto *instruction : dead)
        {
            if (!instruction->use_empty())
            {
                instruction->replaceAllUsesWith(PoisonValue::get(instruction->getType()));
            }

            instruction->eraseFromParent();
        }

        return true;
    }

  private:
    Incoming incomingOf(PHINode *phi, unsigned way)
    {
        auto *value = phi->getIncomingValue(way);
        APInt offset(layout.getIndexTypeSizeInBits(value->getType()), 0);
        value = value->stripAndAccumulateConstantOffsets(layout, offset, /*AllowNonInbounds=*/true);
        Incoming from;
        from.offset = offset.getSExtValue();
        if (auto *other = dyn_cast<PHINode>(value))
        {
            from.phi = other;
        }
        else if (blockSize(layout, value))
        {
            from.site = cast<Instruction>(value);
        }

        return from;
    }

    bool collectUses(Instruction *object)
    {
        auto &used = uses[object];
        SmallVector<std::pair<Instruction *, int64_t>, 16> pointers{{object, 0}};
        while (!pointers.empty())
        {
            auto [pointer, offset] = pointers.pop_back_val();
            for (auto &use : pointer->uses())
            {
                auto *user = cast<Instruction>(use.getUser());
                auto sizeOf = [&](Type *type) -> int64_t {
                    auto size = layout.getTypeStoreSize(type);
                    return size.isScalable() ? -1 : static_cast<int64_t>(size.getFixedValue());
                };

                if (auto *step = dyn_cast<GetElementPtrInst>(user))
                {
                    APInt more(layout.getIndexTypeSizeInBits(step->getType()), 0);
                    if (!step->getType()->isPointerTy() || !step->accumulateConstantOffset(layout, more))
                    {
                        return false;
                    }

                    if (used.pointers.insert(step))
                    {
                        pointers.push_back({step, offset + more.getSExtValue()});
                    }
                }
                else if (auto *load = dyn_cast<LoadInst>(user))
                {
                    if (!load->isSimple() || sizeOf(load->getType()) <= 0)
                    {
                        return false;
                    }

                    used.accesses.push_back({load, offset, sizeOf(load->getType()), true, false});
                }
                else if (auto *store = dyn_cast<StoreInst>(user))
                {
                    if (!store->isSimple() || use.getOperandNo() != StoreInst::getPointerOperandIndex()
                        || sizeOf(store->getValueOperand()->getType()) < 0)
                    {
                        return false;
                    }

                    used.accesses.push_back({store, offset, sizeOf(store->getValueOperand()->getType()), false, true});
                }
                else if (auto *change = dyn_cast<AtomicRMWInst>(user))
                {
                    if (change->isVolatile() || use.getOperandNo() != AtomicRMWInst::getPointerOperandIndex())
                    {
                        return false;
                    }

                    // (nobody else sees the object: one whose old value is not used is a write)
                    used.accesses.push_back({change, offset, sizeOf(change->getType()), !change->use_empty(), true});
                }
                else if (auto *set = dyn_cast<MemSetInst>(user))
                {
                    auto *length = dyn_cast<ConstantInt>(set->getLength());
                    if (set->isVolatile() || !length || length->getValue().getActiveBits() > 24)
                    {
                        return false;
                    }

                    used.accesses.push_back({set, offset, length->getSExtValue(), false, true});
                }
                else if (auto *test = dyn_cast<ICmpInst>(user))
                {
                    if (!test->isEquality() || !isa<ConstantPointerNull>(test->getOperand(1 - use.getOperandNo())) || offset != 0)
                    {
                        return false;
                    }

                    used.nullTests.push_back(test);
                }
                else if (auto *phi = dyn_cast<PHINode>(user))
                {
                    phis.insert(phi);
                    if (phis.size() > MAX_PHIS)
                    {
                        return false;
                    }
                }
                else if (auto *mark = dyn_cast<LifetimeIntrinsic>(user))
                {
                    used.pointers.insert(mark);
                }
                else if (auto *call = dyn_cast<CallInst>(user); call && isFree(*call))
                {
                    used.accesses.push_back({call, 0, 0, false, true, /*frees=*/true});
                }
                // -mm=own: the rest of a release, which reads and writes the count in front of the object
                else if (auto *call = dyn_cast<CallInst>(user); call && call->getCalledFunction()
                         && call->getCalledFunction()->getName() == "__tslang_own_release_slow" && call->arg_size() == 1)
                {
                    used.accesses.push_back({call, offset - 4, 4, true, true});
                }
                else
                {
                    return false;
                }
            }
        }

        return true;
    }

    // whether `target` is reached from `start`, not entering `barrier`
    static bool reaches(const Instruction *start, const Instruction *target, const BasicBlock *barrier)
    {
        if (start->getParent() == target->getParent() && start->comesBefore(target))
        {
            return true;
        }

        return reaches(start->getParent(), target->getParent(), barrier);
    }

    // the same, from the end of `start`
    static bool reaches(const BasicBlock *start, const BasicBlock *target, const BasicBlock *barrier)
    {
        SmallVector<const BasicBlock *, 16> worklist{start};
        SmallPtrSet<const BasicBlock *, 16> seen;
        while (!worklist.empty())
        {
            for (auto *next : successors(worklist.pop_back_val()))
            {
                if (next == barrier || !seen.insert(next).second)
                {
                    continue;
                }

                if (next == target)
                {
                    return true;
                }

                worklist.push_back(next);
            }
        }

        return false;
    }

    // Whether the object `phi` carries may be written, `size` bytes from `offset` on, after it came to `phi` and before
    // `point`
    bool isWrittenBefore(PHINode *phi, int64_t offset, int64_t size, Instruction *point)
    {
        for (auto &[value, used] : uses)
        {
            auto *site = isa<PHINode>(value) ? nullptr : cast<Instruction>(value);
            for (auto &access : used.accesses)
            {
                auto *writer = access.instruction;
                if (!access.writes || writer == point || !reaches(writer, point, phi->getParent()))
                {
                    continue;
                }

                // a phi's pointer may be to another place in an object than this one's: all of it
                if (!site)
                {
                    if (value == phi && !access.frees && (access.offset >= offset + size || access.offset + access.size <= offset))
                    {
                        continue;
                    }

                    return true;
                }

                // of the block that makes it: one made since is another object
                if (site->getParent() == writer->getParent() ? !isa<AllocaInst>(site)
                                                             : phi->getParent() == site->getParent() && !isa<AllocaInst>(site))
                {
                    continue;
                }

                if (phi->getParent() == writer->getParent()
                    || reaches(phi->getParent(), writer->getParent(), isa<AllocaInst>(site) ? nullptr : site->getParent()))
                {
                    return true;
                }
            }
        }

        return false;
    }

    // whether an access through `phi` may be of the block that `site` made last, and come before `point`. A phi of the
    // block of code that makes it, or one passed before that, has an earlier object
    static bool mayReachObject(const Instruction *site, const PHINode *phi, const Instruction *access, const Instruction *point)
    {
        auto *block = isa<AllocaInst>(site) ? nullptr : site->getParent();
        return phi->getParent() != block && access->getParent() != block
               && (phi->getParent() == access->getParent() || reaches(phi->getParent(), access->getParent(), block))
               && reaches(access, point, block);
    }

    // What the field of the object that `site` makes holds at `point`, where one store in the same block of code gave it;
    // null when that is not known. The release of the object before it writes that one's count, which looked like this one's
    Value *storedValue(Instruction *site, int64_t offset, Type *type, Instruction *point)
    {
        auto size = static_cast<int64_t>(layout.getTypeStoreSize(type).getFixedValue());
        StoreInst *last = nullptr;
        for (auto &[value, used] : uses)
        {
            auto *phi = dyn_cast<PHINode>(value);
            if (!phi && value != site)
            {
                continue;
            }

            for (auto &access : used.accesses)
            {
                if (!access.writes)
                {
                    continue;
                }

                if (phi)
                {
                    if (mayReachObject(site, phi, access.instruction, point))
                    {
                        return nullptr;
                    }

                    continue;
                }

                if (!access.frees && (access.offset >= offset + size || access.offset + access.size <= offset))
                {
                    continue;
                }

                auto *store = dyn_cast<StoreInst>(access.instruction);
                if (!store || store->getParent() != site->getParent() || access.offset != offset
                    || store->getValueOperand()->getType() != type)
                {
                    return nullptr;
                }

                last = !last || last->comesBefore(store) ? store : last;
            }
        }

        return last ? last->getValueOperand() : nullptr;
    }

    // Whether the block `site` makes may be freed before `point`, where it is carried on: by its own pointer, or by a phi
    // it came to
    bool isFreedBefore(Instruction *site, Instruction *point)
    {
        // (a frame's is there all the while)
        if (isa<AllocaInst>(site))
        {
            return false;
        }

        auto *block = site->getParent();
        for (auto &[value, used] : uses)
        {
            for (auto &access : used.accesses)
            {
                auto *freed = access.instruction;
                if (!access.frees)
                {
                    continue;
                }

                if (value == site)
                {
                    if (reaches(freed, point, block))
                    {
                        return true;
                    }

                    continue;
                }

                auto *phi = dyn_cast<PHINode>(value);
                if (phi && mayReachObject(site, phi, freed, point))
                {
                    return true;
                }
            }
        }

        return false;
    }
};

// one web that `change` applies to; the phis of the others are not looked at again
bool changeOne(Function &F, SmallPtrSetImpl<PHINode *> &seen, function_ref<bool(Web &)> change)
{
    for (auto &block : F)
    {
        for (auto &phi : block.phis())
        {
            if (!phi.getType()->isPointerTy() || !seen.insert(&phi).second)
            {
                continue;
            }

            Web web(F);
            if (web.collect(&phi) && change(web))
            {
                return true;
            }
        }
    }

    return false;
}

bool changeAll(Function &F, function_ref<bool(Web &)> change)
{
    auto changed = false;
    while (true)
    {
        // (a change makes phis and removes others)
        SmallPtrSet<PHINode *, 16> seen;
        if (!changeOne(F, seen, change))
        {
            return changed;
        }

        changed = true;
    }
}

} // namespace

PreservedAnalyses ts::LoopObjectPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto carried = changeAll(F, [](Web &web) { return web.carryFields(); });
    if (carried)
    {
        // The fields carried are what was stored, a counted object's count among them: 1, so its release frees it.
        FunctionPassManager tidy;
        tidy.addPass(GVNPass());
        tidy.addPass(SCCPPass());
        tidy.addPass(CorrelatedValuePropagationPass());
        tidy.addPass(SimplifyCFGPass());
        FAM.invalidate(F, PreservedAnalyses::none());
        tidy.run(F, FAM);
        FAM.invalidate(F, PreservedAnalyses::none());
    }

    auto erased = changeAll(F, [](Web &web) { return web.eraseUnread(); });
    return carried || erased ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
