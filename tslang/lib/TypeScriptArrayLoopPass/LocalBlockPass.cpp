#include "TypeScript/Pass/LocalBlockPass.h"
#include "TypeScript/Pass/HeapCalls.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"

using namespace llvm;

#define DEBUG_TYPE "pass"

namespace
{

// a frame should not grow by much for this
constexpr uint64_t MaxBlockBytes = 128;
constexpr uint64_t MaxBytesPerFunction = 1024;

struct Site
{
    CallInst *alloc = nullptr;
    uint64_t bytes = 0;
    bool zeroed = false;
    SmallVector<CallInst *, 2> frees;
    SmallVector<ICmpInst *, 2> nullTests;
    // a count kept in the block, added to and taken from as if other threads saw it
    SmallVector<AtomicRMWInst *, 2> counted;
    // `address == null ? other : address`: the address
    SmallVector<std::pair<SelectInst *, Value *>, 2> guarded;
    // the calls given the address
    SmallVector<CallInst *, 4> given;
};

// `address == null ? other : address` (a text that may be null read as the empty one): the address, as a block's
// is not null
bool isNullGuard(const SelectInst &select, const Value *address)
{
    auto *test = dyn_cast<ICmpInst>(select.getCondition());
    if (!test || !test->isEquality())
    {
        return false;
    }

    auto *tested = test->getOperand(0);
    auto *other = test->getOperand(1);
    if (isa<ConstantPointerNull>(tested))
    {
        std::swap(tested, other);
    }

    if (tested != address || !isa<ConstantPointerNull>(other))
    {
        return false;
    }

    return (test->getPredicate() == ICmpInst::ICMP_EQ ? select.getFalseValue() : select.getTrueValue()) == address;
}

// Is every use of the block's address one that leaves it in this function?
bool staysLocal(Site &site)
{
    SmallVector<Value *, 16> worklist{site.alloc};
    SmallPtrSet<Value *, 16> seen;
    while (!worklist.empty())
    {
        auto *address = worklist.pop_back_val();
        if (!seen.insert(address).second)
        {
            continue;
        }

        for (auto &use : address->uses())
        {
            auto *user = use.getUser();
            if (auto *gep = dyn_cast<GetElementPtrInst>(user))
            {
                worklist.push_back(gep);
                continue;
            }

            if (auto *load = dyn_cast<LoadInst>(user))
            {
                if (load->isVolatile())
                {
                    return false;
                }

                continue;
            }

            if (auto *store = dyn_cast<StoreInst>(user))
            {
                // (the address stored somewhere is the block leaving)
                if (store->isVolatile() || use.getOperandNo() != StoreInst::getPointerOperandIndex())
                {
                    return false;
                }

                continue;
            }

            if (auto *rmw = dyn_cast<AtomicRMWInst>(user))
            {
                if (use.getOperandNo() != AtomicRMWInst::getPointerOperandIndex() || rmw->isVolatile())
                {
                    return false;
                }

                if (rmw->getOperation() == AtomicRMWInst::Add || rmw->getOperation() == AtomicRMWInst::Sub)
                {
                    site.counted.push_back(rmw);
                }

                continue;
            }

            if (auto *compare = dyn_cast<ICmpInst>(user))
            {
                if (!compare->isEquality() || !isa<ConstantPointerNull>(compare->getOperand(1 - use.getOperandNo())))
                {
                    return false;
                }

                if (!is_contained(site.nullTests, compare))
                {
                    site.nullTests.push_back(compare);
                }

                continue;
            }

            if (auto *select = dyn_cast<SelectInst>(user))
            {
                // (not a guard of a guard: the first is gone when the second is rewritten)
                if (isa<SelectInst>(address) || !isNullGuard(*select, address))
                {
                    return false;
                }

                site.guarded.push_back({select, address});
                worklist.push_back(select);
                continue;
            }

            auto *call = dyn_cast<CallInst>(user);
            if (!call || !call->isArgOperand(&use) || call->isMustTailCall())
            {
                return false;
            }

            site.given.push_back(call);

            if (auto *intrinsic = dyn_cast<IntrinsicInst>(call))
            {
                if (auto *memory = dyn_cast<MemIntrinsic>(intrinsic))
                {
                    if (memory->isVolatile())
                    {
                        return false;
                    }

                    continue;
                }

                if (intrinsic->isLifetimeStartOrEnd() || intrinsic->isAssumeLikeIntrinsic())
                {
                    continue;
                }

                return false;
            }

            if (typescript::isBlockFree(*call))
            {
                // (the block itself, not a place inside it)
                if (address != site.alloc || call->arg_size() != 1)
                {
                    return false;
                }

                site.frees.push_back(call);
                continue;
            }

            // a function of the heap that is not a free (a realloc) moves the block
            if (call->getFnAttr(Attribute::AllocKind).isValid())
            {
                return false;
            }

            auto argNo = call->getArgOperandNo(&use);
            if (!call->doesNotCapture(argNo))
            {
                return false;
            }

            // (a pointer it gives back may be the block's own, as __memcpy_chk's is: fine where nothing reads it)
            if (call->getType()->isPointerTy() ? !call->use_empty() : !call->getType()->isSingleValueType() && !call->getType()->isVoidTy())
            {
                return false;
            }
        }
    }

    return true;
}

} // namespace

PreservedAnalyses ts::LocalBlockPass::run(Function &F, FunctionAnalysisManager &AM)
{
    // (a coroutine's frame is not this function's stack)
    if (F.isPresplitCoroutine() || F.hasFnAttribute(Attribute::Naked))
    {
        return PreservedAnalyses::all();
    }

    SmallVector<Site, 4> sites;
    uint64_t total = 0;
    for (auto &BB : F)
    {
        for (auto &I : BB)
        {
            auto *call = dyn_cast<CallInst>(&I);
            if (!call || call->isMustTailCall() || !call->getType()->isPointerTy() || !typescript::isBlockAlloc(*call))
            {
                continue;
            }

            Site site;
            site.alloc = call;
            if (!typescript::constantBlockSize(*call, site.bytes) || site.bytes == 0 || site.bytes > MaxBlockBytes
                || total + site.bytes > MaxBytesPerFunction)
            {
                continue;
            }

            site.zeroed = typescript::hasHeapKind(*call, AllocFnKind::Zeroed);
            if (!staysLocal(site))
            {
                continue;
            }

            total += site.bytes;
            sites.push_back(std::move(site));
        }
    }

    if (sites.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &context = F.getContext();
    auto *i8Ty = Type::getInt8Ty(context);
    for (auto &site : sites)
    {
        // (at the function's start as it is now: the first instruction there may be a site, which goes)
        IRBuilder<> entryBuilder(&*F.getEntryBlock().getFirstInsertionPt());
        auto *slot = entryBuilder.CreateAlloca(ArrayType::get(i8Ty, site.bytes), nullptr, "local.block");
        slot->setAlignment(Align(16));
        if (site.zeroed)
        {
            // where the block was made, each time: it was handed out cleared
            IRBuilder<> builder(site.alloc);
            builder.CreateMemSet(slot, ConstantInt::get(i8Ty, 0), site.bytes, Align(16));
        }

        // `tail` on a call says it reads nothing of this function's stack, which was true of a block of the heap: left on,
        // the optimizer took what the call reads of the block for whatever was stored there last - the digits of the last
        // pass of a loop in every text the loop made
        for (auto *call : site.given)
        {
            call->setTailCall(false);
        }

        for (auto *freed : site.frees)
        {
            freed->eraseFromParent();
        }

        for (auto &[select, address] : site.guarded)
        {
            select->replaceAllUsesWith(address);
            select->eraseFromParent();
        }

        // no other thread has the address of a block of the stack: its count is read, changed and stored plainly, which
        // leaves SROA free to take the block apart
        for (auto *rmw : site.counted)
        {
            IRBuilder<> builder(rmw);
            auto *before = builder.CreateAlignedLoad(rmw->getType(), rmw->getPointerOperand(), rmw->getAlign());
            auto *after = rmw->getOperation() == AtomicRMWInst::Add ? builder.CreateAdd(before, rmw->getValOperand())
                                                                    : builder.CreateSub(before, rmw->getValOperand());
            builder.CreateAlignedStore(after, rmw->getPointerOperand(), rmw->getAlign());
            rmw->replaceAllUsesWith(before);
            rmw->eraseFromParent();
        }

        for (auto *test : site.nullTests)
        {
            test->replaceAllUsesWith(ConstantInt::getBool(context, test->getPredicate() == ICmpInst::ICMP_NE));
            test->eraseFromParent();
        }

        site.alloc->replaceAllUsesWith(slot);
        site.alloc->eraseFromParent();
    }

    return PreservedAnalyses::none();
}
