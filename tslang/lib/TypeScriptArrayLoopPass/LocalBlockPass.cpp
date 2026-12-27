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
    // the address compared with another pointer (`s += text` asks whether the text is the builder's own buffer): with
    // the operand that is the other one. No other pointer is the block's - every use of its address is walked here
    SmallVector<std::pair<ICmpInst *, unsigned>, 2> otherTests;
    // a count kept in the block, added to and taken from as if other threads saw it
    SmallVector<AtomicRMWInst *, 2> counted;
    // `address == null ? other : address`, `address == buffer ? moved : address`: with the arm that is the address
    // (read when the select is rewritten: the address may be a select rewritten before it)
    SmallVector<std::pair<SelectInst *, unsigned>, 2> guarded;
    // the calls given the address
    SmallVector<CallInst *, 4> given;
};

// `address == null ? other : address` (a text that may be null read as the empty one), `address == buffer ? moved :
// address` (a text appended to a builder that may be the builder's own): the address, as a block's is not null and is
// no other pointer. Gives the select's operand that is the address, or 0. The test is one of the address's uses, and
// is checked there.
unsigned guardedArm(const SelectInst &select, const Value *address)
{
    auto *test = dyn_cast<ICmpInst>(select.getCondition());
    if (!test || !test->isEquality() || (test->getOperand(0) != address && test->getOperand(1) != address))
    {
        return 0;
    }

    // operands: the condition, the value when it holds, the value when it does not
    unsigned arm = test->getPredicate() == ICmpInst::ICMP_EQ ? 2 : 1;
    return select.getOperand(arm) == address && select.getOperand(3 - arm) != address ? arm : 0;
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
                if (!compare->isEquality())
                {
                    return false;
                }

                auto otherNo = 1 - use.getOperandNo();
                if (!isa<ConstantPointerNull>(compare->getOperand(otherNo)))
                {
                    // (looked at again when all the block's addresses are known)
                    site.otherTests.push_back({compare, otherNo});
                }
                else if (!is_contained(site.nullTests, compare))
                {
                    site.nullTests.push_back(compare);
                }

                continue;
            }

            if (auto *select = dyn_cast<SelectInst>(user))
            {
                // (the condition is another instruction's use; an arm is this one)
                if (use.getOperandNo() == 0)
                {
                    return false;
                }

                auto arm = guardedArm(*select, address);
                if (!arm)
                {
                    return false;
                }

                site.guarded.push_back({select, arm});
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

    // a pointer that is not one of the block's addresses is not the block: unless it is one of them after all
    for (auto &[compare, otherNo] : site.otherTests)
    {
        if (seen.count(compare->getOperand(otherNo)))
        {
            return false;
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

        // (in the order found: a guard of a guard reads the address the first one left it)
        for (auto &[select, arm] : site.guarded)
        {
            select->replaceAllUsesWith(select->getOperand(arm));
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

        for (auto &[test, otherNo] : site.otherTests)
        {
            // (once, when both operands are the block's: not so here, the other is not)
            if (test->getParent())
            {
                test->replaceAllUsesWith(ConstantInt::getBool(context, test->getPredicate() == ICmpInst::ICMP_NE));
                test->eraseFromParent();
            }
        }

        site.alloc->replaceAllUsesWith(slot);
        site.alloc->eraseFromParent();
    }

    return PreservedAnalyses::none();
}
