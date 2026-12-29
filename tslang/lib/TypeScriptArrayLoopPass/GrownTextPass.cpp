#include "TypeScript/Pass/GrownTextPass.h"
#include "TypeScript/Pass/TextCopies.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"

using namespace llvm;

namespace
{

// a text's block: its length and its count, 32 bits each, then its characters
constexpr int64_t HEADER_BYTES = 8;
constexpr int64_t COUNT_BYTES = 4;
// a shorter one is copied: that is as quick as asking for a larger block
constexpr uint64_t MIN_BYTES = 256;
// more blocks between the new text and the old one's release than this: left as it is
constexpr unsigned MAX_BLOCKS = 48;

StringRef reallocOf(StringRef alloc)
{
    if (alloc == "__tslang_heap_malloc")
    {
        return "__tslang_heap_realloc";
    }

    return alloc == "malloc" ? "realloc" : "";
}

bool isFree(const CallBase *call)
{
    auto *callee = call->getCalledFunction();
    return callee && call->arg_size() == 1 && (callee->getName() == "__tslang_heap_free" || callee->getName() == "free");
}

class Grower
{
    Function &F;
    const DataLayout &layout;
    DominatorTree &DT;
    int unique;
    // the conditions this pass has made of releases' tests, `old == null || grown`, and those tests
    DenseMap<Value *, ICmpInst *> &tests;

    CallInst *block;
    // the characters of the new text
    Instruction *characters = nullptr;
    // the old text, and what the copy reads it as (another text where it is null)
    Value *old = nullptr;
    Value *reading = nullptr;
    BasicBlock *oldBlock = nullptr;
    // its copies to the start of the new one, how much each copies, and the copies of the other pieces
    SmallVector<CallBase *, 2> copies;
    SmallVector<Value *, 2> counts;
    SmallVector<CallBase *, 4> pieces;
    // where the old one is let go: `if (old != null) { count...; free }`
    BranchInst *guard = nullptr;
    BasicBlock *release = nullptr;
    BasicBlock *released = nullptr;
    // the blocks reached from the new text before the old one is made again
    SmallPtrSet<BasicBlock *, 32> after;

  public:
    Grower(Function &F, DominatorTree &DT, int unique, DenseMap<Value *, ICmpInst *> &tests, CallInst *block)
        : F(F), layout(F.getDataLayout()), DT(DT), unique(unique), tests(tests), block(block)
    {
    }

    bool find()
    {
        return findCopies() && findAfter() && findRelease() && usesAreKnown() && nothingReadsBefore();
    }

    void change();

  private:
    // (two appends on two ways to one release, `c ? s + x : s + y`: the second finds the first one's condition)
    ICmpInst *testOf(BranchInst *branch) const
    {
        auto *condition = branch->getCondition();
        auto *test = tests.lookup(condition);
        return test ? test : dyn_cast<ICmpInst>(condition);
    }

    // the pointer `address` is `offset` bytes from
    Value *baseOf(Value *address, int64_t &offset) const
    {
        APInt by(layout.getIndexTypeSizeInBits(address->getType()), 0);
        auto *base = address->stripAndAccumulateConstantOffsets(layout, by, /*AllowNonInbounds=*/true);
        offset = by.getSExtValue();
        return base;
    }

    bool isAt(Value *address, Value *base, int64_t offset) const
    {
        int64_t at = 0;
        return baseOf(address, at) == base && at == offset;
    }

    bool isInNew(Value *address) const
    {
        while (auto *gep = dyn_cast<GetElementPtrInst>(address))
        {
            address = gep->getPointerOperand();
        }

        return address == block;
    }

    // `select(old == null, "null", old)`
    Value *guarded(Value *from) const
    {
        auto *select = dyn_cast<SelectInst>(from);
        auto *compare = select ? dyn_cast<ICmpInst>(select->getCondition()) : nullptr;
        if (!compare || !compare->isEquality() || !isa<ConstantPointerNull>(compare->getOperand(1)))
        {
            return from;
        }

        auto isEqual = compare->getPredicate() == ICmpInst::ICMP_EQ;
        auto *held = isEqual ? select->getFalseValue() : select->getTrueValue();
        auto *other = isEqual ? select->getTrueValue() : select->getFalseValue();
        return compare->getOperand(0) == held && isa<Constant>(other) ? held : from;
    }

    bool findCopies()
    {
        if (block->arg_size() != 1 || block->hasOperandBundles() || block->getParent()->isEHPad())
        {
            return false;
        }

        for (auto *user : block->users())
        {
            auto *address = dyn_cast<GetElementPtrInst>(user);
            if (address && isAt(address, block, HEADER_BYTES))
            {
                if (characters)
                {
                    return false;
                }

                characters = address;
            }
        }

        if (!characters)
        {
            return false;
        }

        for (auto &use : characters->uses())
        {
            auto *call = dyn_cast<CallBase>(use.getUser());
            auto copy = call ? ts::textCopyOf(call) : std::nullopt;
            if (!copy || use.getOperandNo() != copy->to)
            {
                continue;
            }

            auto *from = call->getArgOperand(copy->from);
            auto *count = call->getArgOperand(copy->count);
            auto *counted = dyn_cast<Instruction>(count);
            if ((reading && reading != from) || (counted && !DT.dominates(counted, block)))
            {
                return false;
            }

            reading = from;
            if (!is_contained(counts, count))
            {
                counts.push_back(count);
            }

            copies.push_back(call);
        }

        if (!reading)
        {
            return false;
        }

        old = guarded(reading);
        if (isa<Constant>(old))
        {
            return false;
        }

        auto *def = dyn_cast<Instruction>(old);
        oldBlock = def ? def->getParent() : &F.getEntryBlock();
        return true;
    }

    bool findAfter()
    {
        SmallVector<BasicBlock *, 16> todo(successors(block->getParent()));
        while (!todo.empty())
        {
            auto *next = todo.pop_back_val();
            if (next == oldBlock && isa<Instruction>(old))
            {
                continue;
            }

            // (again with the same old text)
            if (next == block->getParent())
            {
                return false;
            }

            if (after.insert(next).second)
            {
                append_range(todo, successors(next));
            }
        }

        return true;
    }

    bool isAfter(const Instruction *instruction) const
    {
        auto *parent = const_cast<BasicBlock *>(instruction->getParent());
        return after.contains(parent) || (parent == block->getParent() && block->comesBefore(instruction));
    }

    bool findRelease()
    {
        for (auto *user : old->users())
        {
            if (!isa<GetElementPtrInst>(user))
            {
                continue;
            }

            for (auto *freed : user->users())
            {
                auto *call = dyn_cast<CallBase>(freed);
                if (!call || !isFree(call) || !isAt(call->getArgOperand(0), old, -HEADER_BYTES) || !isAfter(call))
                {
                    continue;
                }

                for (auto *node = DT.getNode(call->getParent()); node && node->getIDom(); node = node->getIDom())
                {
                    auto *inside = node->getBlock();
                    auto *before = inside->getSinglePredecessor();
                    auto *branch = before ? dyn_cast<BranchInst>(before->getTerminator()) : nullptr;
                    auto *compare = branch && branch->isConditional() ? testOf(branch) : nullptr;
                    if (!compare || !compare->isEquality() || compare->getOperand(0) != old || !isa<ConstantPointerNull>(compare->getOperand(1)))
                    {
                        continue;
                    }

                    auto isEqual = compare->getPredicate() == ICmpInst::ICMP_EQ;
                    if (branch->getSuccessor(isEqual ? 1 : 0) != inside || !isAfter(branch))
                    {
                        break;
                    }

                    guard = branch;
                    release = inside;
                    released = branch->getSuccessor(isEqual ? 0 : 1);
                    return freesUnique();
                }
            }
        }

        return false;
    }

    // Whether the release does nothing but free the text when its count says one reference: it is walked with that count.
    bool freesUnique() const
    {
        DenseMap<Value *, Constant *> known;
        auto valueOf = [&](Value *value) -> Constant * {
            auto *constant = dyn_cast<Constant>(value);
            return constant ? constant : known.lookup(value);
        };

        auto *word = Type::getInt32Ty(F.getContext());
        Constant *count = ConstantInt::getSigned(word, unique);
        auto freed = false;
        BasicBlock *from = guard->getParent();
        auto *at = release;
        for (unsigned steps = 0; at != released; steps++)
        {
            if (steps > 12 || isa<PHINode>(at->front()))
            {
                return false;
            }

            BasicBlock *next = nullptr;
            for (auto &instruction : *at)
            {
                if (isa<GetElementPtrInst>(instruction) || instruction.isDebugOrPseudoInst())
                {
                    continue;
                }

                if (auto *load = dyn_cast<LoadInst>(&instruction))
                {
                    if (freed || load->getType() != word || !isAt(load->getPointerOperand(), old, -COUNT_BYTES))
                    {
                        return false;
                    }

                    known[load] = count;
                    continue;
                }

                if (auto *store = dyn_cast<StoreInst>(&instruction))
                {
                    count = valueOf(store->getValueOperand());
                    if (freed || !count || count->getType() != word || !isAt(store->getPointerOperand(), old, -COUNT_BYTES))
                    {
                        return false;
                    }

                    continue;
                }

                if (auto *call = dyn_cast<CallBase>(&instruction))
                {
                    if (freed || !isFree(call) || !isAt(call->getArgOperand(0), old, -HEADER_BYTES) || !isa<CallInst>(call))
                    {
                        return false;
                    }

                    freed = true;
                    continue;
                }

                if (auto *branch = dyn_cast<BranchInst>(&instruction))
                {
                    if (branch->isUnconditional())
                    {
                        next = branch->getSuccessor(0);
                        continue;
                    }

                    auto *condition = dyn_cast_or_null<ConstantInt>(valueOf(branch->getCondition()));
                    if (!condition)
                    {
                        return false;
                    }

                    next = branch->getSuccessor(condition->isZero() ? 1 : 0);
                    continue;
                }

                if (auto *choice = dyn_cast<SwitchInst>(&instruction))
                {
                    auto *condition = dyn_cast_or_null<ConstantInt>(valueOf(choice->getCondition()));
                    if (!condition)
                    {
                        return false;
                    }

                    next = choice->findCaseValue(condition)->getCaseSuccessor();
                    continue;
                }

                if (instruction.mayReadOrWriteMemory() || instruction.isTerminator())
                {
                    return false;
                }

                SmallVector<Constant *, 3> operands;
                for (auto *operand : instruction.operand_values())
                {
                    operands.push_back(valueOf(operand));
                }

                // (one that is not known is refused where it is needed)
                if (!is_contained(operands, nullptr))
                {
                    if (auto *folded = ConstantFoldInstOperands(&instruction, operands, layout))
                    {
                        known[&instruction] = folded;
                    }
                }
            }

            from = at;
            at = next;
            if (!at)
            {
                return false;
            }
        }

        // past the release it is the same whether the text was null or let go
        return freed && all_of(released->phis(), [&](PHINode &phi) {
                   return phi.getIncomingValueForBlock(from) == phi.getIncomingValueForBlock(guard->getParent());
               });
    }

    // Every use of the old text, once the new one is made, is one of the copies, a comparison, or in its release, which
    // is not run for a text that was grown.
    bool usesAreKnown()
    {
        BasicBlockEdge edge(guard->getParent(), release);
        SmallVector<Value *, 8> work{old};
        SmallPtrSet<Value *, 8> seen{old};
        while (!work.empty())
        {
            auto *value = work.pop_back_val();
            for (auto &use : value->uses())
            {
                auto *user = cast<Instruction>(use.getUser());
                if (isa<ICmpInst>(user))
                {
                    continue;
                }

                if (isa<GetElementPtrInst>(user) || isa<SelectInst>(user))
                {
                    if (user->getType()->isPointerTy() && seen.insert(user).second)
                    {
                        work.push_back(user);
                    }

                    continue;
                }

                if (auto *phi = dyn_cast<PHINode>(user))
                {
                    auto *from = phi->getIncomingBlock(use);
                    if (isAfter(from->getTerminator()) && !DT.dominates(edge, from))
                    {
                        return false;
                    }

                    continue;
                }

                if (!isAfter(user) || DT.dominates(edge, user->getParent()))
                {
                    continue;
                }

                auto *call = dyn_cast<CallBase>(user);
                auto copy = call ? ts::textCopyOf(call) : std::nullopt;
                if (!copy || use.getOperandNo() != copy->from || value != reading)
                {
                    return false;
                }
            }
        }

        return true;
    }

    // Between the new text and the release nothing reads characters or a length but the copies of the pieces: one of
    // them may be this very text by another name, which is looked at (`change`). A count of another text is another's.
    bool isHarmless(Instruction &instruction)
    {
        if (!instruction.mayReadOrWriteMemory())
        {
            return !instruction.mayThrow();
        }

        auto isCount = [&](Value *address, Type *type) {
            int64_t offset = 0;
            baseOf(address, offset);
            return type->isIntegerTy(32) && offset == -COUNT_BYTES;
        };

        if (auto *load = dyn_cast<LoadInst>(&instruction))
        {
            auto *address = load->getPointerOperand();
            return load->isSimple() && (load->getType()->isPointerTy() || isInNew(address) || isCount(address, load->getType()));
        }

        if (auto *store = dyn_cast<StoreInst>(&instruction))
        {
            auto *address = store->getPointerOperand();
            auto *type = store->getValueOperand()->getType();
            return store->isSimple() && (type->isPointerTy() || isInNew(address) || isCount(address, type));
        }

        if (auto *atomic = dyn_cast<AtomicRMWInst>(&instruction))
        {
            return isInNew(atomic->getPointerOperand()) || isCount(atomic->getPointerOperand(), atomic->getType());
        }

        // (the last release of a block several threads held)
        if (isa<FenceInst>(instruction))
        {
            return true;
        }

        auto *call = dyn_cast<CallInst>(&instruction);
        if (!call)
        {
            return false;
        }

        if (auto copy = ts::textCopyOf(call))
        {
            if (!isInNew(call->getArgOperand(copy->to)))
            {
                return false;
            }

            if (is_contained(copies, call))
            {
                return true;
            }

            // (from the start of a text: a part of one may be a part of this one)
            auto *from = call->getArgOperand(copy->from);
            if (isa<GetElementPtrInst>(from))
            {
                return false;
            }

            pieces.push_back(call);
            return true;
        }

        if (isa<MemSetInst>(call))
        {
            return isInNew(call->getArgOperand(0));
        }

        return call->isLifetimeStartOrEnd() || isa<AssumeInst>(call) || isFree(call);
    }

    bool nothingReadsBefore()
    {
        auto *last = guard->getParent();
        auto isClear = [&](BasicBlock *in, BasicBlock::iterator from) {
            return all_of(make_range(from, in->end()), [&](Instruction &instruction) { return isHarmless(instruction); });
        };

        if (!isClear(block->getParent(), std::next(block->getIterator())))
        {
            return false;
        }

        if (block->getParent() == last)
        {
            return true;
        }

        SmallPtrSet<BasicBlock *, 16> seen;
        SmallVector<BasicBlock *, 16> todo(successors(block->getParent()));
        while (!todo.empty())
        {
            auto *next = todo.pop_back_val();
            if (!seen.insert(next).second)
            {
                continue;
            }

            // a way that does not come to the release
            if (seen.size() > MAX_BLOCKS || !after.contains(next) || (next != last && succ_empty(next)) || !isClear(next, next->begin()))
            {
                return false;
            }

            if (next != last)
            {
                append_range(todo, successors(next));
            }
        }

        return seen.contains(last);
    }
};

void Grower::change()
{
    auto *context = &F.getContext();
    auto *sizeType = cast<IntegerType>(block->getArgOperand(0)->getType());
    auto *flagType = Type::getInt1Ty(*context);
    auto *bytes = block->getArgOperand(0);
    auto *head = block->getParent();

    // if (old != null && bytes >= MIN && count == unique && all of old is copied) realloc else malloc
    auto *tail = head->splitBasicBlock(block->getIterator(), "text.tail");
    auto *mayGrow = BasicBlock::Create(*context, "text.may.grow", &F, tail);
    auto *grow = BasicBlock::Create(*context, "text.grow", &F, tail);
    auto *fresh = BasicBlock::Create(*context, "text.fresh", &F, tail);

    IRBuilder<> builder(head->getTerminator());
    builder.SetCurrentDebugLocation(block->getDebugLoc());
    auto *isLong = builder.CreateAnd(builder.CreateIsNotNull(old), builder.CreateICmpUGE(bytes, ConstantInt::get(sizeType, MIN_BYTES)));
    builder.CreateCondBr(isLong, mayGrow, fresh);
    head->getTerminator()->eraseFromParent();

    builder.SetInsertPoint(mayGrow);
    auto *count = builder.CreateLoad(builder.getInt32Ty(), builder.CreatePtrAdd(old, builder.getInt64(-COUNT_BYTES)));
    Value *whole = builder.CreateICmpEQ(count, builder.getInt32(unique));
    // (all of the old text is copied: its length may be carried round a loop, and be no read of it here)
    auto *length = builder.CreateLoad(builder.getInt32Ty(), builder.CreatePtrAdd(old, builder.getInt64(-HEADER_BYTES)));
    for (auto *copied : counts)
    {
        whole = builder.CreateAnd(whole, builder.CreateICmpEQ(builder.CreateZExtOrTrunc(length, copied->getType()), copied));
    }

    builder.CreateCondBr(whole, grow, fresh);

    // the size rounded up to an eighth of its highest bit: the same from one append to the next while the text grows a
    // little, and the block is moved once in an eighth of its size
    builder.SetInsertPoint(grow);
    auto *leading = builder.CreateBinaryIntrinsic(Intrinsic::ctlz, bytes, builder.getTrue());
    auto *shift = builder.CreateSub(ConstantInt::get(sizeType, sizeType->getBitWidth() - 4), leading);
    auto *step = builder.CreateShl(ConstantInt::get(sizeType, 1), shift);
    auto *size = builder.CreateAnd(builder.CreateAdd(bytes, builder.CreateSub(step, ConstantInt::get(sizeType, 1))), builder.CreateNeg(step));
    auto *callee = block->getCalledFunction();
    auto realloc = F.getParent()->getOrInsertFunction(reallocOf(callee->getName()), block->getType(), block->getType(), sizeType);
    auto *grown = builder.CreateCall(realloc, {builder.CreatePtrAdd(old, builder.getInt64(-HEADER_BYTES)), size});
    grown->setCallingConv(block->getCallingConv());
    builder.CreateBr(tail);

    block->moveBefore(*fresh, fresh->end());
    builder.SetInsertPoint(fresh);
    builder.CreateBr(tail);

    builder.SetInsertPoint(tail, tail->begin());
    auto *either = builder.CreatePHI(block->getType(), 2, "text.block");
    auto *isGrown = builder.CreatePHI(flagType, 2, "text.grown");
    block->replaceAllUsesWith(either);
    either->addIncoming(grown, grow);
    either->addIncoming(block, fresh);
    isGrown->addIncoming(builder.getTrue(), grow);
    isGrown->addIncoming(builder.getFalse(), fresh);

    // the old characters are there already
    for (auto *copy : copies)
    {
        builder.SetInsertPoint(copy);
        auto operand = ts::textCopyOf(copy)->count;
        auto *all = copy->getArgOperand(operand);
        copy->setArgOperand(operand, builder.CreateSelect(isGrown, ConstantInt::get(all->getType(), 0), all));
    }

    // a piece that is the old text itself (`s + s`) is read from where it is now
    for (auto *piece : pieces)
    {
        auto operand = ts::textCopyOf(piece)->from;
        auto *from = piece->getArgOperand(operand);
        if (isa<Constant>(from))
        {
            continue;
        }

        builder.SetInsertPoint(piece);
        auto *isOld = builder.CreateAnd(isGrown, builder.CreateICmpEQ(from, old));
        auto *now = builder.CreatePtrAdd(either, builder.getInt64(HEADER_BYTES));
        piece->setArgOperand(operand, builder.CreateSelect(isOld, now, from));
        piece->removeParamAttr(operand, Attribute::Dereferenceable);
    }

    // and it is not let go: there is no such text any more
    SSAUpdater flag;
    flag.Initialize(flagType, "text.grown");
    flag.AddAvailableValue(&F.getEntryBlock(), builder.getFalse());
    flag.AddAvailableValue(oldBlock, builder.getFalse());
    flag.AddAvailableValue(tail, isGrown);
    auto *grownThen = guard->getParent() == tail ? isGrown : flag.GetValueInMiddleOfBlock(guard->getParent());
    builder.SetInsertPoint(guard);
    auto *condition = guard->getCondition();
    auto *test = testOf(guard);
    guard->setCondition(guard->getSuccessor(1) == release ? builder.CreateOr(condition, grownThen)
                                                          : builder.CreateAnd(condition, builder.CreateNot(grownThen)));
    tests[guard->getCondition()] = test;
}

} // namespace

PreservedAnalyses ts::GrownTextPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto changed = false;
    SmallPtrSet<CallInst *, 8> done;
    DenseMap<Value *, ICmpInst *> tests;
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    for (auto again = true; again;)
    {
        again = false;
        SmallVector<CallInst *, 8> blocks;
        for (auto &instruction : instructions(F))
        {
            auto *call = dyn_cast<CallInst>(&instruction);
            auto *callee = call ? call->getCalledFunction() : nullptr;
            if (callee && !reallocOf(callee->getName()).empty() && !done.contains(call))
            {
                blocks.push_back(call);
            }
        }

        for (auto *block : blocks)
        {
            done.insert(block);
            Grower grower(F, DT, unique, tests, block);
            if (DT.isReachableFromEntry(block->getParent()) && grower.find())
            {
                grower.change();
                DT.recalculate(F);
                changed = true;
                again = true;
                break;
            }
        }
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
