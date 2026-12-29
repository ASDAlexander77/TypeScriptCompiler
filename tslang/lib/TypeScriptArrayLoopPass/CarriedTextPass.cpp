#include "TypeScript/Pass/CarriedTextPass.h"
#include "TypeScript/Pass/TextCopies.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/DomTreeUpdater.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#include <memory>

using namespace llvm;

namespace
{

// more than these are left as they are
constexpr unsigned MAX_TEXTS = 64;
constexpr unsigned MAX_APPENDS = 16;
// a text's block: its length, then its characters
constexpr int64_t HEADER_BYTES = 8;
constexpr auto TEXT_ALLOC = "GC_malloc_atomic";
constexpr auto TEXT_REALLOC = "GC_realloc";

struct Append;

// a text of the loop: a phi that carries it, or one an append makes
struct Text
{
    // the phi, or the append's block
    Instruction *def = nullptr;
    Append *made = nullptr;
    // the pointers that are the text: the phi, or the block's addresses past its header
    SmallVector<Instruction *, 2> values;
    // where it is read, written or carried on
    SmallVector<Instruction *, 8> points;
    // the room of its block, carried beside it
    Value *room = nullptr;
    // the block of a new text, once its append is changed
    Value *block = nullptr;
};

// a new text with another's copied to its start
struct Append
{
    CallInst *block = nullptr;
    Text *source = nullptr;
    Text *result = nullptr;
    // the copies of the source's characters to the start
    SmallVector<CallBase *, 2> copies;
    // the copies of the source's characters further on in it: `s += s`
    SmallVector<CallBase *, 2> copiesAgain;
    bool changed = false;
};

using Copy = ts::TextCopy;

std::optional<Copy> copyOf(const CallBase *call)
{
    return ts::textCopyOf(call);
}

std::optional<int64_t> constantOffset(const DataLayout &layout, GetElementPtrInst *address)
{
    APInt by(layout.getIndexTypeSizeInBits(address->getType()), 0);
    if (!address->accumulateConstantOffset(layout, by))
    {
        return std::nullopt;
    }

    return by.getSExtValue();
}

class Web
{
    Function &F;
    const DataLayout &layout;
    DominatorTree &DT;
    LoopInfo &LI;
    Loop &loop;

    SmallVector<std::unique_ptr<Text>, 8> texts;
    SmallVector<std::unique_ptr<Append>, 4> appends;
    // the calls a text is given to: `a.reduce(f, "")` where `f` is none of the functions known (#2689)
    SmallVector<CallBase *, 2> takers;
    DenseMap<Value *, Text *> textOf;
    DenseMap<CallInst *, Append *> appendOf;
    SmallVector<Text *, 8> work;
    // copies of all of a text to somewhere that is not the start of a new one
    SmallVector<std::pair<Text *, CallBase *>, 2> otherCopies;
    bool whole = true;

  public:
    Web(Function &F, DominatorTree &DT, LoopInfo &LI, Loop &loop) : F(F), layout(F.getDataLayout()), DT(DT), LI(LI), loop(loop)
    {
    }

    bool hasPhi(PHINode *phi) const
    {
        return textOf.count(phi);
    }

    // the texts `phi` carries and the appends that make them, where nothing else holds them
    bool collect(PHINode *phi)
    {
        addText(phi, nullptr);
        while (!work.empty() && whole)
        {
            auto *text = work.pop_back_val();
            // (an append adds to the list of its text's pointers as it is found)
            for (unsigned index = 0; index < text->values.size() && whole; index++)
            {
                usesOfText(text, text->values[index]);
            }
        }

        if (!whole || appends.empty() || texts.size() > MAX_TEXTS || appends.size() > MAX_APPENDS)
        {
            return false;
        }

        for (auto [text, call] : otherCopies)
        {
            auto *to = call->getArgOperand(copyOf(call)->to);
            while (auto *address = dyn_cast<GetElementPtrInst>(to))
            {
                to = address->getPointerOperand();
            }

            auto *append = appendOf.lookup(dyn_cast<CallInst>(to));
            if (append && append->source == text)
            {
                append->copiesAgain.push_back(call);
            }
        }

        for (auto &append : appends)
        {
            // each time it runs, its source is another: no loop round it that its source is not made in
            auto *inner = LI.getLoopFor(append->block->getParent());
            if (!append->result || (inner && !inner->contains(append->source->def->getParent()))
                || !DT.dominates(append->source->def, append->block))
            {
                return false;
            }

            if (!nothingStale(append->block, append.get()))
            {
                return false;
            }
        }

        // (whoever took it may keep it: it is not written, nor carried on, after)
        return llvm::all_of(takers, [&](CallBase *taker) { return nothingStale(taker, nullptr); });
    }

    void change()
    {
        auto *roomType = appends.front()->block->getArgOperand(0)->getType();
        for (auto &text : texts)
        {
            if (auto *phi = dyn_cast<PHINode>(text->def))
            {
                text->room = PHINode::Create(roomType, phi->getNumIncomingValues(), "text.room", phi->getIterator());
            }
        }

        DomTreeUpdater updater(DT, DomTreeUpdater::UpdateStrategy::Eager);
        for (auto &append : appends)
        {
            change(*append, updater);
        }

        for (auto &text : texts)
        {
            auto *phi = dyn_cast<PHINode>(text->def);
            if (!phi)
            {
                continue;
            }

            for (unsigned index = 0; index < phi->getNumIncomingValues(); index++)
            {
                // a text the loop did not make has no room: it is copied
                auto *from = textOf.lookup(phi->getIncomingValue(index));
                cast<PHINode>(text->room)->addIncoming(from ? from->room : ConstantInt::get(roomType, 0), phi->getIncomingBlock(index));
            }
        }
    }

  private:
    Text *addText(Instruction *def, Append *made)
    {
        texts.push_back(std::make_unique<Text>());
        auto *text = texts.back().get();
        text->def = def;
        text->made = made;
        if (!made)
        {
            text->values.push_back(def);
            textOf[def] = text;
        }

        work.push_back(text);
        return text;
    }

    bool inLoop(Instruction *instruction) const
    {
        return loop.contains(instruction->getParent());
    }

    // the block of a new text that `to`, the start of its characters, is in
    CallInst *blockOf(Value *to) const
    {
        auto *address = dyn_cast<GetElementPtrInst>(to);
        auto *block = address ? dyn_cast<CallInst>(address->getPointerOperand()) : nullptr;
        // (not in a handler: a call there says which handler it is in, and the block made larger is a call more)
        if (!block || !block->getCalledFunction() || block->getCalledFunction()->getName() != TEXT_ALLOC || block->arg_size() != 1
            || block->hasOperandBundles() || block->getParent()->isEHPad()
            || !loop.contains(block->getParent()) || constantOffset(layout, address) != HEADER_BYTES)
        {
            return nullptr;
        }

        return block;
    }

    // whether `count` is the length of `text`, read from its block: through `from`, the text or what it is read as
    bool isLengthOf(Value *count, Value *from) const
    {
        if (auto *wide = dyn_cast<ZExtInst>(count))
        {
            count = wide->getOperand(0);
        }

        auto *load = dyn_cast<LoadInst>(count);
        auto *address = load ? dyn_cast<GetElementPtrInst>(load->getPointerOperand()) : nullptr;
        return address && address->getPointerOperand() == from && constantOffset(layout, address) == -HEADER_BYTES;
    }

    // `call` copies from `from`, which is `text` or what it is read as: the start of an append, where it copies all
    // of the text to the start of a new block
    void copyFrom(Text *text, Value *from, CallBase *call, const Copy &copy, bool wholeText)
    {
        text->points.push_back(call);
        if (!wholeText || !isLengthOf(call->getArgOperand(copy.count), from))
        {
            return;
        }

        auto *block = blockOf(call->getArgOperand(copy.to));
        if (!block)
        {
            otherCopies.push_back({text, call});
            return;
        }

        auto *&append = appendOf[block];
        if (!append)
        {
            appends.push_back(std::make_unique<Append>());
            append = appends.back().get();
            append->block = block;
            append->source = text;
            append->result = addText(block, append);
            usesOfBlock(append);
        }
        else if (append->source != text)
        {
            whole = false;
            return;
        }

        append->copies.push_back(call);
    }

    // a pointer into a text: read, and written where the text is a new one
    void usesOfAddress(Text *text, Value *address, bool written)
    {
        for (auto &use : address->uses())
        {
            auto *user = cast<Instruction>(use.getUser());
            if (isa<ICmpInst>(user))
            {
                continue;
            }

            if (auto *load = dyn_cast<LoadInst>(user))
            {
                text->points.push_back(load);
                continue;
            }

            if (auto *store = dyn_cast<StoreInst>(user))
            {
                if (written && store->getPointerOperand() == address && store->getValueOperand() != address)
                {
                    text->points.push_back(store);
                    continue;
                }
            }

            if (auto *further = dyn_cast<GetElementPtrInst>(user))
            {
                usesOfAddress(text, further, written);
                continue;
            }

            if (auto *call = dyn_cast<CallBase>(user))
            {
                if (isa<MemSetInst>(call) && written && use.getOperandNo() == 0)
                {
                    text->points.push_back(call);
                    continue;
                }

                if (auto copy = copyOf(call))
                {
                    if (use.getOperandNo() == copy->from || (use.getOperandNo() == copy->to && written))
                    {
                        text->points.push_back(call);
                        continue;
                    }
                }
            }

            whole = false;
            return;
        }
    }

    // what a text is read as: itself, or another where it is none (`null` is the empty text), or another where it is
    // the piece joined to itself
    void usesOfReading(Text *text, SelectInst *reading)
    {
        auto guard = isa<Constant>(reading->getTrueValue()) || isa<Constant>(reading->getFalseValue());
        for (auto &use : reading->uses())
        {
            auto *user = cast<Instruction>(use.getUser());
            if (isa<ICmpInst>(user))
            {
                continue;
            }

            if (auto *load = dyn_cast<LoadInst>(user))
            {
                text->points.push_back(load);
                continue;
            }

            if (auto *address = dyn_cast<GetElementPtrInst>(user))
            {
                usesOfAddress(text, address, false);
                continue;
            }

            if (auto *call = dyn_cast<CallBase>(user))
            {
                auto copy = copyOf(call);
                if (copy && use.getOperandNo() == copy->from)
                {
                    copyFrom(text, reading, call, *copy, guard);
                    continue;
                }
            }

            whole = false;
            return;
        }
    }

    void usesOfText(Text *text, Instruction *value)
    {
        auto isNew = text->made != nullptr;
        for (auto &use : value->uses())
        {
            auto *user = cast<Instruction>(use.getUser());
            if (isa<ICmpInst>(user))
            {
                continue;
            }

            if (auto *phi = dyn_cast<PHINode>(user))
            {
                text->points.push_back(phi->getIncomingBlock(use)->getTerminator());
                if (!inLoop(phi))
                {
                    continue;
                }

                // the loop's own phis: this one's only
                if (phi->getParent() == loop.getHeader() && phi != texts.front()->def)
                {
                    whole = false;
                    return;
                }

                if (!textOf.count(phi))
                {
                    addText(phi, nullptr);
                }

                continue;
            }

            // after the loop it is anyone's
            if (!inLoop(user))
            {
                text->points.push_back(user);
                continue;
            }

            if (auto *reading = dyn_cast<SelectInst>(user))
            {
                if (use.getOperandNo() != 0)
                {
                    usesOfReading(text, reading);
                    continue;
                }
            }

            if (auto *address = dyn_cast<GetElementPtrInst>(user))
            {
                usesOfAddress(text, address, isNew);
                continue;
            }

            if (auto *load = dyn_cast<LoadInst>(user))
            {
                text->points.push_back(load);
                continue;
            }

            if (auto *store = dyn_cast<StoreInst>(user))
            {
                if (isNew && store->getPointerOperand() == value && store->getValueOperand() != value)
                {
                    text->points.push_back(store);
                    continue;
                }
            }

            if (auto *call = dyn_cast<CallBase>(user))
            {
                if (auto copy = copyOf(call))
                {
                    if (use.getOperandNo() == copy->from)
                    {
                        copyFrom(text, value, call, *copy, true);
                        continue;
                    }

                    if (use.getOperandNo() == copy->to && isNew)
                    {
                        text->points.push_back(call);
                        continue;
                    }
                }
                else if (!isa<IntrinsicInst>(call) && !call->isInlineAsm() && call->isArgOperand(&use))
                {
                    text->points.push_back(call);
                    takers.push_back(call);
                    continue;
                }
            }

            whole = false;
            return;
        }
    }

    // the block of a new text: its length is written, and its characters through the addresses made of it
    void usesOfBlock(Append *append)
    {
        auto *text = append->result;
        for (auto &use : append->block->uses())
        {
            auto *user = cast<Instruction>(use.getUser());
            if (auto *address = dyn_cast<GetElementPtrInst>(user))
            {
                if (constantOffset(layout, address) == HEADER_BYTES)
                {
                    text->values.push_back(address);
                    textOf[address] = text;
                }
                else
                {
                    usesOfAddress(text, address, true);
                }

                continue;
            }

            auto *store = dyn_cast<StoreInst>(user);
            if (store && store->getPointerOperand() == append->block && store->getValueOperand() != append->block)
            {
                text->points.push_back(store);
                continue;
            }

            whole = false;
            return;
        }
    }

    // the blocks reached from the end of `start`, not entering `barrier`
    SmallPtrSet<const BasicBlock *, 16> reached(const BasicBlock *start, const BasicBlock *barrier) const
    {
        SmallPtrSet<const BasicBlock *, 16> seen;
        SmallVector<const BasicBlock *, 16> todo(successors(start));
        while (!todo.empty())
        {
            auto *block = todo.pop_back_val();
            if (block == barrier || !seen.insert(block).second)
            {
                continue;
            }

            append_range(todo, successors(block));
        }

        return seen;
    }

    // Once `append`, whose block `at` is, has run, the block of its source may be the new text's; once the call `at` has,
    // the text it was given may be held elsewhere. Whether no text of before is read or carried on then: each of them is
    // one made again first, or not used.
    bool nothingStale(const Instruction *at, const Append *append) const
    {
        auto *here = at->getParent();
        for (auto &text : texts)
        {
            auto *def = text->def;
            // made after it, each time
            if (def == at || (def->getParent() == here && !isa<PHINode>(def) && at->comesBefore(def)))
            {
                continue;
            }

            auto after = reached(here, def->getParent());
            for (auto *point : text->points)
            {
                // (its own copies of the source's characters: taken out, or read from the new text, where the block is the source's)
                if (append && text.get() == append->source
                    && (is_contained(append->copies, point) || is_contained(append->copiesAgain, point)))
                {
                    continue;
                }

                auto *block = point->getParent();
                if (after.count(block) || (block == here && at->comesBefore(point)))
                {
                    return false;
                }
            }
        }

        return true;
    }

    Value *roomOf(Text *text, DomTreeUpdater &updater)
    {
        if (text->made && !text->made->changed)
        {
            change(*text->made, updater);
        }

        return text->room;
    }

    // The block: the source's where the new text fits in its room; the source's made larger - twice, at least - where
    // the loop made it; a new one, with the source copied to it, for any other source.
    void change(Append &append, DomTreeUpdater &updater)
    {
        if (append.changed)
        {
            return;
        }

        append.changed = true;
        auto *block = append.block;
        auto *room = roomOf(append.source, updater);
        auto *need = block->getArgOperand(0);
        auto *roomType = need->getType();
        IRBuilder<> builder(block);
        // the source's block: before the phi's characters, or the one its append has
        auto *sourceBlock = append.source->block ? append.source->block
                                                 : builder.CreatePtrAdd(append.source->def, builder.getInt64(-HEADER_BYTES));
        auto *tooSmall = builder.CreateICmpULT(room, need);
        auto *head = block->getParent();

        auto *growEnd = SplitBlockAndInsertIfThen(tooSmall, block->getIterator(), /*Unreachable=*/false, nullptr, &updater, &LI);
        builder.SetInsertPoint(growEnd);
        auto *larger = builder.CreateBinaryIntrinsic(Intrinsic::umax, builder.CreateShl(room, 1), need);
        auto *own = builder.CreateICmpNE(room, ConstantInt::get(roomType, 0));
        Instruction *again = nullptr;
        Instruction *fresh = nullptr;
        SplitBlockAndInsertIfThenElse(own, growEnd->getIterator(), &again, &fresh, nullptr, &updater, &LI);

        builder.SetInsertPoint(again);
        auto realloc = F.getParent()->getOrInsertFunction(TEXT_REALLOC, block->getType(), block->getType(), roomType);
        auto *grown = builder.CreateCall(realloc, {sourceBlock, larger});
        grown->setDebugLoc(block->getDebugLoc());

        auto *made = cast<CallInst>(block->clone());
        made->setArgOperand(0, larger);
        made->insertBefore(fresh->getIterator());

        auto *growTail = growEnd->getParent();
        auto *grownOrMade = PHINode::Create(block->getType(), 2, "", growTail->begin());
        grownOrMade->addIncoming(grown, again->getParent());
        grownOrMade->addIncoming(made, fresh->getParent());
        auto *isMade = PHINode::Create(builder.getInt1Ty(), 2, "", growTail->begin());
        isMade->addIncoming(builder.getFalse(), again->getParent());
        isMade->addIncoming(builder.getTrue(), fresh->getParent());

        auto *tail = block->getParent();
        auto *either = PHINode::Create(block->getType(), 2, "", tail->begin());
        either->addIncoming(sourceBlock, head);
        either->addIncoming(grownOrMade, growTail);
        auto *roomNow = PHINode::Create(roomType, 2, "text.room", tail->begin());
        roomNow->addIncoming(room, head);
        roomNow->addIncoming(larger, growTail);
        auto *copied = PHINode::Create(builder.getInt1Ty(), 2, "", tail->begin());
        copied->addIncoming(builder.getFalse(), head);
        copied->addIncoming(isMade, growTail);

        // the source's characters are in the block already, but in a new one
        for (auto *copy : append.copies)
        {
            auto operand = copyOf(copy)->count;
            auto *count = copy->getArgOperand(operand);
            copy->setArgOperand(operand, SelectInst::Create(copied, count, ConstantInt::get(count->getType(), 0), "", copy->getIterator()));
        }

        for (auto *copy : append.copiesAgain)
        {
            auto operand = copyOf(copy)->from;
            builder.SetInsertPoint(copy);
            auto *start = builder.CreatePtrAdd(either, builder.getInt64(HEADER_BYTES));
            copy->setArgOperand(operand, builder.CreateSelect(copied, copy->getArgOperand(operand), start));
        }

        block->replaceAllUsesWith(either);
        block->eraseFromParent();
        append.result->room = roomNow;
        append.result->block = either;
    }
};

bool changeLoop(Function &F, DominatorTree &DT, LoopInfo &LI, Loop &loop, SmallPtrSetImpl<PHINode *> &taken)
{
    auto changed = false;
    SmallVector<PHINode *, 4> phis;
    for (auto &phi : loop.getHeader()->phis())
    {
        if (phi.getType()->isPointerTy())
        {
            phis.push_back(&phi);
        }
    }

    for (auto *phi : phis)
    {
        if (taken.count(phi))
        {
            continue;
        }

        Web web(F, DT, LI, loop);
        if (web.collect(phi))
        {
            // (an inner loop's phi that this one carries is not looked at again)
            for (auto *inner : loop.getLoopsInPreorder())
            {
                for (auto &innerPhi : inner->getHeader()->phis())
                {
                    if (web.hasPhi(&innerPhi))
                    {
                        taken.insert(&innerPhi);
                    }
                }
            }

            web.change();
            changed = true;
        }
    }

    return changed;
}

} // namespace

PreservedAnalyses ts::CarriedTextPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    if (!F.getParent()->getFunction(TEXT_ALLOC))
    {
        return PreservedAnalyses::all();
    }

    auto &LI = FAM.getResult<LoopAnalysis>(F);
    if (LI.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);

    // the outer loops first: a text carried round two is one text
    auto changed = false;
    SmallPtrSet<PHINode *, 8> taken;
    SmallVector<Loop *, 8> loops = LI.getLoopsInPreorder();
    for (auto *loop : loops)
    {
        changed |= changeLoop(F, DT, LI, *loop, taken);
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
