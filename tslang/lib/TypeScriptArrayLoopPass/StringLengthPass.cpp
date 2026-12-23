#include "TypeScript/Pass/StringLengthPass.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

namespace
{

// the call of strlen as the compiler makes it of `s.length`: with the tag of tagStringLength
bool isStringLength(const CallInst &call)
{
    auto *callee = call.getCalledFunction();
    if (!callee || callee->getName() != "strlen" || call.arg_size() != 1)
    {
        return false;
    }

    auto *tag = call.getMetadata(LLVMContext::MD_tbaa);
    if (!tag || tag->getNumOperands() < 2)
    {
        return false;
    }

    auto *type = dyn_cast<MDNode>(tag->getOperand(1));
    auto *name = type && type->getNumOperands() > 0 ? dyn_cast<MDString>(type->getOperand(0)) : nullptr;
    return name && name->getString() == "string text";
}

// the library's `charCodeAt(this: string, index: int): number`
bool isCharCodeAt(const CallBase &call)
{
    auto *callee = call.getCalledFunction();
    return callee && callee->isDeclaration() && callee->getName() == "__String.charCodeAt" && call.arg_size() == 2 &&
           call.getArgOperand(0)->getType()->isPointerTy() && call.getArgOperand(1)->getType()->isIntegerTy(32) &&
           call.getType()->isDoubleTy();
}

// the instructions of the function that write through `text`, or through a pointer made of it
void collectWrites(Value *text, SmallVectorImpl<Instruction *> &writes)
{
    SmallPtrSet<Value *, 16> seen;
    SmallVector<Value *, 16> work{text};
    while (!work.empty())
    {
        auto *pointer = work.pop_back_val();
        if (!seen.insert(pointer).second)
        {
            continue;
        }

        for (auto *user : pointer->users())
        {
            auto *instruction = dyn_cast<Instruction>(user);
            if (!instruction)
            {
                continue;
            }

            if (isa<GetElementPtrInst, PHINode, SelectInst, CastInst>(instruction))
            {
                work.push_back(instruction);
            }
            else if (auto *store = dyn_cast<StoreInst>(instruction))
            {
                if (store->getPointerOperand() == pointer)
                {
                    writes.push_back(store);
                }
            }
            else if (auto *memory = dyn_cast<MemIntrinsic>(instruction))
            {
                if (memory->getRawDest() == pointer)
                {
                    writes.push_back(memory);
                }
            }
            else if (auto *call = dyn_cast<CallBase>(instruction))
            {
                if (auto *intrinsic = dyn_cast<IntrinsicInst>(call);
                    intrinsic && intrinsic->getIntrinsicID() == Intrinsic::launder_invariant_group)
                {
                    work.push_back(intrinsic);
                    continue;
                }

                // a pointer into the string is given to what fills it (memcpy_s, a C function); the string itself is
                // given to functions that take a string, which none changes - but the CRT's copies
                auto *callee = call->getCalledFunction();
                auto fills = callee && (callee->getName() == "memcpy_s" || callee->getName() == "memcpy" ||
                                        callee->getName() == "realloc" || callee->getName() == "sprintf_s" ||
                                        callee->getName() == "snprintf");
                if (pointer != text || (fills && call->getArgOperand(0) == pointer))
                {
                    writes.push_back(call);
                }
            }
        }
    }
}

struct Lengths
{
    SmallVector<CallInst *, 4> lengths;
    SmallVector<CallBase *, 4> codes;
};

} // namespace

PreservedAnalyses ts::StringLengthPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    MapVector<Value *, Lengths> strings;
    for (auto &instruction : instructions(F))
    {
        if (auto *call = dyn_cast<CallInst>(&instruction))
        {
            if (isStringLength(*call))
            {
                strings[call->getArgOperand(0)].lengths.push_back(call);
            }
        }

        if (auto *call = dyn_cast<CallBase>(&instruction); call && isCharCodeAt(*call))
        {
            strings[call->getArgOperand(0)].codes.push_back(call);
        }
    }

    auto &dominators = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &loops = FAM.getResult<LoopAnalysis>(F);
    auto changed = false;
    auto changedBlocks = false;
    for (auto &[text, uses] : strings)
    {
        if (uses.lengths.empty() || uses.lengths.size() + uses.codes.size() < 2)
        {
            continue;
        }

        SmallVector<Instruction *, 8> writes;
        collectWrites(text, writes);
        SmallPtrSet<BasicBlock *, 1> madeIn;
        if (auto *made = dyn_cast<Instruction>(text))
        {
            madeIn.insert(made->getParent());
        }

        // whether `to` may run after `from` with the string still the same one: a way through the block where it is made
        // leads to another (a loop making a string each time around). From a block on, not the block itself: the
        // excluded one may be where `from` is
        auto reaches = [&](Instruction *from, Instruction *to) {
            if (from->getParent() == to->getParent() && from->comesBefore(to))
            {
                return true;
            }

            SmallVector<BasicBlock *, 8> next(successors(from->getParent()));
            return !next.empty() && isPotentiallyReachableFromMany(next, to->getParent(), &madeIn, &dominators, &loops);
        };

        // a length found before `at` on every path there, with no write into the text on a way from one to the other
        auto knownAt = [&](Instruction *at) -> CallInst * {
            for (auto *length : uses.lengths)
            {
                if (length == at || !dominators.dominates(length, at))
                {
                    continue;
                }

                auto written = any_of(writes, [&](Instruction *write) { return reaches(length, write) && reaches(write, at); });
                if (!written)
                {
                    return length;
                }
            }

            return nullptr;
        };

        for (auto *code : uses.codes)
        {
            auto *length = knownAt(code);
            if (!length)
            {
                continue;
            }

            // in a function that lets go of something when a call throws. (The trees keep the way to the unwind: they
            // say less than they could, nothing wrong)
            if (auto *invoke = dyn_cast<InvokeInst>(code))
            {
                code = changeToCall(invoke);
                changedBlocks = true;
            }

            // the index is within the text: a negative one is a large unsigned one. Read at 0 otherwise - there is
            // always the terminator - so there is no branch to take
            IRBuilder<> builder(code);
            auto *index = builder.CreateSExtOrTrunc(code->getArgOperand(1), length->getType());
            auto *within = builder.CreateICmpULT(index, length, "within");
            auto *place = builder.CreateSelect(within, index, ConstantInt::get(length->getType(), 0));
            auto *byte = builder.CreateLoad(builder.getInt8Ty(), builder.CreateGEP(builder.getInt8Ty(), text, place));
            auto *value = builder.CreateUIToFP(byte, code->getType());
            auto *result = builder.CreateSelect(within, value, ConstantFP::getNaN(code->getType()));
            code->replaceAllUsesWith(result);
            code->eraseFromParent();
            changed = true;
        }

        for (size_t index = 0; index < uses.lengths.size();)
        {
            auto *length = uses.lengths[index];
            if (auto *known = knownAt(length))
            {
                length->replaceAllUsesWith(known);
                uses.lengths.erase(uses.lengths.begin() + index);
                length->eraseFromParent();
                changed = true;
                continue;
            }

            index++;
        }
    }

    if (!changed)
    {
        return PreservedAnalyses::all();
    }

    if (changedBlocks)
    {
        return PreservedAnalyses::none();
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
