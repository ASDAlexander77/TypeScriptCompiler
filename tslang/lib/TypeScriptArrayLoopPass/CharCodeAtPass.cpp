#include "TypeScript/Pass/CharCodeAtPass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

namespace
{

// the library's `charCodeAt(this: string, index: int): number`, not one the program itself defines
bool isCharCodeAt(const CallBase &call)
{
    auto *callee = call.getCalledFunction();
    return callee && callee->isDeclaration() && callee->getName() == "__String.charCodeAt" && call.arg_size() == 2 &&
           call.getArgOperand(0)->getType()->isPointerTy() && call.getArgOperand(1)->getType()->isIntegerTy(32) &&
           call.getType()->isDoubleTy();
}

// a read of a string's stored length, by its tag (LowerToLLVM/AliasTags.h)
bool isStringLength(const LoadInst &load)
{
    auto *tag = load.getMetadata(LLVMContext::MD_tbaa);
    auto *type = tag && tag->getNumOperands() > 1 ? dyn_cast_or_null<MDNode>(tag->getOperand(1)) : nullptr;
    auto *name = type && type->getNumOperands() > 0 ? dyn_cast_or_null<MDString>(type->getOperand(0)) : nullptr;
    return name && name->getString() == "string length" && load.getType()->isIntegerTy(32);
}

} // namespace

PreservedAnalyses ts::CharCodeAtPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    SmallVector<CallBase *, 8> codes;
    for (auto &instruction : instructions(F))
    {
        if (auto *call = dyn_cast<CallBase>(&instruction); call && isCharCodeAt(*call))
        {
            codes.push_back(call);
        }
    }


    for (auto *code : codes)
    {
        // in a function that lets go of something when a call throws
        if (auto *invoke = dyn_cast<InvokeInst>(code))
        {
            code = changeToCall(invoke);
        }

        IRBuilder<> builder(code);
        auto *text = code->getArgOperand(0);
        auto *lengthType = F.getDataLayout().getIndexType(text->getType());
        auto *lengthPtr = builder.CreateGEP(builder.getInt8Ty(), text, ConstantInt::getSigned(lengthType, -static_cast<int64_t>(headerBytes)));
        auto *stored = builder.CreateLoad(builder.getInt32Ty(), lengthPtr);
        if (aliasTags)
        {
            // the tag of the length's other reads and writes (LowerToLLVM/AliasTags.h)
            MDBuilder tags(F.getContext());
            auto *type = tags.createTBAAScalarTypeNode("string length", tags.createTBAARoot("tslang"));
            stored->setMetadata(LLVMContext::MD_tbaa, tags.createTBAAStructTagNode(type, type, 0));
        }

        auto *length = builder.CreateZExtOrTrunc(stored, lengthType);

        // the index is within the text: a negative one is a large unsigned one. Read at 0 otherwise - there is always
        // the terminator - so there is no branch to take
        auto *index = builder.CreateSExtOrTrunc(code->getArgOperand(1), lengthType);
        auto *within = builder.CreateICmpULT(index, length, "within");
        auto *place = builder.CreateSelect(within, index, ConstantInt::get(lengthType, 0));
        auto *byte = builder.CreateLoad(builder.getInt8Ty(), builder.CreateGEP(builder.getInt8Ty(), text, place));
        auto *value = builder.CreateUIToFP(byte, code->getType());
        auto *result = builder.CreateSelect(within, value, ConstantFP::getNaN(code->getType()));
        code->replaceAllUsesWith(result);
        code->eraseFromParent();
    }

    // No length is negative (a text is shorter than 2 GB): an index counted up to one does not wrap, so in a loop over the
    // characters the test of `within` is true, and the loop is vectorized (#2444)
    auto changed = !codes.empty();
    for (auto &instruction : instructions(F))
    {
        if (auto *load = dyn_cast<LoadInst>(&instruction); load && isStringLength(*load))
        {
            load->setMetadata(LLVMContext::MD_range, MDBuilder(F.getContext()).createRange(APInt(32, 0), APInt::getSignedMaxValue(32)));
            changed = true;
        }
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
