#include "TypeScript/Pass/CharCodeAtPass.h"
#include "TypeScript/Pass/InstanceOfPass.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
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

// the library's `startsWith(this: string, searchString: string, position?: int): boolean`, or endsWith, whose third is
// the end; the optional one { int, given }
bool isStartsOrEndsWith(const CallBase &call)
{
    auto *callee = call.getCalledFunction();
    if (!callee || !callee->isDeclaration() || call.arg_size() != 3 ||
        (callee->getName() != "__String.startsWith" && callee->getName() != "__String.endsWith"))
    {
        return false;
    }

    auto *given = dyn_cast<StructType>(call.getArgOperand(2)->getType());
    return call.getArgOperand(0)->getType()->isPointerTy() && call.getArgOperand(1)->getType()->isPointerTy() && given &&
           given->getNumElements() == 2 && given->getElementType(0)->isIntegerTy(32) && given->getElementType(1)->isIntegerTy(1) &&
           call.getType()->isIntegerTy(1);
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

PreservedAnalyses ts::StringReadsPass::run(Module &M, ModuleAnalysisManager &MAM)
{
    auto changed = false;
    SmallSetVector<Function *, 8> callers;
    for (auto name : {"__String.charCodeAt", "__String.startsWith", "__String.endsWith", "__String.includes", "__String.indexOf",
                      "__String.lastIndexOf"})
    {
        auto *function = M.getFunction(name);
        if (!function || !function->isDeclaration())
        {
            continue;
        }

        function->setOnlyReadsMemory();
        function->setDoesNotThrow();
        function->setWillReturn();
        changed = true;
        for (auto *user : make_early_inc_range(function->users()))
        {
            if (auto *invoke = dyn_cast<InvokeInst>(user); invoke && invoke->getCalledFunction() == function)
            {
                callers.insert(invoke->getFunction());
                changeToCall(invoke);
            }
        }
    }

    // `x instanceof C` too: the generated `.instanceOf` compares names
    for (auto &function : M)
    {
        for (auto &instruction : make_early_inc_range(instructions(function)))
        {
            auto *call = dyn_cast<CallBase>(&instruction);
            if (!call || !instanceOfClassName(*call))
            {
                continue;
            }

            call->setOnlyReadsMemory();
            call->setDoesNotThrow();
            changed = true;
            if (auto *invoke = dyn_cast<InvokeInst>(call))
            {
                callers.insert(&function);
                changeToCall(invoke);
            }
        }
    }

    // (what let go of things on the way out of the call)
    for (auto *caller : callers)
    {
        removeUnreachableBlocks(*caller);
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses ts::CharCodeAtPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    SmallVector<CallBase *, 8> codes;
    SmallVector<CallBase *, 4> searches;
    // (the program links no memcmp there)
    auto hasMemcmp = !Triple(F.getParent()->getTargetTriple()).isWasm() && !F.hasOptSize();
    for (auto &instruction : instructions(F))
    {
        if (auto *call = dyn_cast<CallBase>(&instruction); call && isCharCodeAt(*call))
        {
            codes.push_back(call);
        }
        else if (call && hasMemcmp && isStartsOrEndsWith(*call))
        {
            searches.push_back(call);
        }
    }

    auto lengthOf = [&](IRBuilder<> &builder, Value *text) {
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

        return stored;
    };

    // `w.startsWith("ga")` (#2450): long enough, and the characters there alike. Of a literal the length is known, and
    // the compare is one of a word or two; the library's function called strncmp
    for (auto *search : searches)
    {
        if (auto *invoke = dyn_cast<InvokeInst>(search))
        {
            search = changeToCall(invoke);
        }

        auto *text = search->getArgOperand(0);
        auto *searched = search->getArgOperand(1);
        auto *given = search->getArgOperand(2);
        auto isEnd = search->getCalledFunction()->getName().ends_with("endsWith");
        auto *lengthType = F.getDataLayout().getIndexType(text->getType());

        // (SROA comes next)
        IRBuilder<> entry(&*F.getEntryBlock().getFirstNonPHIOrDbgOrAlloca());
        auto *found = entry.CreateAlloca(entry.getInt1Ty());

        IRBuilder<> builder(search);
        builder.CreateStore(builder.getFalse(), found);
        // (a null is found nowhere)
        auto *hasSearched = SplitBlockAndInsertIfThen(builder.CreateIsNotNull(searched), search->getIterator(), /*Unreachable=*/false);

        builder.SetInsertPoint(hasSearched);
        builder.SetCurrentDebugLocation(search->getDebugLoc());
        auto *length = lengthOf(builder, text);
        auto *searchedLength = lengthOf(builder, searched);
        auto *position = builder.CreateSelect(builder.CreateExtractValue(given, 1), builder.CreateExtractValue(given, 0),
                                              isEnd ? static_cast<Value *>(length) : builder.getInt32(0));
        // a place before the text is its start; one past the end is the end for endsWith, and startsWith finds nothing there
        position = builder.CreateBinaryIntrinsic(Intrinsic::smax, position, builder.getInt32(0));
        if (isEnd)
        {
            position = builder.CreateBinaryIntrinsic(Intrinsic::smin, position, length);
        }

        auto *room = isEnd ? position : builder.CreateSub(length, position);
        auto *fits = builder.CreateICmpSLE(searchedLength, room);
        Instruction *compare = nullptr;
        if (isEnd)
        {
            compare = SplitBlockAndInsertIfThen(fits, hasSearched->getIterator(), /*Unreachable=*/false);
        }
        else
        {
            // One that does not fit is found only when it is not filled to its length (`s.length = 64`), as such a string
            // equals its text: that is left to the library
            Instruction *longer = nullptr;
            SplitBlockAndInsertIfThenElse(fits, hasSearched->getIterator(), &compare, &longer);
            builder.SetInsertPoint(longer);
            builder.SetCurrentDebugLocation(search->getDebugLoc());
            auto *inText = SplitBlockAndInsertIfThen(builder.CreateICmpSGE(room, builder.getInt32(0)), longer->getIterator(), /*Unreachable=*/false);
            builder.SetInsertPoint(inText);
            builder.SetCurrentDebugLocation(search->getDebugLoc());
            auto *end = builder.CreateLoad(builder.getInt8Ty(), builder.CreateGEP(builder.getInt8Ty(), searched, builder.CreateZExtOrTrunc(room, lengthType)));
            auto *notFilled = SplitBlockAndInsertIfThen(builder.CreateIsNull(end), inText->getIterator(), /*Unreachable=*/false);
            builder.SetInsertPoint(notFilled);
            builder.SetCurrentDebugLocation(search->getDebugLoc());
            builder.CreateStore(builder.CreateCall(search->getCalledFunction(), {text, searched, given}), found);
        }

        builder.SetInsertPoint(compare);
        builder.SetCurrentDebugLocation(search->getDebugLoc());
        auto *at = builder.CreateZExtOrTrunc(isEnd ? builder.CreateSub(position, searchedLength) : position, lengthType);
        auto *sizeType = F.getDataLayout().getIntPtrType(F.getContext());
        auto memcmp = F.getParent()->getOrInsertFunction("memcmp", builder.getInt32Ty(), text->getType(), text->getType(), sizeType);
        auto *difference = builder.CreateCall(memcmp, {builder.CreateGEP(builder.getInt8Ty(), text, at), searched,
                                                       builder.CreateZExtOrTrunc(searchedLength, sizeType)});
        builder.CreateStore(builder.CreateICmpEQ(difference, builder.getInt32(0)), found);

        builder.SetInsertPoint(search);
        search->replaceAllUsesWith(builder.CreateLoad(builder.getInt1Ty(), found));
        search->eraseFromParent();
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
        auto *length = builder.CreateZExtOrTrunc(lengthOf(builder, text), lengthType);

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
    auto changed = !codes.empty() || !searches.empty();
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
