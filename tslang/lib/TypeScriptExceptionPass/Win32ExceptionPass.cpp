#include "TypeScript/Pass/Win32ExceptionPass.h"

#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

#include "llvm/ADT/PostOrderIterator.h"

using namespace llvm;
using namespace PatternMatch;

#define DEBUG_TYPE "pass"

// see readPadTag
constexpr const char *EH_PAD_FUNC_NAME = "ts.internal.eh_pad";

//#define SAVE_STACK true

struct CatchRegion
{
    CatchRegion() = default;

    LandingPadInst *landingPad;
    llvm::SmallVector<CallBase *> calls;
    // throws the inliner brought into a catch, left out of `calls`: the catchret placed ahead of
    // the region's end takes them out of the funclet - unless the region ends in a `resume` (a
    // catch-all entered as a cleanup is), which has no catchret, and they need the bundle after all
    llvm::SmallVector<CallBase *, 0> skippedThrows;
    CatchPadInst *catchPad;
    CleanupPadInst *cleanupPad;
    // where exceptions leaving the region go, or null for the caller (see chooseUnwindDests);
    // a block, not an invoke: the region's invokes are rebuilt with funclet bundles as it is made
    BasicBlock *unwindDest;
    Value *stack;
    bool hasAlloca;
    llvm::Instruction *cxaBeginCatch;
    llvm::Instruction *saveCatch;
    llvm::Instruction *cxaEndCatch;
    llvm::Instruction *end;
    // the end-of-catch markers of a catch's other ways out besides `end`, each of which needs its
    // own catchret: a return, break or continue out of the clause (see findOtherCatchExits)
    llvm::SmallVector<llvm::Instruction *, 0> otherEndMarkers;
    // every invoke in the region, in order - unwindDest is chosen from these once all the
    // regions are known (see chooseUnwindDests)
    llvm::SmallVector<InvokeInst *> invokes;
    // index of the region this one is nested in, or -1; and the ids ts.internal.eh_pad gave
    int parent = -1;
    int padId = 0;
    // the block the landing pad began, which is what invokes unwind to - making the catchpad
    // splits the pad off into a block of its own
    BasicBlock *padBlock = nullptr;

    bool isCatch()
    {
        return landingPad->getNumClauses() > 0 && landingPad->isCatch(0) && !landingPad->isCleanup();
    }

    bool isCleanup()
    {
        if (landingPad && landingPad->isCleanup())
        {
            return true;
        }

        if (landingPad->getNumClauses() == 0)
        {
            landingPad->setCleanup(true);
            return true;
        }

        // a filter clause is the compiler's cleanup marker (see windows::LandingPadOpLowering
        // in LowerToLLVM.cpp): normally LandingPadFixPass has already canonicalized such pads
        // to clause-less cleanup landingpads before this pass runs, so this branch is a
        // defensive fallback for pads that still carry the marker (e.g. if pass ordering ever
        // changes or the inliner merges landing pads before canonicalization).
        if ((landingPad->getNumClauses() > 0 && !landingPad->isCatch(0)))
        {
            // this is filter[], treat it as cleanup
            landingPad->setCleanup(true);
            return true;
        }

        return false;
    }
};

struct Win32ExceptionPassCode
{
    llvm::StructType *ThrowInfoType;

    Win32ExceptionPassCode() : ThrowInfoType{nullptr}
    {
    }

    static bool isEndCatchCall(llvm::Instruction *I)
    {
        auto *CI = dyn_cast<CallInst>(I);
        return CI && CI->getCalledFunction() != nullptr && CI->getCalledFunction()->hasName() &&
               CI->getCalledFunction()->getName() == "__cxa_end_catch";
    }

    // The two invokes a catch region can legitimately end on: its own end-of-catch marker, or a
    // throw out of it. Either way nothing follows inside the funclet, so it needs no catchret.
    static bool isCatchEndingInvoke(llvm::Instruction *I)
    {
        auto *II = dyn_cast<InvokeInst>(I);
        if (!II || II->getCalledFunction() == nullptr || !II->getCalledFunction()->hasName())
        {
            return false;
        }

        auto name = II->getCalledFunction()->getName();
        return name == "__cxa_end_catch" || name == "_CxxThrowException";
    }

    // A block that ends the program (`unreachable`, after an assert's `puts` and `abort`) entered from inside a catch and
    // from outside it: MLIR merges identical blocks, so one assert failure block served an assert in the catch and others
    // elsewhere. Its calls can't be in the catch's funclet and outside it at once, and given the catch's bundle they
    // failed the verifier ("Instruction does not dominate all uses!", #1963). Each predecessor is given its own copy,
    // placed after it; nothing follows such a block, so a copy is the same code.
    static bool splitSharedEndBlocks(Function &F)
    {
        if (llvm::none_of(F, [](BasicBlock &BB) { return BB.isLandingPad(); }))
        {
            return false;
        }

        llvm::SmallVector<BasicBlock *> shared;
        for (auto &BB : F)
        {
            if (isa<UnreachableInst>(BB.getTerminator())
                && BB.hasNPredecessorsOrMore(2) && !BB.isEHPad() && !isa<PHINode>(BB.front()))
            {
                shared.push_back(&BB);
            }
        }

        for (auto *BB : shared)
        {
            llvm::SmallVector<BasicBlock *> preds(llvm::predecessors(BB));
            // (a predecessor listed twice, a switch's two cases, branches to one copy)
            llvm::SmallPtrSet<BasicBlock *, 4> seen;
            auto first = true;
            for (auto *pred : preds)
            {
                if (!seen.insert(pred).second)
                {
                    continue;
                }

                // the first branch to it keeps the block itself
                if (first && !isa<InvokeInst>(pred->getTerminator()))
                {
                    first = false;
                    continue;
                }

                // an invoke's normal edge - a throw's, which is never taken - goes to a block of its own that ends the
                // program, with no calls to be bundled
                if (auto *II = dyn_cast<InvokeInst>(pred->getTerminator()))
                {
                    if (II->getNormalDest() == BB)
                    {
                        auto *end = BasicBlock::Create(F.getContext(), "", &F);
                        end->moveAfter(pred);
                        new UnreachableInst(F.getContext(), end);
                        II->setNormalDest(end);
                    }

                    continue;
                }

                if (!isa<BranchInst, SwitchInst>(pred->getTerminator()))
                {
                    continue;
                }

                ValueToValueMapTy map;
                auto *copy = CloneBasicBlock(BB, map, "", &F);
                copy->moveAfter(pred);
                for (auto &I : *copy)
                {
                    RemapInstruction(&I, map, RF_IgnoreMissingLocals | RF_NoModuleLevelChanges);
                }

                pred->getTerminator()->replaceSuccessorWith(BB, copy);
            }
        }

        return !shared.empty();
    }

    bool runOnFunction(Function &F)
    {
        auto MadeChange = splitSharedEndBlocks(F);

        llvm::SmallVector<CatchRegion> catchRegionsWorkSet;

        LLVM_DEBUG(llvm::dbgs() << "\n!! Function: " << F.getName(););
        LLVM_DEBUG(llvm::dbgs() << "\n!! Dump Before: ...\n" << F << "\n";);
        CatchRegion *catchRegion = nullptr;
        auto endOfCatch = false;
        auto endOfCatchIfResume = false;
        llvm::SmallVector<llvm::Instruction *> toRemoveWorkSet;

        // The regions still open, innermost last, as indexes into catchRegionsWorkSet (which
        // reallocates). A pad can be nested in a catch - a try, or a `using`, inside a catch
        // clause - and TryOpLowering says which catch in the tag after the pad (readPadTag). Its
        // code sits in the middle of the enclosing catch's, whose end only comes after it:
        // taking the new pad as the end of the old region, as this scan used to, left the catch
        // with no end at all (the pass then crashed on it), and making every pad `within none`
        // put an edge out of the catch funclet that the verifier rejects.
        llvm::SmallVector<int> openRegions;
        auto closeRegion = [&]() {
            if (!openRegions.empty())
            {
                openRegions.pop_back();
            }

            catchRegion = openRegions.empty() ? nullptr : &catchRegionsWorkSet[openRegions.back()];
        };

        // a call the pad does not dominate is not in its funclet, though it comes after the pad in the function's order:
        // an async function's code after an `await` in the try, resumed on its own path (#1963: an assert in the catch
        // was given the catch's bundle, "Instruction does not dominate all uses!")
        DominatorTree dominators(F);

        for (auto &I : instructions(F))
        {
            if (auto *LPI = dyn_cast<LandingPadInst>(&I))
            {
                auto [padId, parentPadId] = readPadTag(LPI, toRemoveWorkSet);
                auto parent = findRegionByPadId(catchRegionsWorkSet, parentPadId);

                catchRegionsWorkSet.push_back(CatchRegion());
                catchRegion = &catchRegionsWorkSet.back();

                catchRegion->landingPad = LPI;
                catchRegion->parent = parent;
                catchRegion->padId = padId;
                catchRegion->padBlock = LPI->getParent();

                // leave open what encloses the new pad, and nothing that was nested deeper; a pad
                // not nested in an open region starts afresh, as every pad always did
                while (!openRegions.empty() && openRegions.back() != parent)
                {
                    openRegions.pop_back();
                }

                openRegions.push_back(catchRegionsWorkSet.size() - 1);

                endOfCatch = false;
                continue;
            }

            // it is outsize of catch/finally region
            if (!catchRegion)
            {
                // A surplus end-of-catch marker, with no region left for it to close. See the
                // note at the `endOfCatch` handling below for where they come from; either way
                // one that survives is an unresolved symbol at link time, so it goes.
                if (isEndCatchCall(&I))
                {
                    toRemoveWorkSet.push_back(&I);
                    MadeChange = true;
                }

                continue;
            }

            if (endOfCatchIfResume && dyn_cast<ResumeInst>(&I))
            {
                endOfCatch = true;
            }

            endOfCatchIfResume = false;

            if (endOfCatch)
            {
                // A second end-of-catch marker can follow the one that just closed this region,
                // and it must not become the region's `end`: `end` is where the catchret goes,
                // and leaving an `__cxa_end_catch` there keeps an Itanium marker with no Win64
                // counterpart in the emitted code - an unresolved symbol at link time.
                //
                // They arise wherever a catch clause is ended twice over. A `try/catch` written
                // inside a catch clause is the case that found this: the inner `throw` ends the
                // enclosing catch ahead of itself (§9.14), and the outer try then emits its own
                // end marker as well, so the tail carries both. Skipping past them - staying in
                // this state rather than leaving it - handles any number of them and leaves the
                // real end instruction to close the region.
                if (isEndCatchCall(&I))
                {
                    toRemoveWorkSet.push_back(&I);
                    MadeChange = true;

                    // Unless this region is nested in one still open: then the marker is the
                    // enclosing catch's own - a try inside a catch clause ends both, inner one
                    // first. The inner catch returns here, into the enclosing funclet, and the
                    // enclosing catch ends at what follows.
                    if (openRegions.size() > 1)
                    {
                        catchRegion->end = &I;
                        closeRegion();
                        catchRegion->cxaEndCatch = &I;
                    }

                    continue;
                }

                // BR, or instraction without BR
                catchRegion->end = &I;
                endOfCatch = false;

                // the region it was nested in carries on, from this very instruction: a try inside
                // a catch clause returns into the enclosing catch, and what follows it there
                // (`step(8)` after the nested try) is that catch's code. Skipped, a call there got
                // no funclet bundle, and LLVM turned it into `unreachable` - a trap once the inliner
                // did not happen to fold the call away first (-O0).
                closeRegion();
                if (!catchRegion)
                {
                    continue;
                }
            }

            if (auto *II = dyn_cast<InvokeInst>(&I))
            {
                catchRegion->invokes.push_back(II);
            }

            if (dyn_cast<AllocaInst>(&I))
            {
                catchRegion->hasAlloca = true;
            }

            if (auto *CI = dyn_cast<CallInst>(&I))
            {
                if (CI->getCalledFunction() != nullptr && CI->getCalledFunction()->hasName())
                {
                    LLVM_DEBUG(llvm::dbgs() << "\n!! Call: " << CI->getCalledFunction()->getName() << "");

                    if (CI->getCalledFunction()->getName() == "__cxa_begin_catch")
                    {
                        LLVM_DEBUG(llvm::dbgs() << "\n!! __cxa_begin_catch : " << *CI << "\n";);
                        LLVM_DEBUG(llvm::dbgs() << "\n!! __cxa_begin_catch op 0 : " << *CI->getOperand(0) << "\n";);

                        toRemoveWorkSet.push_back(&I);
                        auto extractOp = cast<llvm::ExtractValueInst>(CI->getOperand(0));
                        toRemoveWorkSet.push_back(extractOp);
                        catchRegion->cxaBeginCatch = &I;
                        continue;
                    }

                    if (CI->getCalledFunction()->getName() == EH_PAD_FUNC_NAME)
                    {
                        // read at the pad by readPadTag, and removed there
                        continue;
                    }

                    if (CI->getCalledFunction()->getName() == "ts.internal.save_catch_var")
                    {
                        catchRegion->saveCatch = &I;
                        continue;
                    }

                    if (CI->getCalledFunction()->getName() == "__cxa_end_catch")
                    {
                        toRemoveWorkSet.push_back(&I);
                        catchRegion->cxaEndCatch = &I;
                        endOfCatch = true;
                        continue;
                    }

                    // possible end
                    if (CI->getCalledFunction()->getName() == "_CxxThrowException")
                    {
                        catchRegion->end = &I;

                        // For a catch, the end-of-catch handling below splits the block ahead
                        // of `end` and emits the catchret there, which leaves this call on the
                        // far side of it - outside the funclet. So it must not be collected
                        // into `calls`, which is what stamps the funclet bundle on: a bundle
                        // naming a pad the throw has already returned from is malformed IR,
                        // and it crashes the backend.
                        //
                        // The __cxa_end_catch marker above keeps the two apart for this same
                        // instruction whenever MLIRGen emitted one, by closing the region
                        // before the throw is ever reached. A throw the inliner brought in has
                        // no marker - the EndCatchOp that followed the call it replaced went
                        // with the rest of the now-unreachable code after it - so it has to be
                        // recognised on its own.
                        //
                        // Skipping the call is all that takes, though: leave the region open.
                        // This scan walks the function's instructions in order rather than by
                        // region, so after inlining a throw belonging to one catch can turn up
                        // while another is still open, and closing on it would strand the rest
                        // of that catch's calls with no bundle at all (00try_catch.ts).
                        //
                        // A cleanup region gets no catchret, so its throw stays inside the
                        // funclet and does still need the bundle; leave that path alone.
                        if (catchRegion->isCatch())
                        {
                            catchRegion->skippedThrows.push_back(CI);
                            continue;
                        }
                    }
                    else
                    {
                        LLVM_DEBUG(llvm::dbgs() << "\n!! WARNING Must be Invoke: " << I << "\n");

                        // TODO: uncomment me
                        /*
                        llvm_unreachable("CallInst must not be used in Try/Catch/Finally block as it will cause issue with incorrect unwind "
                                        "destination when Inliner inlines body of method");
                        */
                    }
                }
            }

            if (auto *II = dyn_cast<InvokeInst>(&I))
            {
                if (II->getCalledFunction() != nullptr && II->getCalledFunction()->hasName())
                {
                    LLVM_DEBUG(llvm::dbgs() << "\n!! Invoke: " << II->getCalledFunction()->getName() << "");

                    if (II->getCalledFunction()->getName() == "__cxa_end_catch")
                    {
                        toRemoveWorkSet.push_back(&I);
                        catchRegion->cxaEndCatch = &I;
                        catchRegion->end = &I;

                        endOfCatchIfResume = true;

                        continue;
                    }

                    // possible end
                    if (II->getCalledFunction()->getName() == "_CxxThrowException")
                    {
                        // do not put continue, we need to add facelet
                        catchRegion->end = &I;
                    }
                }
            }

            if (auto *CB = dyn_cast<CallBase>(&I))
            {
                if (catchRegion->padBlock && !dominators.dominates(catchRegion->padBlock, CB->getParent()))
                {
                    continue;
                }

                catchRegion->calls.push_back(CB);
                continue;
            }
        }

        findOtherCatchExits(catchRegionsWorkSet, toRemoveWorkSet);

        // a region the scan found no end for cannot be made a funclet; say so rather than crash
        for (auto &catchRegion : catchRegionsWorkSet)
        {
            if (!catchRegion.end)
            {
                report_fatal_error(Twine("Win32ExceptionPass: no end found for the exception handling region of a landing pad in '") +
                                   F.getName() + "'");
            }
        }

        chooseUnwindDests(catchRegionsWorkSet);

        // create begin of catch block (a parent comes before the regions nested in it)
        for (auto &catchRegion : catchRegionsWorkSet)
        {
            auto *LPI = catchRegion.landingPad;
            auto *parentPad = parentPadOf(catchRegionsWorkSet, catchRegion);

            LLVM_DEBUG(llvm::dbgs() << "\n!! Processing: " << *LPI << " isKnownSentinel: " << (LPI->isKnownSentinel() ? "true" : "false")
                                    << "\n";);

            // add catchswitch & catchpad
            llvm::IRBuilder<> Builder(LPI);
            llvm::LLVMContext &Ctx = Builder.getContext();

            if (catchRegion.isCatch())
            {
                // split
                BasicBlock *CurrentBB = LPI->getParent();
                BasicBlock *ContinuationBB = CurrentBB->splitBasicBlock(LPI->getIterator(), "catch");

                CurrentBB->getTerminator()->eraseFromParent();

                auto *CSI = CatchSwitchInst::Create(parentPad, catchRegion.unwindDest /*unwind to caller if null*/,
                                                    1, "catch.switch", CurrentBB);
                CSI->addHandler(ContinuationBB);

                // check what is type of catch
                auto value = LPI->getOperand(0);
                auto isNullInst = isa<ConstantPointerNull>(value);
                if (isNullInst || !catchRegion.saveCatch)
                {
                    // catch (...) as catch value is null
                    auto nullI8Ptr = ConstantPointerNull::get(PointerType::get(Ctx, 0));
                    auto iVal64 = ConstantInt::get(IntegerType::get(Ctx, 32), 64);
                    catchRegion.catchPad = CatchPadInst::Create(CSI, {nullI8Ptr, iVal64, nullI8Ptr}, "catchpad", LPI->getIterator());
                }
                else
                {
                    auto varRef = catchRegion.saveCatch->getOperand(1)->stripPointerCasts();
                    assert(varRef);
                    auto iValTypeId = ConstantInt::get(IntegerType::get(Ctx, 32), getTypeNumber(varRef->getType()));
                    catchRegion.catchPad = CatchPadInst::Create(CSI, {value, iValTypeId, varRef}, "catchpad", LPI->getIterator());
                    catchRegion.saveCatch->eraseFromParent();
                }
            }
            else
            {
                assert(catchRegion.isCleanup());

                catchRegion.cleanupPad = CleanupPadInst::Create(parentPad, {}, "cleanuppad", LPI->getIterator());
            }

            auto opBundle = getCallBundleFromCatchRegion(catchRegion);

#ifdef SAVE_STACK            
            // save stack
            if (catchRegion.hasAlloca)
            {
                // TODO: it seems I don't need opBundle here
                auto stackSaveFuncCallee = Intrinsic::getDeclaration(F.getParent(), Intrinsic::stacksave);
                auto callInst = Builder.CreateCall(stackSaveFuncCallee->getFunctionType(), stackSaveFuncCallee, {}, opBundle);
                catchRegion.stack = callInst;
            }
#endif

            if (isa_and_nonnull<ResumeInst>(catchRegion.end))
            {
                // (not one findOtherCatchExits already took, as a throw inside the funclet)
                for (auto *skippedThrow : catchRegion.skippedThrows)
                {
                    if (!llvm::is_contained(catchRegion.calls, skippedThrow))
                    {
                        catchRegion.calls.push_back(skippedThrow);
                    }
                }
            }

            // set funcset
            llvm::SmallVector<CallBase *> newCalls;
            for (auto callBase : catchRegion.calls)
            {
                auto replaceEndData = catchRegion.end == callBase;

                CallBase *newCallBase = nullptr;
                /*
                if (catchRegion.unwindDest)
                {
                    if (isa<CallInst>(callBase))
                    {
                        if (auto *CI = cast<CallInst>(callBase))
                        {
                            newCallBase = ToInvoke(CI, catchRegion.unwindDest, opBundle);
                        }
                    }
                }
                */

                // default case
                if (!newCallBase)
                {
                    newCallBase = CallBase::Create(callBase, opBundle, callBase->getIterator());
                }

                // the first call of a catch after a try nested in it is also that try's catch's end
                // (the catchret goes before it): every region's `end` follows the call
                for (auto &other : catchRegionsWorkSet)
                {
                    if (&other != &catchRegion && other.end == callBase)
                    {
                        other.end = newCallBase;
                    }
                }

                callBase->replaceAllUsesWith(newCallBase);
                callBase->eraseFromParent();

                newCalls.push_back(newCallBase);

                if (replaceEndData)
                {
                    catchRegion.end = newCallBase;
                }
            }

            catchRegion.calls.clear();
            catchRegion.calls.append(newCalls);

            // LLVM_DEBUG(llvm::dbgs() << "\nLanding Pad - Done. Function Dump: " << F << "\n\n";);

            MadeChange = true;
        }

        // the branches a catchret has replaced (see exitBranchOf)
        SmallPtrSet<llvm::Instruction *, 16> exitBranches;

        // create end of catch block
        for (auto &catchRegion : catchRegionsWorkSet)
        {
            auto *I = catchRegion.end;
            assert(I);
            auto *LPI = catchRegion.landingPad;
            assert(LPI);

            llvm::BasicBlock *retBlock = nullptr;

            llvm::IRBuilder<> Builder(I);
            llvm::LLVMContext &Ctx = Builder.getContext();

            // A catch region's `end` is otherwise just the first instruction after its
            // end-of-catch marker, and that can be an ordinary invoke: once the canonicalizer
            // merges a catch block into what follows it, a second try's first call comes
            // straight after the first catch. Treated like the end marker, that invoke got no
            // catchret, so the second try ran inside the first catch's funclet and crashed.
            // It has to be split off like any other instruction instead.
            auto *endInvoke = dyn_cast<InvokeInst>(I);
            if (endInvoke && catchRegion.isCatch() && !isCatchEndingInvoke(endInvoke))
            {
                endInvoke = nullptr;
            }

            auto *BI = dyn_cast<BranchInst>(I);
            if (BI)
            {
                if (catchRegion.isCatch())
                {
                    BI = exitBranchOf(BI, exitBranches);
                }

                retBlock = BI->getSuccessor(0);
            }
            else if (endInvoke)
            {
                retBlock = endInvoke->getNormalDest();
            }
            else if (dyn_cast<ResumeInst>(I))
            {
                // nothing todo
                toRemoveWorkSet.push_back(I);
            }
            else
            {
                retBlock = Builder.GetInsertBlock()->splitBasicBlock(I, "end.of.exception");
                BI = dyn_cast<BranchInst>(&retBlock->getPrevNode()->back());
                Builder.SetInsertPoint(BI);
            }

            toRemoveWorkSet.push_back(&*LPI);

#ifdef SAVE_STACK
            if (catchRegion.hasAlloca)
            {
                // TODO: if we already have stackrestore before we do not need this stack restore, it will cause the issue for optimization and thus will not be compiled
                // TODO: it seems I don't need opBundle here

                assert(catchRegion.stack);

                // restore stack
                auto opBundle = getCallBundleFromCatchRegion(catchRegion);
                auto stackRestoreFuncCallee = Intrinsic::getDeclaration(F.getParent(), Intrinsic::stackrestore);
                Builder.CreateCall(stackRestoreFuncCallee->getFunctionType(), stackRestoreFuncCallee, {catchRegion.stack}, opBundle);
            }
#endif            

            if (catchRegion.isCatch())
            {
                if (isa<ResumeInst>(I))
                {
                    // A catch-all that ends the way a cleanup does: the copy of a `finally` on the
                    // exceptional path, which TryOpLowering enters through a catch when it holds a
                    // try or a `return` (a cleanup funclet can do neither). Run to its end, the
                    // finally hands the exception on: rethrow it from inside the funclet, to the
                    // handler the region unwinds to, or to the caller.
                    llvm::SmallVector<OperandBundleDef> opBundle;
                    opBundle.emplace_back(OperandBundleDef("funclet", catchRegion.catchPad));

                    auto throwFunc = getThrowFn(Ctx, F.getParent());
                    auto nullI8Ptr = ConstantPointerNull::get(PointerType::get(Ctx, 0));
                    auto nullTI = ConstantPointerNull::get(cast<llvm::PointerType>(throwFunc.getFunctionType()->params()[1]));

                    // With a handler to go on to, the end-of-catch marker is an invoke that ends
                    // a block of its own, and is removed with the rest: the rethrow takes its place.
                    auto *rethrowAt = isa_and_nonnull<InvokeInst>(catchRegion.cxaEndCatch) ? catchRegion.cxaEndCatch : I;
                    if (auto *handlerPad = catchRegion.unwindDest)
                    {
                        auto *unreachableBB = BasicBlock::Create(Ctx, "rethrow.cont", &F);
                        new UnreachableInst(Ctx, unreachableBB);
                        InvokeInst::Create(throwFunc, unreachableBB, handlerPad, {nullI8Ptr, nullTI}, opBundle, "",
                                           rethrowAt->getIterator());
                    }
                    else
                    {
                        CallInst::Create(throwFunc, {nullI8Ptr, nullTI}, opBundle, "", rethrowAt->getIterator());
                        new UnreachableInst(Ctx, rethrowAt->getIterator());
                    }
                }
                else if (!endInvoke)
                {
                    assert(catchRegion.catchPad);
                    auto CR = CatchReturnInst::Create(catchRegion.catchPad, retBlock, BI ? BI->getParent() : I->getParent());
                    if (BI)
                    {
                        // remove BranchInst
                        BI->replaceAllUsesWith(CR);
                        toRemoveWorkSet.push_back(&*BI);
                    }
                }

                for (auto *marker : catchRegion.otherEndMarkers)
                {
                    catchReturnAt(catchRegion, marker, toRemoveWorkSet, exitBranches);
                }

                // convert call to Invoke with the same unwind
                /*
                llvm::SmallVector<OperandBundleDef> opBundle;
                opBundle.emplace_back(OperandBundleDef("funclet", catchRegion.catchPad));
                for (auto callBase : catchRegion.calls)
                {
                    if (isa<CallInst>(callBase))
                    {
                        if (auto *CI = cast<CallInst>(callBase))
                        {
                            LLVM_DEBUG(llvm::dbgs() << "\n!! CONVERT CALL TO INVOKE(catchpad): " << *callBase << "\n");

                            auto newCallBase = ToInvoke(CI, retBlock, opBundle);
                            callBase->replaceAllUsesWith(newCallBase);
                            callBase->eraseFromParent();
                        }
                    }
                }
                */
            }
            else
            {
                // cleanup
                assert(catchRegion.cleanupPad);

                BasicBlock *emptyBlockBefore = nullptr;
                if (I->getPrevNode() == nullptr)
                {
                    emptyBlockBefore = Builder.GetInsertBlock();
                }

                BasicBlock *CurrentBB = I->getParent();
                BasicBlock *ContinuationBB = CurrentBB->splitBasicBlock(CurrentBB->getTerminator(), "catch.pad");
                BasicBlock *CSIBlock =
                    emptyBlockBefore ? emptyBlockBefore : BasicBlock::Create(Ctx, "catch.dispatch", CurrentBB->getParent(), ContinuationBB);

                CurrentBB->getTerminator()->eraseFromParent();

                if (emptyBlockBefore)
                {
                    CurrentBB = emptyBlockBefore->getPrevNode();
                }

                // A cleanup with a handler to go on to (a `using` scope, or an owning local's
                // release, inside a try with a catch) hands the exception straight to it, as clang
                // does: `cleanupret unwind label <handler>`. Through the catch-all funclet below,
                // which rethrows, the exception was lost whenever the function also allocated on
                // the stack dynamically (a two-argument `print`): the handler did not catch the
                // rethrow, and the program terminated (#457). With no handler here the unwind goes on
                // to the caller: a rethrow is an exception inside the other, 7 KB of stack for each
                // frame it passes, so one thrown 150 calls deep overflowed the stack (JSON.parse of a
                // text nested too deeply, under rc and own). The funclet is left unreachable.
                auto *handlerPad = catchRegion.unwindDest;
                CleanupReturnInst::Create(catchRegion.cleanupPad, handlerPad, CurrentBB);

                // add rethrow code

                // beside the cleanup pad, in the same parent: cleanupret unwinds to it
                auto *CSI = CatchSwitchInst::Create(parentPadOf(catchRegionsWorkSet, catchRegion),
                                                    handlerPad /*unwind to caller if null*/,
                                                    1, "catchswitch", CSIBlock);

                CSI->addHandler(ContinuationBB);

                // catch (...) as catch value is null
                auto nullI8Ptr = ConstantPointerNull::get(PointerType::get(Ctx, 0));
                auto iVal64 = ConstantInt::get(IntegerType::get(Ctx, 32), 64);
                auto *CPI = CatchPadInst::Create(CSI, {nullI8Ptr, iVal64, nullI8Ptr}, "catchpad", ContinuationBB);

                // rethrow
                llvm::SmallVector<OperandBundleDef> opBundle;
                opBundle.emplace_back(OperandBundleDef("funclet", CPI));

                auto throwFunc = getThrowFn(Ctx, F.getParent());

                auto nullTI = ConstantPointerNull::get(cast<llvm::PointerType>(throwFunc.getFunctionType()->params()[1]));

                // TODO: we need to find block with unreachable first
                if (auto *unreachBlock = findUnreachableBlock(F))
                {
                    // TODO: I don't know why but we need it here
                    unreachBlock->setName("unreachable");
                    auto *BI = BranchInst::Create(unreachBlock, ContinuationBB);
                    Builder.SetInsertPoint(BI);
                }
                else
                {
                    auto *UI = new UnreachableInst(Ctx, ContinuationBB);
                    Builder.SetInsertPoint(UI);
                }

                Builder.CreateCall(throwFunc, {nullI8Ptr, nullTI}, opBundle);

                // end

                // convert call to Invoke with the same unwind
                /*
                llvm::SmallVector<OperandBundleDef> opBundleCleanup;
                opBundleCleanup.emplace_back(OperandBundleDef("funclet", catchRegion.cleanupPad));
                for (auto callBase : catchRegion.calls)
                {
                    if (isa<CallInst>(callBase))
                    {
                        if (auto *CI = cast<CallInst>(callBase))
                        {
                            LLVM_DEBUG(llvm::dbgs() << "\n!! CONVERT CALL TO INVOKE(cleanup): " << *callBase << "\n");

                            auto newCallBase = ToInvoke(CI, CSIBlock, opBundleCleanup);
                            callBase->replaceAllUsesWith(newCallBase);
                            callBase->eraseFromParent();
                        }
                    }
                }
                */

                // fix incorrect landing pad
                // inlineing messing up with landingpad, it may create landing pad with filter and catch clauses, so we are fixing
                // consequences
                llvm::SmallVector<OperandBundleDef> opBundleCleanup;
                opBundleCleanup.emplace_back(OperandBundleDef("funclet", catchRegion.cleanupPad));
                for (auto callBase : catchRegion.calls)
                {
                    if (isa<InvokeInst>(callBase))
                    {
                        if (auto *II = cast<InvokeInst>(callBase))
                        {
                            // an invoke into a pad nested in this cleanup stays as it is
                            if (II->getUnwindDest() != handlerPad &&
                                !isDescendantPad(catchRegionsWorkSet, catchRegion, II->getUnwindDest()))
                            {
                                LLVM_DEBUG(llvm::dbgs() << "\n!! FIX INVOKE(cleanup): " << *callBase << "\n");

                                // (with no handler, a call: what it throws goes to the caller too)
                                auto *newCallBase = handlerPad ? static_cast<CallBase *>(ToInvoke(callBase, handlerPad, opBundleCleanup))
                                                               : ToCall(II, opBundleCleanup);
                                callBase->replaceAllUsesWith(newCallBase);
                                callBase->eraseFromParent();
                            }
                        }
                    }
                }
            }

            // LLVM_DEBUG(llvm::dbgs() << "\nTerminator after: " << *RI->getParent()->getTerminator() << "\n\n";);
            // LLVM_DEBUG(llvm::dbgs() << "\nResume - Done. Function Dump: " << F << "\n\n";);

            MadeChange = true;
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! Dump Before cleanup process: ...\n" << F << "\n\n";);

        // remove
        for (auto CI : toRemoveWorkSet)
        {
            // Erase every PHI-node user first (there can be more than one, e.g. after
            // inlining merges control flow through several PHIs referencing the same
            // to-be-removed value); eraseFromParent() below requires no uses remain.
            while (!CI->use_empty())
            {
                auto UI = llvm::find_if(CI->users(), [](llvm::User *U) { return isa<PHINode>(U); });
                if (UI == CI->user_end())
                {
                    break;
                }

                cast<PHINode>(*UI)->eraseFromParent();
            }

            CI->eraseFromParent();
        }

        cleanupEmptyBlocksWithoutPredecessors(F);

        // LLVM_DEBUG(llvm::dbgs() << "\nDone. Function Dump: " << F << "\n\n";);

        LLVM_DEBUG(llvm::dbgs() << "\n!! Change: " << MadeChange;);
        LLVM_DEBUG(llvm::dbgs() << "\n!! Dump After: ...\n" << F << "\n\n";);

        return MadeChange;
    }

    // The tag TryOpLowering puts right after a pad on Windows (see LandingPadOpLowering):
    // ts.internal.eh_pad(this catch pad's id, id of the catch pad it is nested in). The call is
    // queued for removal. {0, 0} for an untagged pad - one at the top, as every pad used to be.
    static std::pair<int, int> readPadTag(LandingPadInst *LPI, llvm::SmallVector<llvm::Instruction *> &toRemove)
    {
        auto *CI = dyn_cast_or_null<CallInst>(LPI->getNextNode());
        if (!CI || !CI->getCalledFunction() || CI->getCalledFunction()->getName() != EH_PAD_FUNC_NAME)
        {
            return {0, 0};
        }

        toRemove.push_back(CI);
        auto id = cast<ConstantInt>(CI->getArgOperand(0))->getSExtValue();
        auto parent = cast<ConstantInt>(CI->getArgOperand(1))->getSExtValue();
        return {static_cast<int>(id), static_cast<int>(parent)};
    }

    static int findRegionByPadId(llvm::SmallVector<CatchRegion> &regions, int padId)
    {
        if (padId == 0)
        {
            return -1;
        }

        for (auto index = static_cast<int>(regions.size()) - 1; index >= 0; index--)
        {
            if (regions[index].padId == padId)
            {
                return index;
            }
        }

        return -1;
    }

    static bool isDescendantPad(llvm::SmallVector<CatchRegion> &regions, CatchRegion &region, BasicBlock *block)
    {
        auto index = static_cast<int>(&region - regions.data());
        for (auto &other : regions)
        {
            if (other.padBlock != block)
            {
                continue;
            }

            for (auto parent = other.parent; parent >= 0; parent = regions[parent].parent)
            {
                if (parent == index)
                {
                    return true;
                }
            }
        }

        return false;
    }

    // A catchswitch unwinds where exceptions leaving its region go: the first invoke of the
    // region that unwinds out of it. An invoke into a pad nested in the region is not one -
    // a catchswitch cannot unwind into its own descendants.
    //
    // With no such invoke, a region nested in it may still leave it: every call of a catch clause
    // that holds a `try` with a `finally`, or whose block is wrapped for its unwind cleanup (an
    // owning local, a `using`), unwinds into that nested pad, and the pad's cleanupret then goes
    // on to the `finally` around the catch. LLVM wants every edge out of a funclet to go where
    // its catchswitch unwinds, so the region takes the nested one's way out; with "unwind to
    // caller" there the module did not verify ("Unwind edges out of a catch must have the same
    // unwind dest as the parent catchswitch"). A nested region comes after its parent, so walking
    // them backwards settles each one before its parent asks.
    static void chooseUnwindDests(llvm::SmallVector<CatchRegion> &regions)
    {
        for (auto &region : regions)
        {
            for (auto *II : region.invokes)
            {
                if (!isDescendantPad(regions, region, II->getUnwindDest()))
                {
                    LLVM_DEBUG(llvm::dbgs() << "\n!! set (unwindDest) : " << *II << "\n";);
                    region.unwindDest = II->getUnwindDest();
                    break;
                }
            }
        }

        for (auto index = static_cast<int>(regions.size()) - 1; index >= 0; index--)
        {
            auto &region = regions[index];
            if (region.unwindDest)
            {
                continue;
            }

            for (auto &nested : regions)
            {
                if (nested.parent == index && nested.unwindDest && !isDescendantPad(regions, region, nested.unwindDest))
                {
                    region.unwindDest = nested.unwindDest;
                    break;
                }
            }
        }

        // What leaves a region that knows no way out itself (a cleanup that ends in a `resume`) leaves the
        // region around it too, so it goes where that one goes, not to the caller past it. A parent comes
        // before its nested regions.
        for (auto &region : regions)
        {
            if (!region.unwindDest && region.parent >= 0)
            {
                region.unwindDest = regions[region.parent].unwindDest;
            }
        }
    }

    static bool isCallTo(llvm::Instruction *I, StringRef name)
    {
        auto *CB = dyn_cast<CallBase>(I);
        return CB && CB->getCalledFunction() != nullptr && CB->getCalledFunction()->hasName() &&
               CB->getCalledFunction()->getName() == name;
    }

    static bool isAncestorRegion(llvm::SmallVector<CatchRegion> &regions, int ancestor, int index)
    {
        for (auto parent = regions[index].parent; parent >= 0; parent = regions[parent].parent)
        {
            if (parent == ancestor)
            {
                return true;
            }
        }

        return false;
    }

    // A catch clause can be left along more than one path - a `return`, `break` or `continue`
    // out of it, besides the end it falls through to - and each path ends the catch with its own
    // `__cxa_end_catch` marker. The scan in runOnFunction follows the layout, so it closes the
    // region at whichever marker comes first: every other way out was left a bare branch out of
    // the catchpad, and the calls on the way to it had no funclet bundle. WinEHPrepare turns both
    // into unreachable code, and the program hits a breakpoint (0x80000003) instead. With a catch
    // nested in another, the layout can even hand the inner catch's marker to the outer one.
    //
    // So walk each clause by its control flow from the pad, along normal edges up to each marker
    // it reaches: those are its ends, and every call on the way belongs to it. A catch nested in
    // the clause is walked first, and the clause's walk goes on after each of the nested catch's
    // ends, where it returns. The scan's `end` stays the region's end when it is one of them, and
    // the others become otherEndMarkers. A call that belongs to an unrelated region means the walk
    // has left the clause, so it stops there.
    static void findOtherCatchExits(llvm::SmallVector<CatchRegion> &regions,
                                    llvm::SmallVector<llvm::Instruction *> &toRemoveWorkSet)
    {
        DenseMap<CallBase *, int> callOwner;
        for (auto index = 0; index < static_cast<int>(regions.size()); index++)
        {
            for (auto *CB : regions[index].calls)
            {
                callOwner[CB] = index;
            }
        }

        auto related = [&](int one, int other) {
            return isAncestorRegion(regions, one, other) || isAncestorRegion(regions, other, one);
        };

        auto takeCall = [&](CallBase *CB, int index) {
            auto owner = callOwner.find(CB);
            if (owner != callOwner.end())
            {
                if (owner->second == index)
                {
                    return true;
                }

                if (!related(owner->second, index))
                {
                    return false;
                }

                auto &ownerRegion = regions[owner->second];
                ownerRegion.calls.erase(llvm::find(ownerRegion.calls, CB));
                if (auto *II = dyn_cast<InvokeInst>(CB))
                {
                    auto it = llvm::find(ownerRegion.invokes, II);
                    if (it != ownerRegion.invokes.end())
                    {
                        ownerRegion.invokes.erase(it);
                    }
                }
            }

            regions[index].calls.push_back(CB);
            if (auto *II = dyn_cast<InvokeInst>(CB))
            {
                regions[index].invokes.push_back(II);
            }

            callOwner[CB] = index;
            return true;
        };

        // every end-of-catch marker of each catch region, in the order its walk reaches them
        llvm::SmallVector<llvm::SmallVector<llvm::Instruction *, 2>> exits(regions.size());

        // a region nested in another comes after it, so walking backwards walks a nested catch first
        for (auto index = static_cast<int>(regions.size()) - 1; index >= 0; index--)
        {
            auto &region = regions[index];
            if (!region.isCatch())
            {
                continue;
            }

            SmallPtrSet<llvm::Instruction *, 16> visited;
            llvm::SmallVector<llvm::Instruction *> worklist;
            auto pushStart = [&](llvm::Instruction *I) {
                if (I && visited.insert(I).second)
                {
                    worklist.push_back(I);
                }
            };

            // where control goes on in this clause after one of a nested catch's ends
            auto pushAfterEnd = [&](llvm::Instruction *marker) {
                if (auto *II = dyn_cast<InvokeInst>(marker))
                {
                    pushStart(&II->getNormalDest()->front());
                }
                else
                {
                    pushStart(marker->getNextNode());
                }
            };

            pushStart(region.landingPad->getNextNode());
            while (!worklist.empty())
            {
                for (auto *I = worklist.pop_back_val(); I; I = I->getNextNode())
                {
                    if (isCallTo(I, "__cxa_end_catch"))
                    {
                        // an Itanium marker with no Win64 counterpart, whichever region the scan put it in
                        if (!llvm::is_contained(toRemoveWorkSet, I))
                        {
                            toRemoveWorkSet.push_back(I);
                        }

                        // an invoked one says where exceptions leaving the region go (chooseUnwindDests),
                        // which a rethrow at this end needs
                        auto *II = dyn_cast<InvokeInst>(I);
                        if (II && !llvm::is_contained(region.invokes, II))
                        {
                            region.invokes.push_back(II);
                        }

                        exits[index].push_back(I);
                        break;
                    }

                    // A throw ends the walk. It runs inside the funclet, and needs the bundle, unless
                    // it is the region's `end`, which the catchret goes in front of (see the scan):
                    // this walk stops at each end-of-catch marker, so a throw it reaches comes
                    // before any of them. Two the scan left without one crashed the program:
                    // - an invoked one, which unwinds to a pad the catch is nested in (a throw in a
                    //   try or a `using` nested in the clause), laid out after a `return`'s catchret;
                    // - a throw the inliner brought into one branch of the clause, `catch (e) {
                    //   f(); }` with `f` inlined, the other branch ending the catch: codegen dropped
                    //   the bundle-less call, and the funclet ran on into the next function.
                    if (isCallTo(I, "_CxxThrowException"))
                    {
                        if (I != region.end)
                        {
                            takeCall(cast<CallBase>(I), index);
                        }

                        break;
                    }

                    auto *CB = dyn_cast<CallBase>(I);
                    if (CB && !isCallTo(I, "__cxa_begin_catch") && !isCallTo(I, EH_PAD_FUNC_NAME) &&
                        !isCallTo(I, "ts.internal.save_catch_var") && !takeCall(CB, index))
                    {
                        break;
                    }

                    if (!I->isTerminator())
                    {
                        continue;
                    }

                    // not an invoke's unwind edge: that goes to another region's pad - unless it is a
                    // catch nested in this clause, which comes back here at its ends
                    if (auto *II = dyn_cast<InvokeInst>(I))
                    {
                        pushStart(&II->getNormalDest()->front());
                        for (auto nested = index + 1; nested < static_cast<int>(regions.size()); nested++)
                        {
                            if (regions[nested].parent == index && regions[nested].padBlock == II->getUnwindDest() &&
                                regions[nested].isCatch())
                            {
                                for (auto *marker : exits[nested])
                                {
                                    pushAfterEnd(marker);
                                }
                            }
                        }
                    }
                    else
                    {
                        for (auto *succ : successors(I->getParent()))
                        {
                            pushStart(&succ->front());
                        }
                    }
                }
            }

            if (exits[index].empty())
            {
                continue;
            }

            auto isScanEnd = [&](llvm::Instruction *marker) {
                return marker == region.cxaEndCatch || marker == region.end || marker->getNextNode() == region.end;
            };

            // An end that hands the exception on (the copy of a finally entered through a catch, run
            // to its end: end-of-catch, then `resume`) is one only the end-of-catch loop can finish,
            // by rethrowing from inside the funclet - so it is the region's `end` whatever the scan
            // took, and a `return` out of that finally is the other end.
            auto resumeAfter = [](llvm::Instruction *marker) -> llvm::Instruction * {
                auto *next = isa<InvokeInst>(marker) ? &cast<InvokeInst>(marker)->getNormalDest()->front()
                                                     : marker->getNextNode();
                return isa_and_nonnull<ResumeInst>(next) ? next : nullptr;
            };

            auto primary = llvm::find_if(exits[index], resumeAfter);
            if (primary != exits[index].end())
            {
                region.cxaEndCatch = *primary;
                region.end = resumeAfter(*primary);
            }
            else
            {
                primary = llvm::find_if(exits[index], isScanEnd);
            }

            if (primary == exits[index].end())
            {
                // the scan gave this region another catch's end: take its own first one instead
                primary = exits[index].begin();
                region.cxaEndCatch = *primary;
                region.end = isa<InvokeInst>(*primary) ? *primary : (*primary)->getNextNode();
            }

            for (auto *marker : exits[index])
            {
                if (marker != *primary)
                {
                    region.otherEndMarkers.push_back(marker);
                }
            }
        }
    }

    // The catchret after one of a catch's otherEndMarkers, as the end-of-catch loop makes one for
    // `end`. The marker itself is already on the removal list. Not the instruction after it: that
    // can be a call the funclet-bundle loop has since replaced. An invoked marker ends its block
    // and is the end itself, as in the scan.
    static void catchReturnAt(CatchRegion &catchRegion, llvm::Instruction *marker,
                              llvm::SmallVector<llvm::Instruction *> &toRemoveWorkSet,
                              SmallPtrSet<llvm::Instruction *, 16> &exitBranches)
    {
        auto *I = isa<InvokeInst>(marker) ? marker : marker->getNextNode();
        if (isCatchEndingInvoke(I))
        {
            return;
        }

        auto *BI = dyn_cast<BranchInst>(I);
        if (!BI || !BI->isUnconditional())
        {
            auto *retBlock = I->getParent()->splitBasicBlock(I, "end.of.exception");
            BI = cast<BranchInst>(retBlock->getPrevNode()->getTerminator());
        }

        BI = exitBranchOf(BI, exitBranches);
        auto *CR = CatchReturnInst::Create(catchRegion.catchPad, BI->getSuccessor(0), BI->getParent());
        BI->replaceAllUsesWith(CR);
        toRemoveWorkSet.push_back(BI);
    }

    // The branch a catch's catchret takes the place of. A `return` or `break` out of a catch nested
    // in another catch leaves both at once: their end-of-catch markers come one after the other,
    // and both ends are the one branch after them. The outer catch, made first, has put its
    // catchret there already; a second one in the same block was a second terminator, and the
    // branch went on the removal list twice (the compiler crashed erasing it again). The nested
    // catch leaves into a block of its own instead, which holds the outer one's catchret.
    static BranchInst *exitBranchOf(BranchInst *BI, SmallPtrSet<llvm::Instruction *, 16> &exitBranches)
    {
        if (exitBranches.insert(BI).second)
        {
            return BI;
        }

        auto *outerExit = BI->getParent()->splitBasicBlock(BI, "end.of.nested.catch");
        auto *nestedBI = cast<BranchInst>(outerExit->getPrevNode()->getTerminator());
        exitBranches.insert(nestedBI);
        return nestedBI;
    }

    // the pad a region's own pads are created within: its parent region's, or none
    static Value *parentPadOf(llvm::SmallVector<CatchRegion> &regions, CatchRegion &region)
    {
        if (region.parent >= 0)
        {
            auto &parent = regions[region.parent];
            if (parent.catchPad)
            {
                return parent.catchPad;
            }

            if (parent.cleanupPad)
            {
                return parent.cleanupPad;
            }
        }

        return ConstantTokenNone::get(region.landingPad->getContext());
    }

    llvm::SmallVector<OperandBundleDef> getCallBundleFromCatchRegion(CatchRegion &catchRegion)
    {
        llvm::SmallVector<OperandBundleDef> opBundle;
        if (catchRegion.catchPad)
        {
            opBundle.emplace_back(OperandBundleDef("funclet", catchRegion.catchPad));
        }
        else if (catchRegion.cleanupPad)
        {
            opBundle.emplace_back(OperandBundleDef("funclet", catchRegion.cleanupPad));
        }
        else
        {
            // every CatchRegion gets exactly one of catchPad/cleanupPad set, at the same site
            // that first identifies it (both branches above set one or the other, never
            // neither) - same invariant this file already asserts elsewhere (lines 393, 426)
            // rather than crashing via llvm_unreachable; match that existing convention.
            assert(catchRegion.catchPad || catchRegion.cleanupPad);
        }

        return opBundle;
    }

    int getTypeNumber(Type *catchValType)
    {
        if (catchValType->isIntegerTy() || catchValType->isFloatTy())
        {
            return 0;
        }

        // default if char*, class etc
        return 1;
    }

    llvm::StructType *getThrowInfoType(LLVMContext &Ctx)
    {
        if (ThrowInfoType)
        {
            return ThrowInfoType;
        }

        llvm::Type *FieldTypes[] = {
            IntegerType::get(Ctx, 32),                // Flags
            PointerType::get(Ctx, 0), // CleanupFn
            PointerType::get(Ctx, 0), // ForwardCompat
            PointerType::get(Ctx, 0)  // CatchableTypeArray
        };
        ThrowInfoType = llvm::StructType::create(Ctx, FieldTypes, "eh.ThrowInfo");
        return ThrowInfoType;
    }

    llvm::FunctionCallee getThrowFn(LLVMContext &Ctx, llvm::Module *module)
    {
        auto globalFunc = module->getNamedValue("_CxxThrowException");
        if (globalFunc)
        {
            return cast<llvm::Function>(globalFunc);
        }

        // _CxxThrowException is passed an exception object and a ThrowInfo object
        // which describes the exception.
        llvm::Type *Args[] = {PointerType::get(Ctx, 0), PointerType::get(Ctx, 0)};
        auto *FTy = llvm::FunctionType::get(Type::getVoidTy(Ctx), Args, /*isVarArg=*/false);
        auto Throw = Function::Create(FTy, llvm::GlobalValue::LinkageTypes::ExternalLinkage, "_CxxThrowException", module);
        // On 32-bit x86 this is __stdcall; CxxThrowCallingConvPass sets that on it and its call sites.

        return Throw;
    }

    InvokeInst *ToInvoke(CallBase *CB, BasicBlock *unwind, llvm::SmallVector<OperandBundleDef> &opBundle)
    {
        // An invoke already ends its block and already names a normal destination, so all it
        // needs is its unwind edge redirected and the bundle added - not a block of its own.
        // Splitting at one puts it alone in the continuation block, and every caller erases it
        // immediately afterwards, which leaves that block empty and without a terminator while
        // the real continuation is left with no predecessors at all. A `using` in a nested
        // scope inside a try body produced exactly that, and the empty block crashed the
        // inliner. Cloning it in place is what the funclet-bundle loop above already does.
        if (auto *II = dyn_cast<InvokeInst>(CB))
        {
            auto *newInvoke = cast<InvokeInst>(CallBase::Create(II, opBundle, II->getIterator()));
            newInvoke->setUnwindDest(unwind);
            return newInvoke;
        }

        BasicBlock *CurrentBB = CB->getParent();
        BasicBlock *ContinuationBB = CurrentBB->splitBasicBlock(CB->getIterator(), "invoke.cont");

        CurrentBB->getTerminator()->eraseFromParent();

        SmallVector<Value *> args;
        for (auto &arg : CB->args())
        {
            args.push_back(CB->getArgOperand(arg.getOperandNo()));
        }

        auto newInvoke =
            InvokeInst::Create(CB->getFunctionType(), CB->getCalledOperand(), ContinuationBB, unwind, args, opBundle, "invoke", CurrentBB);

        return newInvoke;
    }

    // The invoke as a call, and a branch to where it went on to; the caller erases the invoke.
    static CallInst *ToCall(InvokeInst *II, llvm::SmallVector<OperandBundleDef> &opBundle)
    {
        SmallVector<Value *> args(II->args());
        auto *call = CallInst::Create(II->getFunctionType(), II->getCalledOperand(), args, opBundle, "", II->getIterator());
        call->setCallingConv(II->getCallingConv());
        call->setAttributes(II->getAttributes());
        call->setDebugLoc(II->getDebugLoc());
        call->copyMetadata(*II);

        II->getUnwindDest()->removePredecessor(II->getParent());
        auto *branch = BranchInst::Create(II->getNormalDest(), II->getIterator());
        branch->setDebugLoc(II->getDebugLoc());
        return call;
    }

    void cleanupEmptyBlocksWithoutPredecessors(Function &F)
    {
        auto any = false;
        do
        {
            any = false;
            SmallPtrSet<BasicBlock *, 16> workSet;
            for (auto &regionBlock : F)
            {

                if (regionBlock.isEntryBlock())
                {
                    continue;
                }

                if (regionBlock.hasNPredecessors(0))
                {
                    auto count = std::distance(regionBlock.begin(), regionBlock.end());
                    if (count == 0 || (count == 1 && (isa<BranchInst>(regionBlock.begin()) || isa<UnreachableInst>(regionBlock.begin()))))
                    {
                        LLVM_DEBUG(llvm::dbgs() << "\n!! REMOVING EMPTY BLOCK: ..." << regionBlock << "\n";);
                        workSet.insert(&regionBlock);
                    }
                }
            }

            for (auto blockPtr : workSet)
            {
                blockPtr->eraseFromParent();
                any = true;
            }
        } while (any);
    }

    BasicBlock *findUnreachableBlock(Function &F)
    {
        SmallPtrSet<BasicBlock *, 16> workSet;
        for (auto &regionBlock : F)
        {
            auto count = std::distance(regionBlock.begin(), regionBlock.end());
            if (count == 1 && isa<UnreachableInst>(regionBlock.begin()))
            {
                return &regionBlock;
            }
        }

        return nullptr;
    }
};

namespace ts
{
    bool verifyFunction(llvm::Function &F) 
    {
        llvm::ReversePostOrderTraversal<llvm::Function *> RPOT(&F);

        for (llvm::BasicBlock *BI : RPOT) 
        {
            for (BasicBlock::iterator II = BI->begin(), IE = BI->end(); II != IE;)
            {
                assert(II->getParent() == &*BI && "Moved to a different block!");
                ++II;
            }
        }

        return true;            
    }

    llvm::PreservedAnalyses Win32ExceptionPass::run(llvm::Function &F, llvm::FunctionAnalysisManager &AM)
    {
        Win32ExceptionPassCode TSEP{};
        if (!TSEP.runOnFunction(F))
        {
            LLVM_DEBUG(verifyFunction(F););

            return llvm::PreservedAnalyses::all();
        }

        return llvm::PreservedAnalyses::none();
    }
}