#include "TypeScript/Config.h"
#include "TypeScript/Defines.h"
#include "TypeScript/MLIRGen.h"
#include "TypeScript/Passes.h"
#include "TypeScript/ProgramClassFacts.h"
#include "TypeScript/DiagnosticHelper.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/TypeScriptDialectTranslation.h"
#include "TypeScript/TypeScriptGC.h"
#ifdef ENABLE_ASYNC
#include "TypeScript/AsyncDialectTranslation.h"
#endif
#ifdef ENABLE_EXCEPTIONS
#include "TypeScript/Pass/LandingPadFixPass.h"
#include "TypeScript/Pass/ItaniumEndCatchPass.h"
#include "TypeScript/Pass/Win32ExceptionPass.h"
#include "TypeScript/Pass/WasmExceptionPass.h"
#include "TypeScript/Pass/WasmCallSignaturePass.h"
#include "TypeScript/Pass/CxxThrowCallingConvPass.h"
#endif
#include "TypeScript/Pass/ExportFixPass.h"
#ifdef ENABLE_DEBUGINFO_PATCH_INFO
#include "TypeScript/Pass/DebugInfoPatchPass.h"
#endif
#include "TypeScript/Pass/MemAllocFixPass.h"
#include "TypeScript/Pass/AliasPass.h"
#include "TypeScript/Pass/FunctionAdaptersPass.h"
#include "TypeScript/Pass/HeldBasesPass.h"

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/Timing.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#ifdef ENABLE_ASYNC
#include "mlir/Dialect/Async/Passes.h"
#include "mlir/Conversion/AsyncToLLVM/AsyncToLLVM.h"
#endif

#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Operator.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/Instrumentation/AddressSanitizer.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/JumpThreading.h"
#include "llvm/Transforms/Scalar/InductiveRangeCheckElimination.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "TypeScript/Pass/ArrayGrowVersioningPass.h"
#include "TypeScript/Pass/ArrayNestAliasPass.h"
#include "TypeScript/Pass/ArrayLoopEntryPass.h"
#include "TypeScript/Pass/CountedStepNoWrapPass.h"
#include "TypeScript/Pass/ArrayLoopIntBoundPass.h"
#include "TypeScript/Pass/ArrayRangeCheckFormPass.h"
#include "TypeScript/Pass/CharCodeAtPass.h"
#include "TypeScript/Pass/CharacterTextPass.h"
#include "TypeScript/Pass/InstanceOfPass.h"
#include "TypeScript/Pass/LoopObjectPass.h"
#include "TypeScript/Pass/IntegerRemainderPass.h"
#include "TypeScript/Pass/CarriedBoxPass.h"
#include "TypeScript/Pass/CarriedFieldPass.h"
#include "TypeScript/Pass/CarriedTextPass.h"
#include "TypeScript/Pass/GrownTextPass.h"
#include "TypeScript/Pass/TextCopies.h"
#include "TypeScript/Pass/IntegerSumPass.h"
#include "TypeScript/Pass/WholeAddendPass.h"
#include "TypeScript/Pass/CarriedSelectPass.h"
#include "TypeScript/Pass/CountersMeetPass.h"
#include "TypeScript/Pass/CounterStepRoomPass.h"
#include "TypeScript/Pass/LibraryMathPass.h"
#include "TypeScript/Pass/FastReductionsPass.h"
#include "TypeScript/Pass/NarrowStoredValuePass.h"
#include "TypeScript/Pass/GuardedStepStorePass.h"
#include "TypeScript/Pass/NumberToIntPass.h"
#include "TypeScript/Pass/HeldObjectLoadsPass.h"
#include "TypeScript/Pass/SearchLoopCounterPass.h"
#include "TypeScript/Pass/ScaledIndexWindowPass.h"
#include "TypeScript/Pass/ConvergingIndexPass.h"
#include "TypeScript/Pass/ConstructorFieldsPass.h"
#include "TypeScript/Pass/LocalBlockPass.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/CallPromotionUtils.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/CFG.h"
#include "llvm/Support/CommandLine.h"

#include <mutex>
#include "llvm/Support/Path.h"
#include "llvm/Support/FormatVariadic.h"

#ifdef GC_ENABLE
#include "llvm/IR/GCStrategy.h"
#include "llvm/CodeGen/LinkAllAsmWriterComponents.h"
#include "llvm/CodeGen/LinkAllCodegenComponents.h"
#endif

#include "TypeScript/TypeScriptCompiler/Defines.h"
#include "TypeScript/DataStructs.h"

#define ENABLE_CUSTOM_PASSES 1
#define ENABLE_OPT_PASSES 1
// #define SAVE_VIA_PASS 1
//  TODO: if you uncomment it you will have exception in test 00try_finally.ts error: empty block: expect at least a terminator
// #define AFFINE_MODULE_PASS 1

#define DEBUG_TYPE "tslang"

namespace cl = llvm::cl;

extern cl::opt<std::string> inputFilename;
extern cl::opt<enum Action> emitAction;
extern cl::opt<bool> enableOpt;
extern cl::opt<int> optLevel;
extern cl::opt<int> sizeLevel;
extern cl::opt<bool> disableWarnings;
extern cl::opt<bool> verifyOwnership;
extern cl::opt<bool> ownSkipInference;
extern cl::opt<std::string> mainFuncName;
extern cl::opt<bool> noStackPromotion;
extern cl::opt<bool> noStringAppendBuilder;
extern cl::opt<bool> noBorrowFactsExport;
extern cl::opt<unsigned> stackPromotionMaxObject;
extern cl::opt<unsigned> stackPromotionMaxFrame;
extern cl::opt<bool> stackPromotionReport;
extern cl::opt<bool> ownReport;

mlir::TimingScope &compileTiming();

// LocalBlockPass, and SROA for a function it changed
struct LocalBlocksPass : llvm::PassInfoMixin<LocalBlocksPass>
{
    llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &AM)
    {
        auto preserved = ts::LocalBlockPass().run(F, AM);
        if (preserved.areAllPreserved())
        {
            return preserved;
        }

        AM.invalidate(F, preserved);
        preserved.intersect(llvm::SROAPass(llvm::SROAOptions::PreserveCFG).run(F, AM));
        return preserved;
    }
};

namespace
{
// The passes for an index that is computed, as one: the clean-up after them (SimplifyCFG, InstCombine) is run only
// for a function they changed. Run for every function it made a select of the branch in `if (a[i] > m) m = a[i]`
// before CarriedSelectPass had seen it, and a maximum was no longer vectorized.
class ComputedIndexPass : public llvm::PassInfoMixin<ComputedIndexPass>
{
  public:
    ComputedIndexPass(bool held) : held(held)
    {
    }

    llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM)
    {
        auto any = false;
        auto ran = [&](auto pass) {
            auto preserved = pass.run(F, FAM);
            if (preserved.areAllPreserved())
            {
                return false;
            }

            FAM.invalidate(F, preserved);
            any = true;
            return true;
        };

        ran(ts::HeldObjectLoadsPass(held));
        // an index that is the counter times a constant: a copy of the loop without its window tests, for a count
        // that keeps it inside
        if (ran(ts::ScaledIndexWindowPass()))
        {
            ran(llvm::SimplifyCFGPass());
            ran(llvm::InstCombinePass());
            // (once more: without its test against 0 an index's count is read in every round, so it can be read
            // in front of the loop under own and none too, and the test against it goes the same way)
            ran(ts::HeldObjectLoadsPass(held));
            if (ran(ts::ScaledIndexWindowPass()))
            {
                ran(llvm::SimplifyCFGPass());
                ran(llvm::InstCombinePass());
            }
        }

        // a binary search: the middle of two values that close in on each other stays between them
        if (ran(ts::ConvergingIndexPass()))
        {
            ran(llvm::SimplifyCFGPass());
            ran(llvm::InstCombinePass());
        }

        return any ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
    }

  private:
    bool held;
};
} // namespace

int runMLIRPasses(mlir::MLIRContext &context, llvm::SourceMgr &sourceMgr, mlir::OwningOpRef<mlir::ModuleOp> &module, CompileOptions &compileOptions)
{
    mlir::SmallVector<std::unique_ptr<mlir::Diagnostic>> postponedMessages;
    mlir::ScopedDiagnosticHandler diagHandler(&context, [&](mlir::Diagnostic &diag)
                                              { postponedMessages.emplace_back(new mlir::Diagnostic(std::move(diag))); });

    // what MLIRGen recorded for a program build to make vtable slots null (#1339): the driver planned with it already
    // (the plan is carried out below), or the module is not of a closed program build
    mlir::typescript::dropVirtualSlotFacts(*module);

    mlir::PassManager pm(&context);
    // Apply any generic pass manager command line options and run the pipeline.
    applyPassManagerCLOptions(pm);
    pm.enableTiming(compileTiming());

    // Check to see what granularity of MLIR we are compiling to.
    bool isLoweringToAffine = emitAction >= Action::DumpMLIRAffine;
    bool isLoweringToLLVM = emitAction >= Action::DumpMLIRLLVM;

    // `a.push(f())` where `f` writes `a` (not under own: MLIRGen marks none)
    pm.addPass(mlir::typescript::createArrayReceiverPass());

    // Before anything is lowered, and in every memory model: the ops it removes erase on the
    // way to LLVM under `gc` and `none` anyway, so doing this here keeps the IR the same shape
    // in all three and keeps the ownership verifier checking one thing rather than two.
    // first of all: a program with a tuple's write that would be lost is refused (#2395)
    pm.addPass(mlir::typescript::createLostTupleWritePass());
    pm.addPass(mlir::typescript::createInterfaceTupleReadsPass());

    pm.addPass(mlir::typescript::createOwnedReturnConsumptionPass(compileOptions));

    if (isLoweringToAffine)
    {
        // here a store's place is told from a read, and a check in a `try` still becomes an invoke of its handler
        // (without --check-reads too: a file can ask for it, `// @check-reads true`; with no read marked it does nothing)
        pm.addPass(mlir::typescript::createArrayReadCheckPass());

        pm.addPass(mlir::createCanonicalizerPass());

#ifdef ENABLE_ASYNC
        pm.addPass(mlir::createAsyncToAsyncRuntimePass());
#endif

#ifndef AFFINE_MODULE_PASS
        mlir::OpPassManager &optPM = pm.nest<mlir::typescript::FuncOp>();

        // Partially lower the TypeScript dialect with a few cleanups afterwards.
        optPM.addPass(mlir::typescript::createLowerToAffineTSFuncPass(compileOptions));
        optPM.addPass(mlir::createCanonicalizerPass());
        optPM.addPass(mlir::typescript::createRelocateConstantPass());

        mlir::OpPassManager &optPM2 = pm.nest<mlir::func::FuncOp>();

        // Partially lower the TypeScript dialect with a few cleanups afterwards.
        optPM2.addPass(mlir::typescript::createLowerToAffineFuncPass(compileOptions));
        optPM2.addPass(mlir::createCanonicalizerPass());

        pm.addPass(mlir::typescript::createLowerToAffineModulePass(compileOptions));
        pm.addPass(mlir::createCanonicalizerPass());
#else
        pm.addPass(mlir::typescript::createLowerToAffineModulePass(compileOptions));
        pm.addPass(mlir::createCanonicalizerPass());

        mlir::OpPassManager &optPM = pm.nest<mlir::typescript::FuncOp>();
        optPM.addPass(mlir::typescript::createRelocateConstantPass());
#endif

        // Ahead of the optimisation passes, so it checks what MLIRGen and the affine lowering
        // actually produced rather than what the inliner left of it, and after the lowering,
        // because that is what turns unwind paths into ordinary CFG edges.
        if (verifyOwnership)
        {
            pm.nest<mlir::typescript::FuncOp>().addPass(mlir::typescript::createOwnershipVerifierPass());
        }

        // Under own, after the verifier: the verifier pairs rc's acquisitions with their
        // releases, and inference erases the acquisitions it proves are the one owner's. Inference
        // either erases a retain or reports it, and a program it reports stops here.
        // Named after the module's own file, the main buffer, not inputFilename, so a symbol is
        // never another module's.
        llvm::StringRef moduleFile = inputFilename;
        if (sourceMgr.getNumBuffers() > 0 && inputFilename != "-")
        {
            moduleFile = sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID())->getBufferIdentifier();
        }

        // Nothing links the object of a JIT-run program, nor those the JIT cache compiles beside
        // it: they are only loaded into the JIT.
        auto linkedByOthers = !compileOptions.isJit && !compileOptions.jitCache;

        if (compileOptions.memoryModel == MemoryModelOwn && !ownSkipInference)
        {
            // a program's exports are seen by no other module (own spec 31): an executable, or the
            // module the JIT enters (a module the JIT cache compiles beside it has isJit off). What
            // its object tells a module linking it is written whatever it exports: a static
            // library is compiled with --export=none.
            pm.addPass(mlir::typescript::createOwnershipSignaturePass(
                compileOptions.isExecutable || compileOptions.isJit,
                linkedByOthers ? SHARED_LIB_OWN_OBJECT_FACTS + typescript::moduleSymbolSuffix(moduleFile) : "",
                compileOptions.ownCountsFallback(),
                // the program's own module (not a module --emit=exe compiles beside it: generateEntryPoint), with no
                // import cycle that --emit=exe would compile part by part (the JIT makes a cycle one module)
                compileOptions.generateEntryPoint &&
                    (compileOptions.isJit || (compileOptions.isExecutable && !compileOptions.importCycle)),
                compileOptions.programClosed, compileOptions.classesExtendedOutside,
                /*declareObjectFacts=*/compileOptions.jitCache && compileOptions.compiledAsImport));
            // what the function passes below ask of the whole module, computed once, here, for them to
            // read: they run on several threads at once. The two nests are one adaptor (adjacent ones
            // merge), so it stays cached for both
            pm.addPass(mlir::typescript::createOwnershipModuleFactsPass(compileOptions.ownCountsFallback()));

            pm.nest<mlir::typescript::FuncOp>().addPass(
                mlir::typescript::createOwnershipInferencePass(compileOptions.ownCountsFallback(), ownReport));
            // an `await`'s continuation and a `for await` body, outlined by the async lowering
            pm.nest<mlir::func::FuncOp>().addPass(
                mlir::typescript::createOwnershipInferencePass(compileOptions.ownCountsFallback(), ownReport));
        }

        // the vtable slots a program build found no call names made null, and the methods only they named private
        // (#1339, ProgramClassFacts.h): after -mm=own's passes, whose signature pass reads the vtables to know what a
        // virtual call may run
        pm.addPass(mlir::typescript::createApplyUnreadVirtualSlotsPass());

        // `s += x` on a local string in place (docs/superpowers/specs/2026-12-10-string-append-builder-design.md):
        // after ownership inference, which settles the Retain/ReleaseSlot around an append, and before stack
        // promotion, which could put a concatenation on the stack, where it could not grow. Every model.
        if (!noStringAppendBuilder)
        {
            if (compileOptions.memoryModel == MemoryModelGC)
            {
                // (the program's own module, which no other reads: as the signature pass is told below own)
                auto isClosed = compileOptions.generateEntryPoint &&
                                (compileOptions.isJit || (compileOptions.isExecutable && !compileOptions.importCycle));
                pm.addPass(mlir::typescript::createTextMarksPass(isClosed));
            }

            pm.nest<mlir::typescript::FuncOp>().addPass(mlir::typescript::createStringAppendBuilderPass(compileOptions.tracksOwnership()));
            pm.nest<mlir::func::FuncOp>().addPass(mlir::typescript::createStringAppendBuilderPass(compileOptions.tracksOwnership()));
        }

        // What this module promises importers about its parameters, whether or not it promotes
        // anything itself. Nothing imports a JIT-run program, nor the modules the JIT cache
        // compiles beside it (isJit off, jitCache on): their objects are only loaded into the
        // JIT, never linked, and the program run there does not read facts from them
        // (StackPromotionPass).
        if (linkedByOthers && !noBorrowFactsExport)
        {
            pm.addPass(mlir::typescript::createBorrowFactsExportPass(
                SHARED_LIB_BORROW_FACTS + typescript::moduleSymbolSuffix(moduleFile)));
        }

        // what LLVM's optimizer is told of the parameters the same facts find borrowed (TSLANG_ISSUES 270):
        // before MLIR's inliner, which may delete a function the facts are about
        if (enableOpt)
        {
            pm.addPass(mlir::typescript::createBorrowedParamsPass());
        }

        // Under every model, after own's inference: what it decides about a stack object's retains
        // is already settled, and the optimiser has not yet inlined anything
        if (!noStackPromotion)
        {
            mlir::typescript::StackPromotionLimits limits;
            limits.maxObjectBytes = stackPromotionMaxObject;
            limits.maxFrameBytes = stackPromotionMaxFrame;
            limits.report = stackPromotionReport;
            pm.addPass(mlir::typescript::createStackPromotionPass(compileOptions, limits));
        }

        // what a call that throws leaves its frame owing (UnwindReleasePass): after own's inference and stack
        // promotion, so the releases it copies are the ones the code finally makes, and ahead of the
        // inliner, which leaves a function with a landing pad alone (LLVM's inlines it, invokes and all)
        pm.addPass(mlir::typescript::createUnwindReleasePass(compileOptions));

#ifdef ENABLE_OPT_PASSES
        if (enableOpt)
        {
            // optPM runs ahead of own's inference. Not under own: CSE merges two equal allocations
            // (`"a" + b` twice) into one value, which before inference has two owners and after it
            // two releases. Under rc their retains and releases stay paired.
            if (compileOptions.memoryModel != MemoryModelOwn)
            {
                optPM.addPass(mlir::createCSEPass());
            }
            // No MLIR loop-invariant code motion: it moves code out of ops with
            // LoopLikeOpInterface, and the lowering above has already turned every While,
            // DoWhile and For into branches. LLVM's LICM does the work.
            // Not under --di: stripping left every function a subprogram and every call no
            // location, which the LLVM dialect's verifier rejects for a call it could inline
            if (!compileOptions.generateDebugInfo)
            {
                pm.addPass(mlir::createStripDebugInfoPass());
            }
            // what other modules use stays: known in a program build, else anything of a module that is not a program's own
            if (compileOptions.functionsUsedOutside || compileOptions.compiledAsImport ||
                (!compileOptions.generateEntryPoint && !compileOptions.isDLL))
            {
                pm.addPass(mlir::typescript::createKeepFunctionsUsedOutsidePass(compileOptions.functionsUsedOutside));
            }

            pm.addPass(mlir::createInlinerPass());
            pm.addPass(mlir::createSCCPPass());
            pm.addPass(mlir::createSymbolDCEPass());
        }
#endif

#ifdef ENABLE_ASYNC
        // pm.addPass(mlir::createAsyncToAsyncRuntimePass());
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createAsyncRuntimeRefCountingPass());
        if (enableOpt)
        {
            pm.addPass(mlir::createAsyncRuntimeRefCountingOptPass());
        }
#endif
    }

    if (isLoweringToLLVM)
    {
#ifdef ENABLE_ASYNC
        pm.addPass(mlir::createConvertAsyncToLLVMPass());
        // Before GCPass, which rewrites aligned_alloc to GC_malloc_uncollectable and so keeps the corrected
        // signature; before LowerToLLVM, whose memref alloc lowering (AlignedAlloc) looks up
        // aligned_alloc with a pointer-width index and would reject the (i64, i64) declaration as a
        // redefinition.
        if (compileOptions.sizeBits() < 64)
        {
            pm.addPass(mlir::typescript::createAsyncTargetWidthPass(compileOptions.sizeBits()));
        }
#endif
        pm.addPass(mlir::typescript::createLowerToLLVMPass(compileOptions));
#ifdef ENABLE_ASYNC
        // After LowerToLLVM: the index casts it folds are half made by ConvertAsyncToLLVM and half
        // by LowerToLLVM, so this is the first point at which the whole chain exists.
        if (compileOptions.sizeBits() < 64)
        {
            pm.addPass(mlir::typescript::createAsyncIndexCastPass());
        }
#endif
        if (compileOptions.generateDebugInfo)
        {
            if (enableOpt)
            {
                pm.addPass(mlir::typescript::createInlinedLocationPass());
            }

            pm.addPass(mlir::typescript::createDebugStepLocationsPass(compileOptions, enableOpt));
            pm.addPass(mlir::LLVM::createDIScopeForLLVMFuncOpPass());
        }

        if (compileOptions.needsGCRuntime())
        {
            pm.addPass(mlir::typescript::createGCPass(compileOptions));
        }
        else if (compileOptions.isWindows && !compileOptions.isWasm)
        {
            // one allocator for every module on Windows - see TypeScript/ProcessHeap.h
            pm.addPass(mlir::typescript::createProcessHeapPass());
        }
    }

    auto result = 0;
    if (mlir::failed(pm.run(*module)))
    {
        result = 4;
    }

    // A pass can report an error and still succeed - a lowering pattern that cannot cast says so
    // and carries on with a value that is not one - so the run's result alone is not the answer.
    // Without this the error was printed and the module compiled, linked and run anyway.
    if (llvm::any_of(postponedMessages, [](auto &diag) { return diag->getSeverity() == mlir::DiagnosticSeverity::Error; }))
    {
        result = 4;
    }

    // (held for the JIT cache, which may compile the module again: TSLANG 259)
    if (compileOptions.heldPassDiagnostics)
    {
        llvm::raw_string_ostream held(*compileOptions.heldPassDiagnostics);
        SourceMgrDiagnosticHandlerEx sourceMgrHandler(sourceMgr, &context, held);
        printDiagnostics(sourceMgrHandler, postponedMessages, disableWarnings);
        return result;
    }

    SourceMgrDiagnosticHandlerEx sourceMgrHandler(sourceMgr, &context, compileOptions.messageStream());
    printDiagnostics(sourceMgrHandler, postponedMessages, disableWarnings);
    return result;
}

int registerMLIRDialects(mlir::ModuleOp module)
{
    // Register the translation to LLVM IR with the MLIR context.
    mlir::registerBuiltinDialectTranslation(*module->getContext());
    mlir::registerLLVMDialectTranslation(*module->getContext());
    mlir::typescript::registerTypeScriptDialectTranslation(*module->getContext());

#ifdef TSGC_ENABLE
    mlir::typescript::registerTypeScriptGC();
#endif

#ifdef ENABLE_ASYNC
    mlir::typescript::registerAsyncDialectTranslation(*module->getContext());
#endif

    return 0;
}

static std::optional<llvm::OptimizationLevel> mapToLevel(unsigned optLevel, unsigned sizeLevel)
{
    switch (optLevel)
    {
    case 0:
        return llvm::OptimizationLevel::O0;

    case 1:
    case 2:
    case 3:
        // A size level is a pipeline of its own, as clang's -Os and -Oz are: it replaces the
        // speed level rather than being read only beside --opt_level=2. The default level is 3,
        // so `--opt --size_level=2` used to be a plain -O3.
        switch (sizeLevel)
        {
        case 0:
            return optLevel == 1   ? llvm::OptimizationLevel::O1
                   : optLevel == 2 ? llvm::OptimizationLevel::O2
                                   : llvm::OptimizationLevel::O3;

        case 1:
        case 2:
            return llvm::OptimizationLevel::O2;
        }
        break;
    }
    return std::nullopt;
}

// `__tslang_call_release(routine, storage)` calls a release routine by its address (OwnershipRoutineLogic.h), and
// no routine keeps the address of the storage it is given: it reads what is there and gives that up. LLVM cannot
// see it through the indirect call, so the box whose value is given up this way counted as known to the whole
// program from then on - around a loop, before as well. A stored owner's mark or tag of such a box was then read
// again from memory after any call, and a box that is only filled and freed stayed (#2504).
static void applyReleaseHelperFacts(llvm::Module &m)
{
    auto *helper = m.getFunction("__tslang_call_release");
    if (!helper || helper->isDeclaration() || helper->arg_size() != 2 || !helper->getArg(1)->getType()->isPointerTy())
    {
        return;
    }

    helper->removeParamAttr(1, llvm::Attribute::Captures);
    helper->addParamAttr(1, llvm::Attribute::getWithCaptureInfo(m.getContext(), llvm::CaptureInfo::none()));
}

// A C math function has two results: its value, and `errno` when the argument is out of its
// domain. TypeScript has no `errno` (`Math.sqrt(-1)` is NaN and nothing else), so a call of one,
// whether the default library's or a program's own `declare function sqrt(v: number): number`,
// is the LLVM intrinsic, as clang's -fno-math-errno and rustc make it. As a libm call that may
// write `errno` it kept loads from being hoisted over it, counted as a call against inlining the
// function around it, and `sqrt` kept a branch to the library for a negative argument.
// The parameters a function's body only borrows (BorrowedParamsPass), "<arity>:<index> <index>...": no copy of
// the pointer outlives the call, though the body may compare it - captures(address), or a stronger capture
// attribute the parameter already has. The string attribute goes either way.
static void applyBorrowedParams(llvm::Module &m)
{
    for (auto &func : m)
    {
        auto attribute = func.getFnAttribute(BORROWED_PARAMS_ATTR_NAME);
        if (!attribute.isValid())
        {
            continue;
        }

        func.removeFnAttr(BORROWED_PARAMS_ATTR_NAME);

        auto [arityText, indexesText] = attribute.getValueAsString().split(':');
        unsigned arity;
        if (arityText.getAsInteger(10, arity) || arity != func.arg_size())
        {
            continue;
        }

        llvm::SmallVector<llvm::StringRef> words;
        indexesText.split(words, ' ', -1, /*KeepEmpty=*/false);
        for (auto word : words)
        {
            unsigned index;
            if (word.getAsInteger(10, index) || index >= func.arg_size() || !func.getArg(index)->getType()->isPointerTy())
            {
                continue;
            }

            auto captures = llvm::CaptureInfo(llvm::CaptureComponents::Address);
            if (func.hasParamAttribute(index, llvm::Attribute::Captures))
            {
                captures &= func.getParamAttribute(index, llvm::Attribute::Captures).getCaptureInfo();
                func.removeParamAttr(index, llvm::Attribute::Captures);
            }

            func.addParamAttr(index, llvm::Attribute::getWithCaptureInfo(m.getContext(), captures));
        }
    }
}

static void applyNoMathErrno(llvm::Module &m)
{
    llvm::TargetLibraryInfoImpl tlii(llvm::Triple(m.getTargetTriple()));
    llvm::TargetLibraryInfo tli(tlii);

    for (auto &func : m)
    {
        llvm::LibFunc libFunc;
        if (!func.isDeclaration() || func.isIntrinsic() || !tli.getLibFunc(func, libFunc))
        {
            continue;
        }

        auto intrinsic = llvm::Intrinsic::not_intrinsic;
        switch (libFunc)
        {
        case llvm::LibFunc_sqrt: case llvm::LibFunc_sqrtf: intrinsic = llvm::Intrinsic::sqrt; break;
        case llvm::LibFunc_pow: case llvm::LibFunc_powf: intrinsic = llvm::Intrinsic::pow; break;
        case llvm::LibFunc_exp: case llvm::LibFunc_expf: intrinsic = llvm::Intrinsic::exp; break;
        case llvm::LibFunc_exp2: case llvm::LibFunc_exp2f: intrinsic = llvm::Intrinsic::exp2; break;
        case llvm::LibFunc_log: case llvm::LibFunc_logf: intrinsic = llvm::Intrinsic::log; break;
        case llvm::LibFunc_log2: case llvm::LibFunc_log2f: intrinsic = llvm::Intrinsic::log2; break;
        case llvm::LibFunc_log10: case llvm::LibFunc_log10f: intrinsic = llvm::Intrinsic::log10; break;
        case llvm::LibFunc_sin: case llvm::LibFunc_sinf: intrinsic = llvm::Intrinsic::sin; break;
        case llvm::LibFunc_cos: case llvm::LibFunc_cosf: intrinsic = llvm::Intrinsic::cos; break;
        case llvm::LibFunc_floor: case llvm::LibFunc_floorf: intrinsic = llvm::Intrinsic::floor; break;
        case llvm::LibFunc_ceil: case llvm::LibFunc_ceilf: intrinsic = llvm::Intrinsic::ceil; break;
        case llvm::LibFunc_trunc: case llvm::LibFunc_truncf: intrinsic = llvm::Intrinsic::trunc; break;
        case llvm::LibFunc_round: case llvm::LibFunc_roundf: intrinsic = llvm::Intrinsic::round; break;
        case llvm::LibFunc_rint: case llvm::LibFunc_rintf: intrinsic = llvm::Intrinsic::rint; break;
        case llvm::LibFunc_nearbyint: case llvm::LibFunc_nearbyintf: intrinsic = llvm::Intrinsic::nearbyint; break;
        case llvm::LibFunc_fabs: case llvm::LibFunc_fabsf: intrinsic = llvm::Intrinsic::fabs; break;
        default: continue;
        }

        // a use that is not a direct call (the function's address is taken) keeps the function
        llvm::SmallVector<llvm::CallInst *, 8> calls;
        for (auto *user : func.users())
        {
            auto *call = llvm::dyn_cast<llvm::CallInst>(user);
            if (call && call->getCalledOperand() == &func && call->getFunctionType() == func.getFunctionType()
                && !call->isMustTailCall())
            {
                calls.push_back(call);
            }
        }

        if (calls.empty())
        {
            continue;
        }

        auto *intrinsicFunc = llvm::Intrinsic::getOrInsertDeclaration(&m, intrinsic, {func.getReturnType()});
        for (auto *call : calls)
        {
            llvm::SmallVector<llvm::Value *, 2> args(call->args());
            auto *newCall = llvm::CallInst::Create(intrinsicFunc, args, "", call->getIterator());
            newCall->setDebugLoc(call->getDebugLoc());
            newCall->setTailCallKind(call->getTailCallKind());
            newCall->copyFastMathFlags(call);
            newCall->takeName(call);
            call->replaceAllUsesWith(newCall);
            call->eraseFromParent();
        }
    }
}

// An executable: a function no other module can name (not `export`ed, not the
// entry point) is internal, as a `static` C function and a Rust function that is not `pub` are.
// With --opt the inliner then knows every caller: a function with one call left is inlined whatever its
// size and its body dropped, which is how the ray tracer's `shade` and `getNaturalColor` end up
// inside `traceRay`. A library's object, a shared library and JIT modules are loaded beside other
// modules that find functions by name, and stay as they were.
// Without --opt only a function named as one of the C library's is (libcNamesOnly): in a Linux executable a
// program's `function read()` took the place of libc's, which the collector calls before main (#1561). Any other
// stays external there: a library linked to the program may call one it only declares.
static bool isCLibraryName(llvm::StringRef name, const llvm::TargetLibraryInfoImpl &libraryInfo)
{
    llvm::LibFunc libFunc;
    if (libraryInfo.getLibFunc(name, libFunc))
    {
        return true;
    }

    // what the collector and the runtimes call besides the functions LLVM knows
    static const llvm::StringSet<> systemNames = {
        "clock_gettime", "close",  "dl_iterate_phdr", "dlopen",    "dlsym",      "fcntl",       "getcontext", "getpagesize",
        "getpid",        "lseek",  "madvise",         "mmap",      "mprotect",   "munmap",      "sched_yield", "select",
        "sigaction",     "sigaddset", "sigdelset",    "sigemptyset", "sigfillset", "signal",    "sigsuspend", "usleep"};
    return systemNames.contains(name) || name.starts_with("pthread_") || name.starts_with("sem_");
}

// Nor one another module of the program uses, though it has no `export` (functionsUsedOutside, #2628): a class extending
// an imported one has its private methods in its vtable, and calls the constructor of a base that is not exported.
static void internalizeModulePrivateFunctions(llvm::Module &m, bool libcNamesOnly, const llvm::StringSet<> *usedOutside)
{
    llvm::TargetLibraryInfoImpl libraryInfo(m.getTargetTriple());
    for (auto &func : m)
    {
        if (func.isDeclaration() || !func.hasExternalLinkage() || func.hasDLLExportStorageClass()
            || func.getName() == MAIN_ENTRY_NAME || func.getName() == mainFuncName.getValue()
            || func.hasFnAttribute("export") || func.hasFnAttribute(DLL_EXPORT) || func.hasFnAttribute(DLL_NAME)
            || func.hasSection() || (usedOutside && usedOutside->contains(func.getName())) || (libcNamesOnly && !isCLibraryName(func.getName(), libraryInfo)))
        {
            continue;
        }

        func.setLinkage(llvm::GlobalValue::InternalLinkage);
    }
}

// A select whose condition compares a phi of the same block, when the comparison is decided for
// one of the phi's constant values: made a branch again, which jump threading (run next) threads
// for the predecessors that bring those constants. SimplifyCFG turns `if (d < closest) { closest =
// d; index = i; }` into selects before the function computing `d` is inlined; once it is, a path
// on which `d` is Infinity still runs them, and jump threading unfolds a select only over integer
// constants compared with a constant.
struct UnfoldSelectOverPhiPass : llvm::PassInfoMixin<UnfoldSelectOverPhiPass>
{
    static llvm::CmpInst *decidedCompare(llvm::SelectInst *select, const llvm::DataLayout &dl)
    {
        auto *block = select->getParent();
        auto *cmp = llvm::dyn_cast<llvm::CmpInst>(select->getCondition());
        if (!cmp || cmp->getParent() != block || !select->getType()->isSingleValueType())
        {
            return nullptr;
        }

        auto *phi = llvm::dyn_cast<llvm::PHINode>(cmp->getOperand(0));
        auto phiIsLhs = true;
        if (!phi || phi->getParent() != block)
        {
            phi = llvm::dyn_cast<llvm::PHINode>(cmp->getOperand(1));
            phiIsLhs = false;
        }

        if (!phi || phi->getParent() != block)
        {
            return nullptr;
        }

        for (unsigned i = 0, e = phi->getNumIncomingValues(); i != e; ++i)
        {
            auto *constant = llvm::dyn_cast<llvm::Constant>(phi->getIncomingValue(i));
            if (!constant)
            {
                continue;
            }

            auto *other = cmp->getOperand(phiIsLhs ? 1 : 0)->DoPHITranslation(block, phi->getIncomingBlock(i));
            auto *lhs = phiIsLhs ? static_cast<llvm::Value *>(constant) : other;
            auto *rhs = phiIsLhs ? other : static_cast<llvm::Value *>(constant);
            if (auto *folded = llvm::simplifyCmpInst(cmp->getPredicate(), lhs, rhs, {dl}))
            {
                if (llvm::isa<llvm::ConstantInt>(folded))
                {
                    return cmp;
                }
            }
        }

        return nullptr;
    }

    llvm::PreservedAnalyses run(llvm::Function &func, llvm::FunctionAnalysisManager &)
    {
        auto &dl = func.getDataLayout();
        auto changed = false;
        llvm::SmallVector<llvm::SelectInst *, 8> candidates;
        for (auto &block : func)
        {
            for (auto &inst : block)
            {
                auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst);
                if (select && decidedCompare(select, dl))
                {
                    candidates.push_back(select);
                    break;
                }
            }
        }

        for (auto *first : candidates)
        {
            auto *block = first->getParent();
            auto *cmp = llvm::cast<llvm::CmpInst>(first->getCondition());

            // every select on that comparison whose operands are computed before the first one
            llvm::SmallVector<llvm::SelectInst *, 4> selects;
            for (auto it = first->getIterator(), end = block->end(); it != end; ++it)
            {
                auto *select = llvm::dyn_cast<llvm::SelectInst>(&*it);
                if (!select || select->getCondition() != cmp || !select->getType()->isSingleValueType())
                {
                    continue;
                }

                auto before = [&](llvm::Value *value) {
                    auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
                    return !inst || inst->getParent() != block || inst->comesBefore(first);
                };
                if (before(select->getTrueValue()) && before(select->getFalseValue()))
                {
                    selects.push_back(select);
                }
            }

            auto *thenTerminator = llvm::SplitBlockAndInsertIfThen(cmp, first->getIterator(), /*Unreachable=*/false);
            auto *thenBlock = thenTerminator->getParent();
            auto *tail = first->getParent();
            for (auto *select : selects)
            {
                auto *phi = llvm::PHINode::Create(select->getType(), 2, "", tail->begin());
                phi->addIncoming(select->getTrueValue(), thenBlock);
                phi->addIncoming(select->getFalseValue(), block);
                phi->takeName(select);
                select->replaceAllUsesWith(phi);
                select->eraseFromParent();
            }

            changed = true;
        }

        return changed ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
    }
};

// -mm=rc: `const things = scene.things` retains the array and releases it when the local ends.
// The count protects the alias from a release of what it names, and nothing between the two can
// release anything when the function, and every function it calls, stores only into its own
// locals and calls nothing that could: then the retain and the release go. They are the
// out-of-line routines `tsret_<type>(slot)` and `tsrel_<type>(slot)` at this point, before the
// inliner opens them, and the pair is found by its slot: an alloca stored to once, with one retain
// and, on every path after it, one release. The ray tracer's `intersections` paid this pair on
// every ray.
struct RcPairEliminationPass : llvm::PassInfoMixin<RcPairEliminationPass>
{
    struct Info
    {
        bool neutral = true;
        llvm::SmallBitVector written;
    };

    llvm::DenseMap<const llvm::Function *, Info> infos;

    static bool isCountCall(const llvm::Instruction &inst, llvm::StringRef prefix, llvm::StringRef *type = nullptr)
    {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
        auto *callee = call ? call->getCalledFunction() : nullptr;
        if (!callee || !callee->getName().starts_with(prefix) || call->arg_size() != 1)
        {
            return false;
        }

        if (type)
        {
            *type = callee->getName().substr(prefix.size());
        }

        return true;
    }

    // a store through `pointer`: into a local (true), into what a parameter points to (true, and
    // the parameter is marked), anywhere else (false)
    static bool localWrite(const llvm::Value *pointer, Info &info)
    {
        auto *base = llvm::getUnderlyingObject(pointer);
        if (llvm::isa<llvm::AllocaInst>(base))
        {
            return true;
        }

        if (auto *arg = llvm::dyn_cast<llvm::Argument>(base))
        {
            info.written.set(arg->getArgNo());
            return true;
        }

        return false;
    }

    // whether `func` changes no count and no memory but its locals and what its marked parameters
    // point to, leaving out the instructions in `ignored`
    Info scan(const llvm::Function &func, const llvm::SmallPtrSetImpl<const llvm::Instruction *> &ignored)
    {
        Info info;
        info.written.resize(func.arg_size());
        for (auto &inst : llvm::instructions(func))
        {
            if (ignored.contains(&inst))
            {
                continue;
            }

            if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst))
            {
                if (store->isVolatile() || !localWrite(store->getPointerOperand(), info))
                {
                    info.neutral = false;
                }
            }
            else if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
            {
                auto *callee = call->getCalledFunction();
                if (!callee || call->isInlineAsm())
                {
                    info.neutral = false;
                }
                else if (auto *transfer = llvm::dyn_cast<llvm::MemIntrinsic>(call))
                {
                    if (transfer->isVolatile() || !localWrite(transfer->getRawDest(), info))
                    {
                        info.neutral = false;
                    }
                }
                else if (callee->isDeclaration())
                {
                    if (!callee->onlyReadsMemory() && !(callee->isIntrinsic() && !call->mayWriteToMemory()))
                    {
                        info.neutral = false;
                    }
                }
                else
                {
                    auto found = infos.find(callee);
                    if (found == infos.end() || !found->second.neutral || callee->isVarArg()
                        || callee->arg_size() != call->arg_size())
                    {
                        info.neutral = false;
                    }
                    else
                    {
                        for (auto index : found->second.written.set_bits())
                        {
                            if (!localWrite(call->getArgOperand(index), info))
                            {
                                info.neutral = false;
                            }
                        }
                    }
                }
            }
            else if (llvm::isa<llvm::InvokeInst, llvm::CallBrInst, llvm::ResumeInst, llvm::LandingPadInst,
                               llvm::CatchSwitchInst, llvm::CleanupPadInst, llvm::CatchPadInst>(&inst)
                     || inst.mayWriteToMemory())
            {
                info.neutral = false;
            }

            if (!info.neutral)
            {
                break;
            }
        }

        return info;
    }

    // the retain and the releases of `slot`, when they pair on every path
    static bool pairedCalls(llvm::AllocaInst *slot, llvm::SmallVectorImpl<llvm::Instruction *> &calls)
    {
        llvm::StoreInst *theStore = nullptr;
        llvm::StringRef type;
        auto retains = 0;
        for (auto *user : slot->users())
        {
            auto *inst = llvm::dyn_cast<llvm::Instruction>(user);
            llvm::StringRef callType;
            if (auto *store = llvm::dyn_cast_or_null<llvm::StoreInst>(inst))
            {
                if (theStore || store->getPointerOperand() != slot || store->getValueOperand() == slot)
                {
                    return false;
                }

                theStore = store;
            }
            else if (inst && (isCountCall(*inst, "tsret_", &callType) || isCountCall(*inst, "tsrel_", &callType)))
            {
                if (!type.empty() && type != callType)
                {
                    return false;
                }

                type = callType;
                retains += isCountCall(*inst, "tsret_") ? 1 : 0;
                calls.push_back(inst);
            }
            else if (!llvm::isa_and_nonnull<llvm::LoadInst>(inst))
            {
                return false;
            }
        }

        if (!theStore || retains != 1 || calls.size() < 2)
        {
            return false;
        }

        // per block: whether the reference is held on entry; every predecessor has to agree
        auto *func = slot->getFunction();
        llvm::DenseMap<const llvm::BasicBlock *, bool> heldAt;
        llvm::SmallVector<const llvm::BasicBlock *, 16> worklist;
        heldAt[&func->getEntryBlock()] = false;
        worklist.push_back(&func->getEntryBlock());
        while (!worklist.empty())
        {
            auto *block = worklist.pop_back_val();
            auto held = heldAt[block];
            for (auto &inst : *block)
            {
                if (&inst == theStore)
                {
                    if (held)
                    {
                        return false;
                    }
                }
                else if (llvm::is_contained(calls, &inst))
                {
                    auto retain = isCountCall(inst, "tsret_");
                    if (retain == held)
                    {
                        return false;
                    }

                    held = retain;
                }
                else if (llvm::isa<llvm::ReturnInst>(inst) && held)
                {
                    return false;
                }
            }

            for (auto *successor : llvm::successors(block))
            {
                auto inserted = heldAt.try_emplace(successor, held);
                if (inserted.second)
                {
                    worklist.push_back(successor);
                }
                else if (inserted.first->second != held)
                {
                    return false;
                }
            }
        }

        return true;
    }

    llvm::PreservedAnalyses run(llvm::Module &m, llvm::ModuleAnalysisManager &)
    {
        auto erased = false;
        for (auto changed = true; changed;)
        {
            changed = false;

            // from "every function is neutral" down to what holds
            infos.clear();
            llvm::SmallPtrSet<const llvm::Instruction *, 1> none;
            for (auto &func : m)
            {
                if (!func.isDeclaration())
                {
                    infos[&func].written.resize(func.arg_size());
                }
            }

            for (auto settled = false; !settled;)
            {
                settled = true;
                for (auto &func : m)
                {
                    if (func.isDeclaration())
                    {
                        continue;
                    }

                    auto &known = infos[&func];
                    auto info = known.neutral ? scan(func, none) : known;
                    if (info.neutral != known.neutral || info.written != known.written)
                    {
                        known = info;
                        settled = false;
                    }
                }
            }

            for (auto &func : m)
            {
                if (func.isDeclaration())
                {
                    continue;
                }

                llvm::SmallVector<llvm::Instruction *, 8> calls;
                for (auto &inst : func.getEntryBlock())
                {
                    if (auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst))
                    {
                        llvm::SmallVector<llvm::Instruction *, 4> slotCalls;
                        if (pairedCalls(slot, slotCalls))
                        {
                            calls.append(slotCalls.begin(), slotCalls.end());
                        }
                    }
                }

                if (calls.empty())
                {
                    continue;
                }

                llvm::SmallPtrSet<const llvm::Instruction *, 8> ignored(calls.begin(), calls.end());
                if (!scan(func, ignored).neutral)
                {
                    continue;
                }

                for (auto *call : calls)
                {
                    call->eraseFromParent();
                }

                changed = erased = true;
            }
        }

        return erased ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
    }
};

// -mm=rc: `text.charCodeAt(i)` holds a reference of `text`, a string read from a variable that others may write, while the
// library's function runs (#2454): `tsretv_<type>(value)` before the call, `tsrelv_<type>(value)` after it. Where nothing
// between the two calls anything that lets go of a reference, what holds the string holds it all the while.
//
// Only of a value read from memory that is no local: a new string, held by nobody, has a count of 0, and the pair is what
// frees it.
//
// And of a parameter, which the caller holds while the function runs: a method that gives back `this` counts it for
// its caller, and in a chain - `a.add(1).add(2).add(-1)`, each `add` already inlined here by MLIR - that was a count up
// and a count down of `a` for every call (#2567). The value retained and the value released are the same one when
// they are read from locals written in one place, which is how a value travels before mem2reg: `valueOf`.
struct RcReadPairPass : llvm::PassInfoMixin<RcReadPairPass>
{
    using Region = llvm::SmallPtrSet<const llvm::BasicBlock *, 4>;

    // What a load reads, where it is of a local with one store. A value made in a loop is another one on each pass,
    // and a local may still have the one of the pass before, so a local is read through only where it is known to
    // have this pass's value: what was stored is made once for a call of the function (a parameter, a value of its
    // first block), or the store is in the load's block, before it, and that block is one of `region` - the blocks
    // from the retain to the release, which run once each, one after the other.
    static const llvm::Value *valueOf(const llvm::Value *value, const Region &region)
    {
        for (auto depth = 0; depth < 16; depth++)
        {
            auto *load = llvm::dyn_cast<llvm::LoadInst>(value);
            auto *slot = load ? llvm::dyn_cast<llvm::AllocaInst>(load->getPointerOperand()) : nullptr;
            if (!slot || load->isVolatile())
            {
                break;
            }

            const llvm::StoreInst *written = nullptr;
            for (auto *user : slot->users())
            {
                if (llvm::isa<llvm::LoadInst>(user))
                {
                    continue;
                }

                auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
                if (!store || written || store->getPointerOperand() != slot || store->getValueOperand() == slot || store->isVolatile())
                {
                    return value;
                }

                written = store;
            }

            if (!written)
            {
                break;
            }

            auto thisPass = written->getParent() == load->getParent() && written->comesBefore(load) && region.contains(load->getParent());
            auto *stored = valueOf(written->getValueOperand(), region);
            auto *made = llvm::dyn_cast<llvm::Instruction>(stored);
            if (!madeOnce(stored) && !(thisPass && made && region.contains(made->getParent())))
            {
                break;
            }

            value = written->getValueOperand();
        }

        return value;
    }

    static bool madeOnce(const llvm::Value *value)
    {
        auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
        return llvm::isa<llvm::Argument>(value) || (inst && inst->getParent() == &inst->getFunction()->getEntryBlock());
    }

    // read from memory that is no local
    static bool isReadFromMemory(const llvm::Value *value)
    {
        auto *load = llvm::dyn_cast<llvm::LoadInst>(value);
        return load && !llvm::isa<llvm::AllocaInst>(llvm::getUnderlyingObject(load->getPointerOperand()));
    }

    // a parameter, or what was read from memory that is no local: something else held it when it was retained (it
    // would be freed memory otherwise), and holds it still where nothing since has let go of a reference
    static bool isHeldElsewhere(const llvm::Value *value)
    {
        return llvm::isa<llvm::Argument>(value) || isReadFromMemory(value);
    }

    // the release of what `retain` took, on the one way there is to it; null when something on it may release
    static llvm::Instruction *releaseOf(llvm::CallInst *retain, llvm::StringRef type)
    {
        Region region;
        region.insert(retain->getParent());
        auto *retained = valueOf(retain->getArgOperand(0), region);
        if (!isHeldElsewhere(retained))
        {
            return nullptr;
        }

        auto *inst = retain->getNextNode();
        while (inst)
        {
            llvm::StringRef other;
            auto *call = llvm::dyn_cast<llvm::CallInst>(inst);
            if (RcPairEliminationPass::isCountCall(*inst, "tsrelv_", &other))
            {
                return other == type && valueOf(call->getArgOperand(0), region) == retained ? inst : nullptr;
            }

            if (auto *branch = llvm::dyn_cast<llvm::BranchInst>(inst))
            {
                auto *next = branch->getParent()->getUniqueSuccessor();
                if (!next || next->getUniquePredecessor() != branch->getParent())
                {
                    return nullptr;
                }

                region.insert(next);
                inst = &next->front();
                continue;
            }

            if (inst->isTerminator()
                || (call && !call->onlyReadsMemory() && !RcPairEliminationPass::isCountCall(*inst, "tsretv_")))
            {
                return nullptr;
            }

            inst = inst->getNextNode();
        }

        return nullptr;
    }

    llvm::PreservedAnalyses run(llvm::Function &func, llvm::FunctionAnalysisManager &)
    {
        auto erased = false;
        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto &inst : llvm::make_early_inc_range(llvm::instructions(func)))
            {
                llvm::StringRef type;
                if (!RcPairEliminationPass::isCountCall(inst, "tsretv_", &type))
                {
                    continue;
                }

                if (auto *release = releaseOf(llvm::cast<llvm::CallInst>(&inst), type))
                {
                    release->eraseFromParent();
                    inst.eraseFromParent();
                    changed = erased = true;
                    // (the release may be the instruction the walk goes on with)
                    break;
                }
            }
        }

        // The variable of `for (const p of ps)` over an array of objects (#2549): the element is stored in the
        // variable's slot, the slot retained (`__tslang_retain_block_slot(slot)`), and released where the body ends
        // (`tsrel_<type>(slot)`). The array holds the element all the while where nothing between calls anything
        // that may let go of a reference: the pair is two counts for each element, and goes. Only where the slot
        // has no other retain or release (a `break`'s, an unwinding's), which would then release what was not
        // retained.
        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto &inst : llvm::make_early_inc_range(llvm::instructions(func)))
            {
                auto *retain = llvm::dyn_cast<llvm::CallInst>(&inst);
                auto *callee = retain ? retain->getCalledFunction() : nullptr;
                if (!callee || callee->getName() != "__tslang_retain_block_slot" || retain->arg_size() != 1)
                {
                    continue;
                }

                auto *slot = llvm::dyn_cast<llvm::AllocaInst>(retain->getArgOperand(0));
                auto *stored = llvm::dyn_cast_or_null<llvm::StoreInst>(retain->getPrevNode());
                if (!slot || !stored || stored->getPointerOperand() != slot || !isReadFromMemory(stored->getValueOperand()))
                {
                    continue;
                }

                if (auto *release = slotReleaseOf(retain, slot))
                {
                    release->eraseFromParent();
                    retain->eraseFromParent();
                    changed = erased = true;
                    break;
                }
            }
        }

        return erased ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
    }

    // the one release of the slot `retain` retained, on the one way there is to it; null when something on that way
    // may release or writes the slot, or when the slot is retained or released anywhere else
    static llvm::Instruction *slotReleaseOf(llvm::CallInst *retain, llvm::AllocaInst *slot)
    {
        llvm::Instruction *release = nullptr;
        for (auto *inst = retain->getNextNode(); inst && !release;)
        {
            auto *call = llvm::dyn_cast<llvm::CallInst>(inst);
            if (RcPairEliminationPass::isCountCall(*inst, "tsrel_"))
            {
                if (call->getArgOperand(0) != slot)
                {
                    return nullptr;
                }

                release = inst;
                break;
            }

            if (auto *branch = llvm::dyn_cast<llvm::BranchInst>(inst))
            {
                auto *next = branch->getParent()->getUniqueSuccessor();
                if (!next || next->getUniquePredecessor() != branch->getParent())
                {
                    return nullptr;
                }

                inst = &next->front();
                continue;
            }

            auto *store = llvm::dyn_cast<llvm::StoreInst>(inst);
            if (inst->isTerminator() || (call && !call->onlyReadsMemory()) || (store && store->getPointerOperand() == slot))
            {
                return nullptr;
            }

            inst = inst->getNextNode();
        }

        if (!release)
        {
            return nullptr;
        }

        for (auto *user : slot->users())
        {
            auto *load = llvm::dyn_cast<llvm::LoadInst>(user);
            auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
            if (user != retain && user != release && !load && !(store && store->getPointerOperand() == slot))
            {
                return nullptr;
            }
        }

        return release;
    }
};

// wasm: a load or a store whose address is a function (at any constant offset) is on a path that never runs.
// SpeculativeDirectCallPass tests a function value against every function of its type, and inlines each
// one under its test; in a test the program never passes - IntIter's loop asking "is it foo3's `next`?" -
// what the inlined body reads through its `this` is, once the optimizer knows the pointer is the function,
// a read of the function's own address. Natively that is a read of code nobody makes; on wasm, where code is
// not in the linear memory, it is a relocation no linker resolves (wasm-ld: "invalid data relocation"). Such
// an access is undefined anyway: a load gives poison, and a store is dropped.
struct WasmFunctionDataAccessPass : llvm::PassInfoMixin<WasmFunctionDataAccessPass>
{
    static bool isFunctionAddress(llvm::Value *pointer)
    {
        return llvm::isa<llvm::Function>(llvm::getUnderlyingObject(pointer));
    }

    llvm::PreservedAnalyses run(llvm::Function &func, llvm::FunctionAnalysisManager &)
    {
        llvm::SmallVector<llvm::Instruction *, 4> accesses;
        for (auto &inst : llvm::instructions(func))
        {
            if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst); load && isFunctionAddress(load->getPointerOperand()))
            {
                accesses.push_back(load);
            }
            else if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst); store && isFunctionAddress(store->getPointerOperand()))
            {
                accesses.push_back(store);
            }
        }

        for (auto *access : accesses)
        {
            if (!access->getType()->isVoidTy())
            {
                access->replaceAllUsesWith(llvm::PoisonValue::get(access->getType()));
            }

            access->eraseFromParent();
        }

        return accesses.empty() ? llvm::PreservedAnalyses::all() : llvm::PreservedAnalyses::none();
    }
};

// A call through a function value (an interface's method, a callback) whose type only a few
// functions of the module have, among those whose address is taken: the call tests the pointer
// against each and calls it directly, and the call through the pointer is left for anything else.
// The direct calls are what the inliner and every pass after it can see through; a ray tracer's
// `thing.intersect(ray)` becomes "a sphere? a plane?" with both bodies in the loop, as a `switch`
// over the kind of thing would be. Nothing is assumed about who else may supply a pointer.
//
// A method of a `@final` interface is the exception: the compiler has refused everything but a
// class of this module as its implementer, and marked the read of the method and every vtable
// made for the interface (FINAL_INTERFACE_IR_PREFIX). There the functions tried are exactly those
// in the method's slot of those vtables, and the last of them is called without a test: no call
// through the pointer is left.
struct SpeculativeDirectCallPass : llvm::PassInfoMixin<SpeculativeDirectCallPass>
{
    static constexpr unsigned MaxTargets = 4;

    // `r = f(r, x)` that carries a text: how many functions that build one are tried there. The text is made longer in
    // place only with the function inlined (CarriedTextPass, GrownTextPass); called through the pointer it copies the
    // text at each step, and `parts.reduce(f, "")` took time that grew with the square of its length (#2689). A test of
    // a pointer is nothing beside a new text.
    static constexpr unsigned MaxTextTargets = 16;
    static constexpr unsigned MaxTextInstructions = 400;

    // an adapter of a function value (`f` given for `(s, x, index, array) => string`, MLIRGenCast.cpp): it calls the
    // function it holds and gives what that gives
    static bool isValueAdapter(const llvm::Function &func)
    {
        return func.getName().starts_with(".value_adapter.") && func.getReturnType()->isPointerTy();
    }

    // a function that gives a pointer and copies characters: `(s, x) => s + x`, or the adapter that calls it (given for
    // `(s, x, index, array) => string`)
    static bool buildsText(llvm::Function &func, unsigned depth = 0)
    {
        return func.getReturnType()->isPointerTy() && func.getInstructionCount() <= MaxTextInstructions
               && llvm::any_of(llvm::instructions(func), [depth](llvm::Instruction &inst) {
                      auto *call = llvm::dyn_cast<llvm::CallBase>(&inst);
                      auto *callee = call ? call->getCalledFunction() : nullptr;
                      return call && (ts::textCopyOf(call) || (call->isIndirectCall() && isValueAdapter(*call->getFunction())) || (callee && callee->getName() == "__tslang_copy")
                                      || (callee && depth < 2 && !callee->isDeclaration() && buildsText(*callee, depth + 1)));
                  });
    }

    // Is what the call gives stored where one of its arguments was read (the values are in allocas until SROA)?
    static bool carriesItsResult(llvm::CallInst &call)
    {
        if (!call.getType()->isPointerTy())
        {
            return false;
        }

        // (one in an adapter, called where the text is carried)
        if (isValueAdapter(*call.getFunction()))
        {
            return true;
        }

        llvm::SmallPtrSet<llvm::Value *, 4> slots;
        for (auto &argument : call.args())
        {
            auto *load = llvm::dyn_cast<llvm::LoadInst>(argument);
            if (load && load->getType()->isPointerTy() && llvm::isa<llvm::AllocaInst>(load->getPointerOperand()))
            {
                slots.insert(load->getPointerOperand());
            }
        }

        // (through the phi of a closure's call and a plain function's)
        llvm::SmallVector<llvm::Value *, 4> work{&call};
        llvm::SmallPtrSet<llvm::Value *, 4> seen{&call};
        while (!slots.empty() && !work.empty())
        {
            for (auto *user : work.pop_back_val()->users())
            {
                if (auto *store = llvm::dyn_cast<llvm::StoreInst>(user); store && slots.contains(store->getPointerOperand()))
                {
                    return true;
                }

                if (llvm::isa<llvm::PHINode>(user) && seen.insert(user).second)
                {
                    work.push_back(user);
                }
            }
        }

        return false;
    }

    // the vtables of each @final interface, from the globals that name them
    static llvm::StringMap<llvm::SmallVector<llvm::GlobalVariable *, 4>> finalInterfaceVTables(llvm::Module &m)
    {
        llvm::StringMap<llvm::SmallVector<llvm::GlobalVariable *, 4>> vtablesOf;
        for (auto &global : m.globals())
        {
            auto name = global.getName();
            if (!name.consume_front(FINAL_INTERFACE_IR_PREFIX))
            {
                continue;
            }

            auto interfaceName = name.split(':').first;
            auto *vtable = global.hasInitializer()
                               ? llvm::dyn_cast<llvm::GlobalVariable>(global.getInitializer()->stripPointerCasts())
                               : nullptr;
            // a null entry: the interface has a vtable that cannot be read here
            vtablesOf[interfaceName].push_back(vtable);
        }

        return vtablesOf;
    }

    // The functions a call of a @final interface's method can reach, when `callee` is such a read
    // and every vtable of the interface holds a function of the call's type in the slot.
    static bool finalInterfaceTargets(llvm::CallBase &call,
                                      const llvm::StringMap<llvm::SmallVector<llvm::GlobalVariable *, 4>> &vtablesOf,
                                      llvm::SmallVectorImpl<llvm::Function *> &targets)
    {
        // the method is called out of the {method, this} pair it was bound into
        auto *callee = call.getCalledOperand();
        if (auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(callee))
        {
            callee = llvm::FindInsertedValue(extract->getAggregateOperand(), extract->getIndices());
        }

        auto *load = llvm::dyn_cast_or_null<llvm::LoadInst>(callee);
        auto *gep = load ? llvm::dyn_cast<llvm::GetElementPtrInst>(load->getPointerOperand()) : nullptr;
        auto *slotType = gep ? llvm::dyn_cast<llvm::StructType>(gep->getSourceElementType()) : nullptr;
        if (!slotType || !slotType->hasName() || !slotType->getName().starts_with(FINAL_INTERFACE_IR_PREFIX)
            || gep->getNumIndices() != 1)
        {
            return false;
        }

        auto *slot = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
        auto found = vtablesOf.find(slotType->getName().drop_front(llvm::StringRef(FINAL_INTERFACE_IR_PREFIX).size()));
        if (!slot || found == vtablesOf.end())
        {
            return false;
        }

        for (auto *vtable : found->second)
        {
            // a vtable filled when the program starts has no initializer to read
            if (!vtable || !vtable->hasDefinitiveInitializer())
            {
                return false;
            }

            auto *element = vtable->getInitializer()->getAggregateElement((unsigned)slot->getZExtValue());
            auto *target = element ? llvm::dyn_cast<llvm::Function>(element->stripPointerCasts()) : nullptr;
            if (!target || target->getFunctionType() != call.getFunctionType()
                || target->getCallingConv() != call.getCallingConv() || !llvm::isLegalToPromote(call, target))
            {
                return false;
            }

            if (!llvm::is_contained(targets, target))
            {
                targets.push_back(target);
            }
        }

        return !targets.empty() && targets.size() <= MaxTargets;
    }

    llvm::PreservedAnalyses run(llvm::Module &m, llvm::ModuleAnalysisManager &)
    {
        llvm::DenseMap<llvm::FunctionType *, llvm::SmallVector<llvm::Function *, 4>> targetsOf;
        for (auto &func : m)
        {
            // not the runtime's own routines (a type's release, its descriptor's callbacks), whose
            // addresses are taken too and whose types can be a callback's; nor the `any` run time's
            // helpers (`.any_call_*` adapters, `.any_keys_*` tables), reached only through a value of
            // type any: an adapter `(box, args) => any` has the type of every method with one
            // parameter, and a test against it before such a call (with its body inlined) never passes
            auto name = func.getName();
            if (name.starts_with("tsrel") || name.starts_with("tsret") || name.starts_with("__ts") || name.starts_with("ts_")
                || name.starts_with(".any_"))
            {
                continue;
            }

            if (!func.isDeclaration() && !func.isVarArg() && func.hasAddressTaken()
                && !func.hasFnAttribute(llvm::Attribute::NoInline) && !func.hasFnAttribute(llvm::Attribute::OptimizeNone))
            {
                targetsOf[func.getFunctionType()].push_back(&func);
            }
        }

        // the larger function first: a stub (an interface's method for a null object, an empty
        // callback) is the one least often called
        for (auto &entry : targetsOf)
        {
            llvm::stable_sort(entry.second, [](llvm::Function *a, llvm::Function *b) {
                return a->getInstructionCount() > b->getInstructionCount();
            });
        }

        llvm::SmallVector<llvm::CallInst *, 32> calls;
        for (auto &func : m)
        {
            if (func.hasFnAttribute(llvm::Attribute::OptimizeNone))
            {
                continue;
            }

            for (auto &inst : llvm::instructions(func))
            {
                auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
                if (call && call->isIndirectCall() && !call->isMustTailCall() && !call->isInlineAsm())
                {
                    calls.push_back(call);
                }
            }
        }

        auto vtablesOf = finalInterfaceVTables(m);

        // who calls whom by name, the calls this pass adds among them: a guess is not taken when it would close a circle
        llvm::DenseMap<llvm::Function *, llvm::SmallPtrSet<llvm::Function *, 8>> calleesOf;
        for (auto &func : m)
        {
            for (auto &inst : llvm::instructions(func))
            {
                auto *direct = llvm::dyn_cast<llvm::CallBase>(&inst);
                auto *callee = direct ? direct->getCalledFunction() : nullptr;
                if (callee && !callee->isDeclaration())
                {
                    calleesOf[&func].insert(callee);
                }
            }
        }

        auto reaches = [&](llvm::Function *from, llvm::Function *to) {
            llvm::SmallPtrSet<llvm::Function *, 32> seen;
            llvm::SmallVector<llvm::Function *, 32> work{from};
            while (!work.empty())
            {
                auto *func = work.pop_back_val();
                if (func == to)
                {
                    return true;
                }

                if (!seen.insert(func).second)
                {
                    continue;
                }

                auto found = calleesOf.find(func);
                if (found != calleesOf.end())
                {
                    work.append(found->second.begin(), found->second.end());
                }
            }

            return false;
        };

        auto changed = false;
        llvm::DenseMap<llvm::Function *, bool> textBuilders;
        for (auto *call : calls)
        {
            llvm::SmallVector<llvm::Function *, 4> finalTargets;
            if (!vtablesOf.empty() && finalInterfaceTargets(*call, vtablesOf, finalTargets))
            {
                // the larger function first, as below; the last one, the least likely, is what is
                // left when the pointer is none of the others
                llvm::stable_sort(finalTargets, [](llvm::Function *a, llvm::Function *b) {
                    return a->getInstructionCount() > b->getInstructionCount();
                });

                llvm::CallBase *indirect = call;
                for (auto *target : llvm::ArrayRef(finalTargets).drop_back())
                {
                    llvm::promoteCallWithIfThenElse(*indirect, target);
                }

                llvm::promoteCall(*indirect, finalTargets.back());
                changed = true;
                continue;
            }

            auto found = targetsOf.find(call->getFunctionType());
            if (found == targetsOf.end())
            {
                continue;
            }

            auto targets = found->second;
            auto carriesText = carriesItsResult(*call);
            auto isTextBuilder = [&](llvm::Function *target) {
                auto [known, isNew] = textBuilders.try_emplace(target, false);
                if (isNew)
                {
                    known->second = buildsText(*target);
                }

                return known->second;
            };
            if (targets.size() > MaxTargets)
            {
                if (!carriesText)
                {
                    continue;
                }

                llvm::erase_if(targets, [&](llvm::Function *target) { return !isTextBuilder(target); });
                if (targets.empty() || targets.size() > MaxTextTargets)
                {
                    continue;
                }
            }

            llvm::CallBase *indirect = call;
            for (auto *target : targets)
            {
                if (target->getCallingConv() != indirect->getCallingConv() || !llvm::isLegalToPromote(*indirect, target))
                {
                    continue;
                }

                // not the function the call is in, nor one that calls it, itself or through others: a direct call
                // that closes such a circle makes the functions on it recursive, and a recursive function is inlined
                // nowhere - `(x) => f(g(x))` guessed to be its own `f` and `g` stayed a call in the loop that ran it,
                // with what it captures read each time (#2594). The call through the pointer still reaches it.
                auto *caller = indirect->getFunction();
                if (target == caller || reaches(target, caller))
                {
                    continue;
                }

                calleesOf[caller].insert(target);

                // the direct call goes into the "then" block; what is returned is it, and the
                // call through the pointer stays in the "else" block for the next target
                auto &direct = llvm::promoteCallWithIfThenElse(*indirect, target);
                changed = true;

                // (several bodies in one loop are more than the inliner takes by itself)
                if (carriesText && isTextBuilder(target))
                {
                    direct.addFnAttr(llvm::Attribute::AlwaysInline);
                }
            }
        }

        return changed ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
    }
};

// --size_level: the pipeline's level alone decides little - the inliner's thresholds, the
// vectorizer, the unroller and the backend all ask the function whether it is optimized for
// size. clang marks every function `optsize` under -Os and `optsize minsize` under -Oz.
// LLVM 23 has no Os/Oz pipeline levels any more: a size level runs the O2 pipeline (see
// mapToLevel) and these attributes alone make it a size pipeline, as clang does.
static void applySizeAttributes(llvm::Module &m, unsigned sizeLevel)
{
    auto minSize = sizeLevel >= 2;
    if (sizeLevel == 0)
    {
        return;
    }

    for (auto &func : m)
    {
        // `optnone` and the size attributes exclude each other (the verifier rejects the pair)
        if (func.isDeclaration() || func.hasFnAttribute(llvm::Attribute::OptimizeNone))
        {
            continue;
        }

        func.addFnAttr(llvm::Attribute::OptimizeForSize);
        if (minSize)
        {
            func.addFnAttr(llvm::Attribute::MinSize);
        }
    }
}

// --fast-math: relax IEEE-754 strictness the same way clang's
// -funsafe-math-optimizations does, but deliberately WITHOUT nnan/ninf
// (finite-math-only). In TypeScript NaN and Infinity are first-class values
// produced in ordinary control flow (Number('abc'), parseFloat failures,
// overflow), and the default lib's isNaN/isFinite are `x !== x`-style checks
// that nnan would constant-fold away. reassoc+nsz is what actually licenses
// FP-reduction vectorization; arcp/contract/afn add reciprocal, FMA
// contraction, and approximate libm calls.
static void applyFastMathFlags(llvm::Module &m)
{
    for (auto &func : m)
    {
        if (func.isDeclaration())
        {
            continue;
        }

        // a number's digits are found by exact arithmetic: a division that rounds as reading the text does, a product
        // kept as a sum of two doubles (ConvertLogic.h). Reordered or contracted it gives other digits
        if (func.getName().starts_with("__ts_number_to_string"))
        {
            continue;
        }

        // backend (SelectionDAG/GlobalISel) counterparts of the IR flags
        func.addFnAttr("unsafe-fp-math", "true");
        func.addFnAttr("no-signed-zeros-fp-math", "true");
        func.addFnAttr("approx-func-fp-math", "true");

        for (auto &inst : llvm::instructions(func))
        {
            if (llvm::isa<llvm::FPMathOperator>(&inst))
            {
                auto fmf = inst.getFastMathFlags();
                fmf.setAllowReassoc();
                fmf.setNoSignedZeros();
                fmf.setAllowReciprocal();
                fmf.setAllowContract();
                fmf.setApproxFunc();
                inst.setFastMathFlags(fmf);
            }
        }
    }
}

std::function<llvm::Error(llvm::Module *)> makeCustomPassesWithOptimizingTransformer(
    std::optional<unsigned> mbOptLevel, std::optional<unsigned> mbSizeLevel, llvm::TargetMachine *targetMachine, CompileOptions &compileOptions)
{
    return [mbOptLevel, mbSizeLevel, targetMachine, compileOptions](llvm::Module *m) -> llvm::Error
    {
        std::optional<llvm::OptimizationLevel> ol = mapToLevel(mbOptLevel.value(), mbSizeLevel.value());
        if (!ol)
        {
            return llvm::make_error<llvm::StringError>(
                llvm::formatv("invalid optimization/size level {0}/{1}", mbOptLevel.value(), mbSizeLevel.value()).str(),
                llvm::inconvertibleErrorCode());
        }

        if (compileOptions.enableFastMath)
        {
            applyFastMathFlags(*m);
        }

        applyNoMathErrno(*m);
        applyBorrowedParams(*m);
        applyReleaseHelperFacts(*m);

        if (compileOptions.isExecutable)
        {
            // a module others import, and which functions they use is not known: none but the C library's
            auto *usedOutside = compileOptions.functionsUsedOutside.get();
            auto usesUnknown = !usedOutside && (compileOptions.compiledAsImport || compileOptions.importCycle);
            internalizeModulePrivateFunctions(*m, /*libcNamesOnly=*/*ol == llvm::OptimizationLevel::O0 || usesUnknown,
                                              usedOutside);
        }

        if (*ol != llvm::OptimizationLevel::O0)
        {
            applySizeAttributes(*m, mbSizeLevel.value());
        }

        // Without a TargetMachine the -O2/-O3 cost model has no target information: no vector
        // registers are known, so LoopVectorize/SLP never consider vectorization profitable.
        // A caller that generates the code hands in the machine it generates it with, so the
        // cost model and the code generator agree on the CPU - the JIT's is the host's, which
        // -mcpu/-mattr (empty unless given) do not name. Only a caller with no machine of its
        // own (--emit=llvm, --emit=bc) gets one built here from the module triple and
        // -mcpu/-mattr.
        std::unique_ptr<llvm::TargetMachine> ownedTargetMachine;
        auto *effectiveTargetMachine = targetMachine;
        if (!effectiveTargetMachine)
        {
            std::string lookupError;
            if (auto *target = llvm::TargetRegistry::lookupTarget(m->getTargetTriple(), lookupError))
            {
                ownedTargetMachine.reset(target->createTargetMachine(
                    m->getTargetTriple(), llvm::codegen::getCPUStr(), llvm::codegen::getFeaturesStr(),
                    llvm::TargetOptions(), std::nullopt));
                effectiveTargetMachine = ownedTargetMachine.get();
            }
        }

        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;

        // The inliner's threshold at the highest speed level is the one LLVM keeps for functions
        // with an inline hint (325, what clang gives every C++ function defined in its class), not
        // the plain 250: a TypeScript program is small methods and functions over small values.
        // The ray tracer's `intersections` (cost 285; its Rust twin 245 against rustc's 275) was
        // left as a call in each ray's loop, with every live number spilled around it.
        llvm::PipelineTuningOptions pto;
        if (*ol == llvm::OptimizationLevel::O3)
        {
            pto.InlinerThreshold = 325;
        }

        llvm::PassBuilder pb(effectiveTargetMachine, pto);
        // Jump threading before the pipeline's first SimplifyCFG. `let d = 0; if (..) d = ..;
        // return d === 0 ? Infinity : d` reaches that pass as a phi of constants and a test of it;
        // SimplifyCFG makes the test a select, and jump threading later unfolds a select only over
        // integer constants, so a path that knew its answer still ran the select and what the
        // caller does with the result. Threaded first, such a path goes straight to its result
        // (the ray tracer's misses to the loop's next thing). SROA first: the values are in
        // allocas until then.
        auto refCounted = compileOptions.isRefCounted();
        auto blockHeaderBytes = static_cast<unsigned>(CompileOptions::heapBlockHeaderBytes);
        auto aliasTags = compileOptions.aliasTags;
        pb.registerPipelineStartEPCallback([refCounted, blockHeaderBytes, aliasTags](llvm::ModulePassManager &pm, llvm::OptimizationLevel level) {
            if (level != llvm::OptimizationLevel::O2 && level != llvm::OptimizationLevel::O3)
            {
                return;
            }

            if (level == llvm::OptimizationLevel::O3)
            {
                pm.addPass(SpeculativeDirectCallPass());
            }

            pm.addPass(ts::StringReadsPass());
            if (refCounted)
            {
                pm.addPass(llvm::createModuleToFunctionPassAdaptor(RcReadPairPass()));
                pm.addPass(RcPairEliminationPass());
            }

            llvm::FunctionPassManager fpm;
            fpm.addPass(ts::CharCodeAtPass(blockHeaderBytes, aliasTags));
            fpm.addPass(ts::LibraryMathPass());
            fpm.addPass(llvm::SROAPass(llvm::SROAOptions::ModifyCFG));
            fpm.addPass(ts::InstanceOfPass());
            fpm.addPass(llvm::JumpThreadingPass());
            pm.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(fpm)));
        });

        // where InstCombine has just run: it makes the rest of what this leaves
        pb.registerPeepholeEPCallback([](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel level) {
            if (level == llvm::OptimizationLevel::O2 || level == llvm::OptimizationLevel::O3)
            {
                fpm.addPass(ts::IntegerSumPass());
                fpm.addPass(ts::CharacterTextPass());
                // a counter's step does not wrap below the loop's test: said before JumpThreading copies the step
                fpm.addPass(ts::CountedStepNoWrapPass());
            }
        });

        // after a function's callees are inlined into it
        // (a box nobody frees: the collector's, or with no memory management)
        auto boxesStay = compileOptions.memoryModel == MemoryModelGC || compileOptions.memoryModel == MemoryModelNone;
        // (a text has no count of who holds it under the collector only)
        auto collected = compileOptions.memoryModel == MemoryModelGC;
        // (a counted one that only the variable holds is not made either, #2500: its count is nobody's to read)
        auto counted = compileOptions.memoryModel == MemoryModelRC;
        // (and an owned one, #2502)
        auto owned = compileOptions.memoryModel == MemoryModelOwn;
        pb.registerScalarOptimizerLateEPCallback([boxesStay, collected, counted, owned](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel level) {
            if (level != llvm::OptimizationLevel::O2 && level != llvm::OptimizationLevel::O3)
            {
                return;
            }

            if (boxesStay || counted || owned)
            {
                // (a field that holds an `any` is carried through its loop first, to be a variable for the next)
                fpm.addPass(ts::CarriedFieldPass());
                fpm.addPass(ts::CarriedBoxPass(counted, owned));
            }

            fpm.addPass(ts::LoopObjectPass());
            if (collected)
            {
                fpm.addPass(ts::CarriedTextPass());
            }
            else if (counted || owned)
            {
                fpm.addPass(ts::GrownTextPass(counted ? 1 : 0));
            }

            fpm.addPass(UnfoldSelectOverPhiPass());
            fpm.addPass(llvm::JumpThreadingPass());
            // what was inlined into the function is in it now: a small block only it reads goes on the stack
            // (#2563), and SROA then takes apart the ones read by fields
            fpm.addPass(LocalBlocksPass());
        });

        // Just before the loop vectorizer: a loop whose body is in range only part of the time - a typed array's
        // window check, `index < count` with `count` read once now that alias tags keep it out of the loop - is
        // split into a loop with no check over the iterations known in range and the original for the rest, so
        // the vectorizer sees a store it always makes (GitHub #1144 part b). IRCE leaves its check behind as
        // `br i1 true` and the loads the check guarded inside the loop (LICM ran while they were conditional):
        // the vectorizer counts no iterations of such a loop, so SimplifyCFG, InstCombine and LICM tidy it first.
        // --no-loop-splitting leaves all of it out. First, with --fast-reductions, a floating-point sum or product
        // carried around a loop is marked reassoc, so the vectorizer may reorder it (off by default); the
        // splitting passes' copies of a loop keep the flags.
        auto loopSplitting = compileOptions.loopSplitting;
        // IRCE splits a loop when it expects ten or more checks to go; for a loop with a `break` (a search, a
        // comparison of two arrays) it expects eight, as it takes every way out of a loop for as likely. Such a
        // loop over an array is split too, unless the command line says otherwise
        static std::once_flag splittingThresholdSet;
        std::call_once(splittingThresholdSet, [] {
            auto &registered = llvm::cl::getRegisteredOptions();
            if (auto found = registered.find("irce-min-eliminated-checks");
                found != registered.end() && found->second->getNumOccurrences() == 0)
            {
                found->second->addOccurrence(0, "irce-min-eliminated-checks", "4");
            }

            // The vectorizer takes as many elements a step as fit of the loop's widest type. A loop over the bytes
            // of a text that also keeps a 32-bit value (`seen |= c`, a count, a code built from the bytes) took 4
            // bytes a step where 16 fit: with this it takes what fits of the narrowest type, the wide value over
            // several registers (a text's toUpperCase 6.9 ms -> 3.9; the sum of a text's codes 15.6 -> 6.8). It is
            // the default for AArch64 in LLVM; --vectorizer-maximize-bandwidth=false turns it off
            if (auto found = registered.find("vectorizer-maximize-bandwidth");
                found != registered.end() && found->second->getNumOccurrences() == 0)
            {
                found->second->addOccurrence(0, "vectorizer-maximize-bandwidth", "true");
            }
        });
        auto fastReductions = compileOptions.fastReductions;
        // after the inliner: what a constructor left as a call stores in the fields of `this`, stored again after
        // the call, and read from there by what follows (#2557)
        pb.registerOptimizerEarlyEPCallback([](llvm::ModulePassManager &pm, llvm::OptimizationLevel level, llvm::ThinOrFullLTOPhase) {
            if (level != llvm::OptimizationLevel::O2 && level != llvm::OptimizationLevel::O3)
            {
                return;
            }

            pm.addPass(ts::ConstructorFieldsPass());
        });

        pb.registerVectorizerStartEPCallback([loopSplitting, fastReductions,
                                              held = compileOptions.memoryModel == MemoryModelGC ||
                                                     compileOptions.memoryModel == MemoryModelRC](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel level) {
            if (level != llvm::OptimizationLevel::O2 && level != llvm::OptimizationLevel::O3)
            {
                return;
            }

            if (fastReductions)
            {
                fpm.addPass(ts::FastReductionsPass());
            }

            // (after the loops' own passes, which see one block; no loop with a call of fmod is vectorized)
            fpm.addPass(ts::IntegerRemainderPass());
            // a value a loop stores as a byte is worked out in a byte, not in the 64 bits of the loop's counter
            fpm.addPass(ts::NarrowStoredValuePass());

            if (!loopSplitting)
            {
                fpm.addPass(ts::GuardedStepStorePass());
                return;
            }

            // a loop bounded by a `number`: a copy comparing integers, which has a trip count, for every bound
            // where that says the same
            fpm.addPass(ts::ArrayLoopIntBoundPass());
            // two counters toward each other: both s32, between their starts (#2524)
            fpm.addPass(ts::CountersMeetPass());
            // a step above one under an s32 bound: a copy where it does not wrap, which has a count (#2525)
            fpm.addPass(ts::CounterStepRoomPass());
            // a loop that leaves when it has what it looks for, counted in an s32 against a 64-bit length: a copy
            // with a 64-bit counter for a length the s32 reaches (#2550)
            fpm.addPass(ts::SearchLoopCounterPass());
            // a loop whose element writes may grow the array: when the array is long enough on entry, a copy
            // with no growth, which the pass makes itself
            fpm.addPass(ts::ArrayGrowVersioningPass());
            // the integer copies' window tests read a count that runs on every iteration only now: IRCE wants it
            // read before the loop
            fpm.addPass(llvm::createFunctionToLoopPassAdaptor(llvm::LICMPass(llvm::LICMOptions()), /*UseMemorySSA=*/true));
            // a window check made one `or` branch, in the form IRCE reads
            fpm.addPass(ts::ArrayRangeCheckFormPass());
            // a counted loop whose entry test is no longer straight above it: what its counter says of the bound
            fpm.addPass(ts::ArrayLoopEntryPass());
            fpm.addPass(llvm::IRCEPass());
            fpm.addPass(ts::ArrayLoopEntryPass(/*remove=*/true));
            fpm.addPass(llvm::SimplifyCFGPass());
            fpm.addPass(llvm::InstCombinePass());
            // (a test of two checks, `0 <= i + 1 && i + 1 < length`, is `true && true` after the split: a constant
            // only once InstCombine has folded it, and the vectorizer wants the store unconditional)
            fpm.addPass(llvm::SimplifyCFGPass());
            // the copy's preheader computes again what the loop's entry already had (the array's header, read
            // through the empty-array select): one value, or a header phi of the two looks loop-variant
            fpm.addPass(llvm::EarlyCSEPass(/*UseMemorySSA=*/true));
            fpm.addPass(llvm::createFunctionToLoopPassAdaptor(llvm::LICMPass(llvm::LICMOptions()), /*UseMemorySSA=*/true));
            // a loop nest whose arrays LICM has left where they are: when no array written overlaps another, a copy
            // that says so (alias scopes), so the vectorizer checks nothing and LICM keeps what is written in
            // registers across the outer loop (#1845)
            fpm.addPass(ts::ArrayNestAliasPass());
            fpm.addPass(llvm::createFunctionToLoopPassAdaptor(llvm::LICMPass(llvm::LICMOptions()), /*UseMemorySSA=*/true));
            // a view's store, array and data pointer behind a window test that stays (an index that is not the
            // counter): read once in front of the loop (#2548); then the loops whose index is the counter times a
            // constant, or the middle of a binary search, without their window tests (#2556)
            fpm.addPass(ComputedIndexPass(held));
            // a maximum, a minimum, a sum under a test: off the select on the value that comes round (#2517)
            fpm.addPass(ts::CarriedSelectPass());
            // `s = (s + a[i]) | 0` over numbers: the sum comes round as an integer, a whole element is added as one (#2516)
            fpm.addPass(ts::WholeAddendPass());
            // a number made a 32-bit integer in a loop: a call the vectorizer has vector forms of (#2530)
            fpm.addPass(ts::NumberToIntPass());
            // a store at a step under a window test that stays (the sieve's): not a loop to vectorize (#2770)
            fpm.addPass(ts::GuardedStepStorePass());
        });
        pb.registerVectorizerEndEPCallback([](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel level) {
            if (level != llvm::OptimizationLevel::O2 && level != llvm::OptimizationLevel::O3)
            {
                return;
            }

            // the calls written out: 32-bit conversions of whole vectors, the 64-bit one where not vectorized
            fpm.addPass(ts::NumberToIntPass(/*expand=*/true));
            fpm.addPass(llvm::InstCombinePass());
        });
        // --sanitize=address: as clang does it, after the optimizer, at -O0 too (the O0 pipeline runs these
        // callbacks), over every function given the attribute below
        if (compileOptions.sanitizeAddress)
        {
            for (auto &function : *m)
            {
                if (!function.isDeclaration())
                {
                    function.addFnAttr(llvm::Attribute::SanitizeAddress);
                }
            }

            // gc: what the collector's heap holds LeakSanitizer can't see (it is not malloc's), so it would take a
            // block only the collector's objects point at for a leak; under rc and own what leaks is a leak
            if (compileOptions.needsGCRuntime() && m->getFunction("main") && !m->getFunction("__asan_default_options"))
            {
                auto &context = m->getContext();
                auto *options = llvm::ConstantDataArray::getString(context, "detect_leaks=0");
                auto *optionsGlobal = new llvm::GlobalVariable(*m, options->getType(), true, llvm::GlobalValue::PrivateLinkage,
                                                               options, "__tslang_asan_options");
                auto *ptrType = llvm::PointerType::getUnqual(context);
                auto *defaultOptions = llvm::Function::Create(llvm::FunctionType::get(ptrType, false),
                                                              llvm::GlobalValue::ExternalLinkage, "__asan_default_options", *m);
                defaultOptions->addFnAttr(llvm::Attribute::NoUnwind);
                auto *entry = llvm::BasicBlock::Create(context, "entry", defaultOptions);
                llvm::ReturnInst::Create(context, optionsGlobal, entry);
            }

            pb.registerOptimizerLastEPCallback([](llvm::ModulePassManager &pm, llvm::OptimizationLevel, llvm::ThinOrFullLTOPhase) {
                pm.addPass(llvm::AddressSanitizerPass(llvm::AddressSanitizerOptions()));
            });
        }

        pb.registerModuleAnalyses(mam);
        pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam);
        pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam, fam, cgam, mam);

        llvm::ModulePassManager mpm;

        // pb.parsePassPipeline(mpm, "module(function(landing-pad-fix))");

#ifdef ENABLE_DEBUGINFO_PATCH_INFO
        // debug info patch
        mpm.addPass(llvm::createModuleToFunctionPassAdaptor(ts::DebugInfoPatchPass()));
#endif

        // add custom passes
        mpm.addPass(llvm::createModuleToFunctionPassAdaptor(ts::LandingPadFixPass()));
        if (compileOptions.isWindows)
        {
            mpm.addPass(llvm::createModuleToFunctionPassAdaptor(ts::Win32ExceptionPass()));
        }
        else if (compileOptions.wasmExceptions)
        {
            // Emscripten's catches are decided by its C++ runtime, libc++abi; the others' by tslang's (host.mjs)
            mpm.addPass(ts::WasmExceptionPass(llvm::Triple(m->getTargetTriple()).isOSEmscripten()));
        }
        else if (!compileOptions.isWasm)
        {
            mpm.addPass(llvm::createModuleToFunctionPassAdaptor(ts::ItaniumEndCatchPass()));
        }

        // After Win32ExceptionPass, which adds throw calls and turns calls into invokes, and
        // before the optimization pipeline, which treats a calling-convention mismatch as UB.
        if (compileOptions.targetInfo.stdcallDecoratesCxxThrow)
        {
            mpm.addPass(ts::CxxThrowCallingConvPass());
        }

        llvm::Triple triple(m->getTargetTriple());
        mpm.addPass(ts::ExportFixPass(triple.isWindowsMSVCEnvironment(), triple.isWasm() && !triple.isOSEmscripten()));

        if (compileOptions.isWasm)
        {
            mpm.addPass(ts::MemAllocFixPass(compileOptions.sizeBits()));
            mpm.addPass(ts::AliasPass(true, compileOptions.sizeBits()));
        }

        // a number of 2^63 or more made an integer (#2532): a call the optimizer knows reads nothing, written out last
        ts::NumberWrapPass::declare(*m);
        if (*ol == llvm::OptimizationLevel::O0)
            mpm.addPass(pb.buildO0DefaultPipeline(*ol));
        else
            mpm.addPass(pb.buildPerModuleDefaultPipeline(*ol));

        if (compileOptions.isWasm)
        {
            // what inlining made a direct call of a function of other parameters (#3046)
            mpm.addPass(ts::WasmCallSignaturePass());
        }

        // `f === g` of functions given as another function type, over every file and library of the program (#2723).
        // An executable's files are linked together, and know of one another without the runtime.
        // (a wasm program loads no library)
        auto loadsLibrary = !compileOptions.isWasm && compileOptions.importsSharedLibrary;
        auto sharesAdapters = !compileOptions.isWasm && (!compileOptions.isExecutable || loadsLibrary);
        mpm.addPass(ts::FunctionAdaptersPass(sharesAdapters, loadsLibrary));
        mpm.addPass(llvm::createModuleToFunctionPassAdaptor(ts::NumberWrapPass()));
        // Math.trunc/floor/ceil kept as numbers where the target has no instruction for them: x86-64 before SSE4.1,
        // the default CPU (#2547). With --mcpu or --mattr naming a newer one they stay the instruction.
        if (*ol != llvm::OptimizationLevel::O0 && triple.isX86() && effectiveTargetMachine
            && !effectiveTargetMachine->getMCSubtargetInfo().checkFeatures("+sse4.1"))
        {
            mpm.addPass(llvm::createModuleToFunctionPassAdaptor(ts::RoundingPass()));
        }

        if (compileOptions.isWasm && *ol != llvm::OptimizationLevel::O0)
        {
            mpm.addPass(llvm::createModuleToFunctionPassAdaptor(WasmFunctionDataAccessPass()));
        }

        // the collector finds an array a loop reads by a pointer into it, which the code generator may not keep (#2735)
        if (compileOptions.memoryModel == MemoryModelGC && *ol != llvm::OptimizationLevel::O0)
        {
            mpm.addPass(llvm::createModuleToFunctionPassAdaptor(ts::HeldBasesPass()));
        }

#ifdef SAVE_VIA_PASS
        std::unique_ptr<llvm::ToolOutputFile> FDOut;
        if (emitAction == Action::DumpLLVMIR)
        {
            FDOut = GetOutputStream(emitAction);
            mpm.addPass(llvm::PrintModulePass(FDOut ? FDOut->os() : llvm::errs()));
        }

        if (emitAction == Action::DumpByteCode)
        {
            FDOut = GetOutputStream(emitAction);
            mpm.addPass(llvm::BitcodeWriterPass(FDOut ? FDOut->os() : llvm::errs()));
        }
#endif

        // A function the program defines under a C library name (`function round(i: number): number`) is the
        // program's, not libm's: LLVM's library-call folding and simplification took a call to it for the C one
        // (`round(1)` folded to 1, GitHub #1270). Each call to such a definition is marked `nobuiltin`.
        {
            llvm::TargetLibraryInfoImpl tlii(llvm::Triple(m->getTargetTriple()));
            llvm::TargetLibraryInfo tli(tlii);
            for (auto &function : *m)
            {
                llvm::LibFunc libFunc;
                if (function.isDeclaration() || function.isIntrinsic() || !tli.getLibFunc(function, libFunc))
                {
                    continue;
                }

                for (auto *user : function.users())
                {
                    if (auto *call = llvm::dyn_cast<llvm::CallBase>(user); call && call->getCalledOperand() == &function)
                    {
                        call->addFnAttr(llvm::Attribute::NoBuiltin);
                    }
                }
            }
        }

        mpm.run(*m, mam);

#ifdef SAVE_VIA_PASS
        if (FDOut)
        {
            FDOut->keep();
        }
#endif

        return llvm::Error::success();
    };
}

llvm::Error outlineGpuKernels(llvm::Module &module, const std::vector<std::string> &gpuArchs, bool refCounted,
                              bool owned, llvm::raw_ostream &messages);

std::function<llvm::Error(llvm::Module *)> getTransformer(bool enableOpt, int optLevel, int sizeLevel, CompileOptions &compileOptions,
                                                          llvm::TargetMachine *targetMachine)
{
#ifdef ENABLE_CUSTOM_PASSES
    auto optPipeline = makeCustomPassesWithOptimizingTransformer(
        /*optLevel=*/enableOpt ? optLevel : 0,
        /*sizeLevel=*/enableOpt ? sizeLevel : 0,
        targetMachine,
        compileOptions);
#else
    // An optimization pipeline to use within the execution engine.
    auto optPipeline = mlir::makeOptimizingTransformer(
        /*optLevel=*/enableOpt ? optLevel : 0,
        /*sizeLevel=*/enableOpt ? sizeLevel : 0,
        targetMachine);
#endif

    // gpuLaunch's kernels compiled for the GPUs first (gpu.cpp), from the module as the program wrote it
    // (-mm=own is as -mm=rc there: no collector, and the GPU strips its releases; it refuses more of a kernel)
    return [optPipeline, gpuArchs = compileOptions.gpuArchs, refCounted = compileOptions.tracksOwnership(),
            owned = compileOptions.memoryModel == MemoryModelOwn,
            messages = &compileOptions.messageStream()](llvm::Module *module) -> llvm::Error {
        if (auto error = outlineGpuKernels(*module, gpuArchs, refCounted, owned, *messages))
        {
            return error;
        }

        return optPipeline(module);
    };
}
