#include "mlir/Pass/Pass.h"

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/TypeScriptFunctionPass.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptPassContext.h"
#include "TypeScript/Pass/ModulePass.h"

#include "TypeScript/LowerToLLVMLogic.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "pass"

using namespace ::typescript;
namespace mlir_ts = mlir::typescript;

namespace
{

// what LLVMCodeHelperBase::_MemoryAlloc asks for when it wants a zeroed block
constexpr auto CALLOC_NAME = "calloc";
// what the coroutine lowering (ConvertAsyncToLLVM) allocates an async function's frame with
constexpr auto ALIGNED_ALLOC_NAME = "aligned_alloc";

class GCPass : public mlir::PassWrapper<GCPass, ModulePass>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GCPass)

    TSContext tsContext;

    GCPass(CompileOptions &compileOptions) : tsContext(compileOptions)
    {
    }

    void runOnModule() override
    {
        auto m = getModule();

        LLVM_DEBUG(llvm::dbgs() << "\n!! GCPass: BEFORE DUMP: \n" << m << "\n";);

        auto added = false;
        llvm::SmallVector<LLVM::MemsetOp> redundantMemSets;
        llvm::SmallVector<LLVM::CallOp> callocCalls;
        llvm::SmallVector<LLVM::LLVMFuncOp> callocDecls;
        llvm::SmallVector<LLVM::CallOp> frameAllocCalls;
        llvm::SmallVector<LLVM::LLVMFuncOp> frameAllocDecls;
        m.walk([&](mlir::Operation *op) {
            // process gctors first
            if (auto funcOp = dyn_cast_or_null<LLVM::LLVMFuncOp>(op))
            {
                auto symbolAttr = funcOp->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
                if (!symbolAttr)
                {
                    return;
                }

                auto name = std::string(symbolAttr.getValue());
                if (name == CALLOC_NAME)
                {
                    callocDecls.push_back(funcOp);
                    return;
                }

                if (name == ALIGNED_ALLOC_NAME)
                {
                    frameAllocDecls.push_back(funcOp);
                    return;
                }

                if (!funcOp.getBody().empty())
                {
                    if (!added)
                    {
                        // we are adding to gctos(as method - only)
                        if (StringRef(name).starts_with(MLIR_GCTORS))
                        {
                            added = true;
                            injectInit(funcOp);
                        }
                    }

                    return;
                }

                renameFunction(name, funcOp);
            }

            if (auto memsetOp = dyn_cast_or_null<LLVM::MemsetOp>(op))
            {
                if (zeroesAGCAllocation(memsetOp))
                {
                    // erased after the walk, not during it
                    redundantMemSets.push_back(memsetOp);
                }

                return;
            }

            if (auto callOp = dyn_cast_or_null<LLVM::CallOp>(op))
            {
                if (!callOp.getCallee().has_value())
                {
                    return;
                }

                auto name = callOp.getCallee().value();
                if (name == CALLOC_NAME)
                {
                    callocCalls.push_back(callOp);
                    return;
                }

                if (name == ALIGNED_ALLOC_NAME)
                {
                    frameAllocCalls.push_back(callOp);
                    return;
                }

                renameCall(name, callOp);
            }
        });

        for (auto memsetOp : redundantMemSets)
        {
            memsetOp.erase();
        }

        replaceCallocWithGCMalloc(m, callocCalls, callocDecls);
        replaceFrameAllocWithUncollectable(m, frameAllocCalls, frameAllocDecls);

        if (!added)
        {
            // process main
            if (auto funcOp = dyn_cast_or_null<LLVM::LLVMFuncOp>(m.lookupSymbol(MAIN_ENTRY_NAME)))
            {
                if (!funcOp.getBody().empty())
                {
                    added = true;
                    injectInit(funcOp);
                }
            }
        }

        if (tsContext.compileOptions.isDLL)
        {
            injectThreadEnter(m);
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! GCPass: AFTER DUMP: \n" << m << "\n";);
    }

    // `calloc` and `aligned_alloc` are deliberately absent here: they take two arguments where
    // GC_malloc and GC_malloc_uncollectable take one, so a rename in place would leave a call
    // whose arity disagrees with its callee. They go through replaceCallocWithGCMalloc and
    // replaceFrameAllocWithUncollectable instead.
    bool mapName(StringRef name, StringRef modeName, StringRef &newName)
    {
        if (name == "malloc")
        {
            if (modeName == "atomic")
            {
                newName = "GC_malloc_atomic";
            }
            else
            {
                newName = "GC_malloc";
            }
        }
        else if (name == "realloc")
        {
            newName = "GC_realloc";
        }
        else if (name == "free")
        {
            newName = "GC_free";
        }
        else if (name == "aligned_free")
        {
            newName = "GC_free";
        }
        else
        {
            return false;
        }

        return true;
    }

    void renameFunction(StringRef name, LLVM::LLVMFuncOp funcOp)
    {
        StringRef newName;
        StringRef modeAttrValue;

        // this is function declaration
        if (!mapName(name, modeAttrValue, newName))
        {
            return;
        }

        funcOp->setAttr(SymbolTable::getSymbolAttrName(), mlir::StringAttr::get(funcOp->getContext(), newName));

        markAsAllocatorIfNeeded(newName, funcOp);
    }

    // GC_malloc/GC_malloc_atomic/GC_memalign are fresh-pointer-per-call allocators, just like
    // plain malloc. Unlike malloc, they aren't libc names LLVM's TargetLibraryInfo recognizes,
    // so without explicit markings, GVN/EarlyCSE at -O3 see two calls with identical arguments
    // (e.g. GC_malloc(0) for two different empty array fields) and no intervening memory
    // clobber, and fold them into one shared allocation - aliasing fields that must stay
    // distinct. memory_effects alone (writing unmodeled "other" memory) is not enough to stop
    // GVN's call-CSE, which special-cases allocator-shaped functions via the `allockind` LLVM
    // attribute (the same mechanism TargetLibraryInfo uses internally for malloc/calloc). Since
    // GC_malloc isn't a recognized libc name, we must attach `allockind("alloc")` explicitly so
    // each call is treated as returning a distinct, non-aliasing pointer.
    void markAsAllocatorIfNeeded(StringRef newName, LLVM::LLVMFuncOp funcOp)
    {
        // No other pointer reaches the block an allocation returns, nor the one a resize returns:
        // `noalias`, which LLVM gives malloc's and realloc's results by their names and cannot give
        // these. An array is a header holding the pointer to its elements, and without this a
        // store to an element might have written the header, so every loop over an array loaded
        // the elements' pointer again on each iteration and none of them was vectorized - the
        // numeric benchmark ran 2 to 5 times slower under gc than under the other models.
        if (newName == "GC_malloc" || newName == "GC_malloc_atomic" || newName == "GC_memalign" ||
            newName == "GC_malloc_uncollectable" || newName == "GC_realloc")
        {
            if (funcOp.getNumResults() > 0)
            {
                funcOp.setResultAttr(0, LLVM::LLVMDialect::getNoAliasAttrName(), mlir::UnitAttr::get(funcOp->getContext()));
            }
        }

        if (newName != "GC_malloc" && newName != "GC_malloc_atomic" && newName != "GC_memalign" &&
            newName != "GC_malloc_uncollectable")
        {
            return;
        }

        // The allocator's own state is inaccessible memory it reads and writes, as LLVM declares
        // malloc: `memory(inaccessiblemem: readwrite)`, and nothing else: said to write other memory
        // too, a field just written into a new object was loaded back after the next allocation, and
        // no object could be deleted (#2451, ProcessHeapPass). `allockind` alone no longer stops the
        // merge - with this LLVM two GC_malloc(8) calls, the storage of two empty arrays, became
        // one call, both arrays grew through GC_realloc of the same block, and the heap was
        // corrupted (`s += x` produced an empty string further on, only with optimization).
        auto *context = funcOp->getContext();
        auto memoryEffects = LLVM::MemoryEffectsAttr::get(context, LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
                                                            LLVM::ModRefInfo::ModRef, LLVM::ModRefInfo::NoModRef,
                                                            LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef);
        funcOp.setMemoryEffectsAttr(memoryEffects);

        // AllocFnKind::Alloc = 1<<0, Uninitialized = 1<<3, Zeroed = 1<<4. GC_malloc and GC_malloc_uncollectable
        // zero-fill. GC_malloc_atomic does not: said to, it lost the stores of zero after it, so a string made of
        // the character 0 had no end, and a shortened one kept its old text. GC_memalign promises nothing.
        uint64_t allocKind = newName == "GC_malloc_atomic" ? /*Alloc|Uninitialized*/ 1 | (1 << 3)
                             : newName == "GC_memalign"    ? /*Alloc*/ 1
                                                           : /*Alloc|Zeroed*/ 1 | (1 << 4);
        auto kindEntry = mlir::ArrayAttr::get(
            context, {mlir::StringAttr::get(context, "allockind"),
                      mlir::StringAttr::get(context, std::to_string(allocKind))});
        auto familyEntry = mlir::ArrayAttr::get(
            context, {mlir::StringAttr::get(context, "alloc-family"), mlir::StringAttr::get(context, "gc")});

        llvm::SmallVector<mlir::Attribute> passthrough;
        if (auto existing = funcOp.getPassthroughAttr())
        {
            // one declaration, many call sites: this runs once per call for the injected
            // declarations, and a second `allockind` entry would be a duplicate LLVM attribute
            if (llvm::is_contained(existing, kindEntry))
            {
                return;
            }

            passthrough.append(existing.begin(), existing.end());
        }
        passthrough.push_back(kindEntry);
        passthrough.push_back(familyEntry);
        funcOp.setPassthroughAttr(mlir::ArrayAttr::get(context, passthrough));
    }

    void renameCall(StringRef name, LLVM::CallOp callOp)
    {
        StringRef newName;
        StringRef modeAttrValue;

        if (auto modeAttr = dyn_cast_or_null<mlir::StringAttr>(callOp->getAttr("mode")))
        {
            modeAttrValue = modeAttr.getValue();
        }

        if (!mapName(name, modeAttrValue, newName))
        {
            return;
        }

        if (modeAttrValue == "atomic")
        {
            injectAtomicDeclaration(callOp);
        }

        callOp.setCalleeAttr(::mlir::FlatSymbolRefAttr::get(callOp->getContext(), newName));
    }

    void injectAtomicDeclaration(LLVM::CallOp memSetCallOp)
    {
        PatternRewriter rewriter(memSetCallOp.getContext());

        TypeHelper th(memSetCallOp.getContext(), tsContext.compileOptions);
        LLVMCodeHelper ch(memSetCallOp, rewriter, nullptr, tsContext.compileOptions);
        auto i8PtrTy = th.getPtrType();
        // target-width: GC_malloc_atomic's parameter is `size_t size_in_bytes` (3rdParty/gc-8.2.12/include/gc.h:545).
        auto gcInitFuncOp = ch.getOrInsertFunction("GC_malloc_atomic", th.getFunctionType(th.getPtrType(), mlir::ArrayRef<mlir::Type>{th.getSizeType()}));
        markAsAllocatorIfNeeded("GC_malloc_atomic", gcInitFuncOp);
    }

    // `calloc(1, n)` is how a zeroed block is asked for (LLVMCodeHelperBase::_MemoryAlloc), and
    // GC_malloc already returns zeroed memory - so the count argument is dropped and the size
    // handed straight over. Rewritten rather than renamed because the arity differs; a rename in
    // place would leave a two-argument call to a one-argument callee.
    //
    // The declarations go too. Every `calloc` in the module came from _MemoryAlloc, so once the
    // calls are gone nothing names them, and a declaration left behind would make the linked
    // program depend on libc's allocator for a symbol it never calls.
    void replaceCallocWithGCMalloc(mlir::ModuleOp module, llvm::SmallVector<LLVM::CallOp> &calls,
                                   llvm::SmallVector<LLVM::LLVMFuncOp> &decls)
    {
        if (calls.empty() && decls.empty())
        {
            return;
        }

        PatternRewriter rewriter(module.getContext());
        TypeHelper th(module.getContext());

        for (auto callOp : calls)
        {
            LLVMCodeHelper ch(callOp, rewriter, nullptr, tsContext.compileOptions);
            auto sizeValue = callOp.getOperand(1);
            auto gcMallocFuncOp = ch.getOrInsertFunction(
                "GC_malloc", th.getFunctionType(th.getPtrType(), mlir::ArrayRef<mlir::Type>{sizeValue.getType()}));
            markAsAllocatorIfNeeded("GC_malloc", gcMallocFuncOp);

            rewriter.setInsertionPoint(callOp);
            auto gcMallocCall = rewriter.create<LLVM::CallOp>(callOp->getLoc(), gcMallocFuncOp, ValueRange{sizeValue});
            rewriter.replaceOp(callOp, gcMallocCall.getResults());
        }

        for (auto funcOp : decls)
        {
            funcOp.erase();
        }
    }

    // An async function's frame is the coroutine lowering's `aligned_alloc(align, size)`, given
    // back with `free` (GC_free) when the coroutine finishes - its lifetime is managed by hand. It
    // must not be collectable: a frame waiting to run is held only by the runtime's pool queue or
    // a token's awaiter list, ordinary heap the collector does not scan. A collection then freed
    // it, and the pool resumed whatever reused the block - a crash, or another call's result -
    // as soon as several threads awaited at once. Uncollectable memory lives until it is freed
    // and is still scanned, so what the frame holds across a suspension stays alive too.
    //
    // The alignment is dropped: the frame asks for 8 (see the runtime's aligned_alloc shim), and
    // the collector aligns every object to its granule, two words.
    void replaceFrameAllocWithUncollectable(mlir::ModuleOp module, llvm::SmallVector<LLVM::CallOp> &calls,
                                            llvm::SmallVector<LLVM::LLVMFuncOp> &decls)
    {
        if (calls.empty() && decls.empty())
        {
            return;
        }

        PatternRewriter rewriter(module.getContext());
        TypeHelper th(module.getContext());

        for (auto callOp : calls)
        {
            LLVMCodeHelper ch(callOp, rewriter, nullptr, tsContext.compileOptions);
            auto sizeValue = callOp.getOperand(1);
            auto allocFuncOp = ch.getOrInsertFunction(
                "GC_malloc_uncollectable",
                th.getFunctionType(th.getPtrType(), mlir::ArrayRef<mlir::Type>{sizeValue.getType()}));
            markAsAllocatorIfNeeded("GC_malloc_uncollectable", allocFuncOp);

            rewriter.setInsertionPoint(callOp);
            auto allocCall = rewriter.create<LLVM::CallOp>(callOp->getLoc(), allocFuncOp, ValueRange{sizeValue});
            rewriter.replaceOp(callOp, allocCall.getResults());
        }

        for (auto funcOp : decls)
        {
            funcOp.erase();
        }
    }

    static bool isExported(LLVM::LLVMFuncOp funcOp)
    {
        if (auto passthrough = funcOp->getAttrOfType<mlir::ArrayAttr>("passthrough"))
        {
            for (auto attr : passthrough)
            {
                if (auto name = dyn_cast<mlir::StringAttr>(attr))
                {
                    if (name.getValue() == "export" || name.getValue() == DLL_EXPORT)
                    {
                        return true;
                    }
                }
            }
        }

        return false;
    }

    // A shared library's exported functions are where its host's threads come in, and a host
    // that is not a tslang program never registered them with the collector: each such function
    // first registers the thread calling it, once per thread (__tslang_gc_enter, in
    // AsyncGCThreadsCommon.inc). The global constructors are left alone: GC_init, injected
    // there, registers the loading thread itself.
    void injectThreadEnter(mlir::ModuleOp m)
    {
        llvm::SmallVector<LLVM::LLVMFuncOp> exported;
        m.walk([&](LLVM::LLVMFuncOp funcOp) {
            if (!funcOp.getBody().empty() && isExported(funcOp) && !funcOp.getName().starts_with(MLIR_GCTORS))
            {
                exported.push_back(funcOp);
            }
        });

        if (exported.empty())
        {
            return;
        }

        PatternRewriter rewriter(m.getContext());
        TypeHelper th(rewriter.getContext());
        for (auto funcOp : exported)
        {
            LLVMCodeHelper ch(funcOp, rewriter, nullptr, tsContext.compileOptions);
            auto enterFuncOp = ch.getOrInsertFunction(
                "__tslang_gc_enter", th.getFunctionType(th.getVoidType(), mlir::ArrayRef<mlir::Type>{}));

            rewriter.setInsertionPointToStart(&*funcOp.getBody().begin());
            rewriter.create<LLVM::CallOp>(funcOp->getLoc(), enterFuncOp, ValueRange{});
        }
    }

    void injectInit(LLVM::LLVMFuncOp funcOp)
    {
        PatternRewriter rewriter(funcOp.getContext());

        TypeHelper th(rewriter.getContext());
        LLVMCodeHelper ch(funcOp, rewriter, nullptr, tsContext.compileOptions);
        auto i8PtrTy = th.getPtrType();
        auto gcInitFuncOp = ch.getOrInsertFunction("GC_init", th.getFunctionType(th.getVoidType(), mlir::ArrayRef<mlir::Type>{}));

        // The async runtime resumes coroutines on a thread pool, and a resumed coroutine both
        // allocates and hands its own frame back through the collector. Boehm does not lock its
        // allocator until it is told there is more than one thread, and it will not let a thread
        // register itself until the same call has been made - so without this, a worker and the
        // awaiting thread walked the same free lists with no lock (see AsyncGCThreads.h). It goes
        // here rather than inside GC_init because an ahead-of-time build links the collector's own
        // GC_init, which there is no hooking; this pass runs only for `-mm=gc`, which is exactly
        // when it is wanted.
        auto gcEnableThreadsFuncOp = ch.getOrInsertFunction(
            "GC_enable_threads", th.getFunctionType(th.getVoidType(), mlir::ArrayRef<mlir::Type>{}));

        rewriter.setInsertionPointToStart(&*funcOp.getBody().begin());
        rewriter.create<LLVM::CallOp>(funcOp->getLoc(), gcInitFuncOp, ValueRange{});
        rewriter.create<LLVM::CallOp>(funcOp->getLoc(), gcEnableThreadsFuncOp, ValueRange{});
    }

    // GC_malloc hands back zeroed memory, so zeroing the block it just returned is wasted work.
    bool zeroesAGCAllocation(LLVM::MemsetOp memSetOp)
    {
        LLVM_DEBUG(llvm::dbgs() << "DBG: " << memSetOp.getDst() << "\n";);
        auto probMemAllocCall = dyn_cast_or_null<LLVM::CallOp>(memSetOp.getDst().getDefiningOp());
        if (!probMemAllocCall || !probMemAllocCall.getCallee().has_value())
        {
            return false;
        }

        // The allocation is renamed before this runs - the walk reaches it first, since it
        // defines the pointer being zeroed - so the name to match is the GC one.
        return probMemAllocCall.getCallee().value() == "GC_malloc";
    }
};
} // end anonymous namespace

#undef DEBUG_TYPE

/// Create pass.
std::unique_ptr<mlir::Pass> mlir_ts::createGCPass(CompileOptions &compileOptions)
{
    return std::make_unique<GCPass>(compileOptions);
}
