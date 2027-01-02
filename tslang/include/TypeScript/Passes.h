#ifndef MLIR_TYPESCRIPT_PASSES_H
#define MLIR_TYPESCRIPT_PASSES_H

#include "TypeScript/DataStructs.h"

#include <memory>

namespace mlir
{
class Pass;

namespace typescript
{
    
/// Create a pass for lowering to operations in the `Affine` and `Std` dialects,
/// for a subset of the TypeScript IR (e.g. WhileOp etc).
std::unique_ptr<mlir::Pass> createLowerToAffineTSFuncPass(CompileOptions&);
std::unique_ptr<mlir::Pass> createLowerToAffineFuncPass(CompileOptions&);
std::unique_ptr<mlir::Pass> createLowerToAffineModulePass(CompileOptions&);

/// Create a pass for lowering operations the remaining `TypeScript` operations, as
/// well as `Affine` and `Std`, to the LLVM dialect for codegen.
std::unique_ptr<mlir::Pass> createLowerToLLVMPass(CompileOptions&);

/// --check-reads: a call of the module's `.array_read_check(index, length)`, which throws a RangeError, in front of each
/// array element MLIRGen marked as read. Before the affine lowering, which makes a call in a `try` an invoke.
std::unique_ptr<mlir::Pass> createArrayReadCheckPass();

// to move constant to root of function to avoid "dominating" issue after joining constants in "switch state"
// TODO: should you process, switch satate in createLowerToAffinePass to resolve issue?
std::unique_ptr<mlir::Pass> createRelocateConstantPass();

// `s += x` on a non-captured local string appends in place (ts.StringAppend; StringAppendBuilderPass.cpp)
// growsUnique: the memory model counts or owns (rc, own), so a text held once is grown where it is
std::unique_ptr<mlir::Pass> createStringAppendBuilderPass(bool growsUnique = false);
/// Before it, -mm=gc: which of the module's variables keep their buffer from one call to the next (TEXT_MARK_ATTR_NAME)
// `a.push(f())` changes the array read before `f` is called (#2731)
std::unique_ptr<mlir::Pass> createArrayReceiverPass();
std::unique_ptr<mlir::Pass> createTextMarksPass(bool isClosed = false);

/// Checks that a slot which takes a reference gives it back on every path out of the function,
/// unwind paths included. Runs at the affine level, where unwind paths are ordinary CFG edges,
/// and in every memory model - the ownership ops survive to there regardless of model.
std::unique_ptr<mlir::Pass> createOwnershipVerifierPass();

/// Ownership inference for -mm=own: erases the retains it can prove are a fresh value's single
/// acquisition and reports every other one. Runs at the affine level under own only.
/// `countsFallback` (--own-fallback=count): a value it would report keeps rc's count instead, with a
/// warning. `report` (--own-report): a remark for each place the function is counted, copied or made
/// immortal without a warning.
std::unique_ptr<mlir::Pass> createOwnershipInferencePass(bool countsFallback = false, bool report = false);

/// --own-fallback=count only: what OwnershipInferencePass asks of the whole module, computed once
/// before its function passes run on several threads, which only read it. Changes nothing.
std::unique_ptr<mlir::Pass> createOwnershipModuleFactsPass(bool countsFallback = false);

/// The callee facts -mm=own infers across the module - a parameter the callee keeps, a result that
/// borrows an argument, a callee that destroys nothing its caller can reach - pinned on each call it
/// resolves. Runs just before OwnershipInferencePass, under own only. `executable`: the module is
/// built into a program (an executable, or the JIT's entry module), whose exports no other module
/// sees; false when unknown. `objectFactsSymbol`: the name of the char array that tells a module
/// linking this one's object which exported functions destroy nothing; empty for none.
/// `exportsClosed`: no other module calls this one's exported functions (a program's entry module).
/// `programClosed`, `extendedOutside`: the module is part of a program built whole, whose modules extend these of
/// another's classes only (CompileOptions::programClosed).
std::unique_ptr<mlir::Pass> createOwnershipSignaturePass(bool executable = false, std::string objectFactsSymbol = "",
                                                         bool countsFallback = false, bool exportsClosed = false,
                                                         bool programClosed = false,
                                                         const std::vector<std::string> &extendedOutside = {},
                                                         bool declareObjectFacts = false);

/// Lets a call take over the reference its callee returned instead of retaining a second one.
/// Runs on the whole module, after MLIRGen, because deciding which callees retain their result
/// needs every function to be present - see docs/reference-counting-evaluation.md section 9.27.
std::unique_ptr<mlir::Pass> createOwnedReturnConsumptionPass(CompileOptions&);
std::unique_ptr<mlir::Pass> createLostTupleWritePass();

std::unique_ptr<mlir::Pass> createInterfaceTupleReadsPass();

/// The limits stack promotion works within, and whether it reports its decisions. See
/// docs/superpowers/specs/2026-10-18-stack-promotion-design.md section 5.4.
struct StackPromotionLimits
{
    // the most one object may take on the stack, header included
    unsigned maxObjectBytes = 256;
    // the most one function may promote, all its sites together
    unsigned maxFrameBytes = 4096;
    // a remark at every allocation site: stack, or heap and why
    bool report = false;
};

/// Puts allocations that provably never outlive their function on the stack, under every memory
/// model. Runs on the whole module at the affine level, after own's inference.
std::unique_ptr<mlir::Pass> createStackPromotionPass(CompileOptions &, StackPromotionLimits);

/// Under -mm=rc and own: a call that may throw, followed on every path by the release of something the
/// frame already holds, becomes an invoke whose cleanup pad gives it back. Last before the LLVM lowering.
std::unique_ptr<mlir::Pass> createUnwindReleasePass(CompileOptions &);

/// Writes the module's borrow facts - which parameters of its functions their bodies only borrow -
/// into the exported char array `symbolName` (`__tsborrow_<file>_<hash>`), for programs linked
/// statically against it. See docs/superpowers/specs/2026-10-18-borrow-facts-across-modules-design.md.
std::unique_ptr<mlir::Pass> createBorrowFactsExportPass(std::string symbolName);

/// Marks each function's parameters its body only borrows (the same facts, trusting no vtable) with
/// BORROWED_PARAMS_ATTR_NAME, which becomes LLVM's captures(address) on them (TSLANG_ISSUES 270).
std::unique_ptr<mlir::Pass> createBorrowedParamsPass();

/// GC Pass to replace malloc, realloc, free with GC_malloc, GC_realloc, GC_free
std::unique_ptr<mlir::Pass> createGCPass(CompileOptions&);
std::unique_ptr<mlir::Pass> createProcessHeapPass();
/// Makes the inliner's call-site locations safe for DIScopeForLLVMFuncOpPass: an inlined op with no
/// location of its own takes the call's, and one outside any function (a string literal's global)
/// the location it was written at. Schedule before it, under --di --opt.
std::unique_ptr<mlir::Pass> createInlinedLocationPass();
/// Under --di, ahead of DIScopeForLLVMFuncOpPass: a debugger stops once at each statement, not at every
/// expression, and steps over compiler glue (DEBUG_STATEMENTS_ATTR_NAME holds the statements).
std::unique_ptr<mlir::Pass> createDebugStepLocationsPass(const CompileOptions &, bool optimized);
/// MemAlloc Pass to replace ts_malloc, ts_realloc, ts_free
std::unique_ptr<mlir::Pass> createMemAllocPass(CompileOptions&);

/// Repairs the upstream ConvertAsyncToLLVM output for a target whose pointers are narrower than
/// 64 bits: that pass declares the coroutine frame allocator as aligned_alloc(i64, i64) whatever
/// the target. Schedule only when the pointer width is below 64.
std::unique_ptr<mlir::Pass> createAsyncTargetWidthPass(unsigned pointerBits);

/// Folds the `iA -> index -> iB` unrealized_conversion_cast chains left where upstream
/// ConvertAsyncToLLVM (64-bit index) meets LowerToLLVM (pointer-width index). Schedule after
/// LowerToLLVM, only when the pointer width is below 64.
std::unique_ptr<mlir::Pass> createAsyncIndexCastPass();

} // end namespace typescript
} // end namespace mlir

#endif // MLIR_TYPESCRIPT_PASSES_H
