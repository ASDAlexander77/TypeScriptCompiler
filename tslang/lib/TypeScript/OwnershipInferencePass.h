// OwnershipInferencePass, the per-function inference of -mm=own. Its methods are defined across
// the lib/TypeScript/OwnershipInference*.cpp files, one analysis each; templates stay here.

#ifndef MLIR_TYPESCRIPT_OWNERSHIPINFERENCEPASS_H
#define MLIR_TYPESCRIPT_OWNERSHIPINFERENCEPASS_H

#include "llvm/ADT/BitVector.h"
#include "mlir/Pass/Pass.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/TypeScriptFunctionPass.h"
#include "TypeScript/Passes.h"
#include "TypeScript/Defines.h"
#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "OwnershipFacts.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <functional>
#include <optional>

namespace mlir_ts = mlir::typescript;

namespace own_inference
{

using namespace own_facts;

// This pass's own mark, for its own reading: a store of a value into the capture box of a closure
// that borrows what it captures (phase 5). The store is a read, not a taker.
#define OWN_CAPTURE_BORROW_ATTR_NAME "__own_capture_borrow"
// -mm=own only, on a `ts.CreateArray` given to one call that borrows it: it borrows its elements
// for the call (classifyArgumentArrays)
#define OWN_BORROWING_ARRAY_ATTR_NAME "__own_borrowing_array"
// an `any` box of a value it only borrows, to be cast back and read (classifyBorrowingBoxes, spec 92)
#define OWN_BORROWING_BOX_ATTR_NAME "__own_borrowing_box"

// --own-fallback=count: may an object this module makes or names have a field
// reachedThroughDescriptor (mayHoldDescriptorField's answer for an interface, `any`, `unknown` or
// Opaque, which hide which object they refer to). A module analysis, computed by
// OwnershipModuleFactsPass before the function passes start and only read by them
// (getCachedParentAnalysis): they run on the module's functions at once, on several threads, and a
// walk of the module from one of them reads the bodies the others are changing (the access
// violation accessorFiller had, #867).
struct DescriptorObjectsAnalysis
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DescriptorObjectsAnalysis)

    explicit DescriptorObjectsAnalysis(mlir::Operation *module);

    bool held = false;
};

// TSLANG 228, borrowing objects: for each `new` of a class in the module, the field its constructor keeps each
// parameter in and does nothing else with, or -1 (borrowingConstructorField), and -1 too where anything of the
// module writes or gives that field away (fieldGivenAwayElsewhere). A module analysis like DescriptorObjectsAnalysis,
// computed by OwnershipModuleFactsPass and only read by the function passes (classifyBorrowingObjects): both
// questions read other functions' bodies, the constructor's and every one of the module's, which the other threads
// are changing - the compiler ended with an access violation about once in 50 runs
// (test/tester/tests/00tslang_issues_31_33.ts). Computed where the signature pass asks the same questions
// (borrowingObjectArgumentField), before inference changes any body, so both see the same module.
struct BorrowingConstructorsAnalysis
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BorrowingConstructorsAnalysis)

    explicit BorrowingConstructorsAnalysis(mlir::Operation *module);

    // the field, or -1: also for a constructor, class or parameter the module's `new`s did not ask about
    int32_t field(mlir::Operation *ctor, mlir::Type classType, unsigned index) const
    {
        auto found = fields.find({ctor, classType.getAsOpaquePointer(), index});
        return found != fields.end() ? found->second : -1;
    }

    llvm::DenseMap<std::tuple<mlir::Operation *, const void *, unsigned>, int32_t> fields;
};

// A borrowing record given to a call whose callees' drops are not known (walkRecord, placesWrittenThroughArgument): which
// fields does the callee write through that parameter, or hand it on to a call that may? The answer reads the callee's body -
// and its callees' - which the other threads' inference passes are changing: asked from there, it followed the order the
// threads ran in (own_counted_callback_cast_field_drops: `viaAny`'s parameter seen before or after `viaAny`'s own
// pass, the `Walker` it is given decided borrowing in some runs and owning in others) and read IR being written. A
// module analysis like BorrowingConstructorsAnalysis, computed by OwnershipModuleFactsPass before inference changes any
// body, for each direct call's callee in the module at each position it is given an argument.
struct ParamWritesAnalysis
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ParamWritesAnalysis)

    explicit ParamWritesAnalysis(mlir::Operation *module);

    // [position, slot type] of each field written, as callDropFields has them; none when it may write any
    using Places = llvm::SmallVector<std::pair<int64_t, mlir::Type>>;

    // (a callee and position the module's calls did not give: taken to write any)
    std::optional<Places> writes(mlir::Operation *callee, unsigned index) const
    {
        auto found = answers.find({callee, index});
        return found == answers.end() ? std::nullopt : found->second;
    }

    llvm::DenseMap<std::pair<mlir::Operation *, unsigned>, std::optional<Places>> answers;

  private:
    // is any field written, for all that is known; else the ones that are, added to `places`
    static bool writesAny(mlir_ts::FuncOp callee, unsigned index, int depth, Places &places);
    static bool writesAnyThroughArgument(mlir::Operation *call, mlir::Value argument, int depth, Places &places);
};

// Ownership inference for -mm=own, phases 0 and 1. See
// docs/superpowers/specs/2026-09-24-own-memory-model-design.md, sections 4.2, 10.6, 11 and 12.
//
// A fresh heap value may have at most one owner: one use that takes it - a local's
// declaration, a store into a field, element, global or return slot, an insertion into an
// array, a return - or, with none of those, the temporary itself, which rc gives back with a
// `ts.Release`. That owner's release is then its destroy, and every retain rc planted on the
// way is erased. Owners are counted from the uses themselves, not from rc's retains: rc also
// transfers ownership by *consuming* a value (`__owned_consumed`, a push, a field store),
// which leaves no retain behind to count.
//
// A move is decided by reachability on the affine CFG (spec 4.2 step 3): nothing may use the value
// after its taker, a taker that control comes back to without the value being made again is a
// move on every loop iteration (2.6), and each release the move reaches must be dominated by it
// and is erased. A release the move cannot reach stays - the owner on the paths that did not
// move. A local's release that paths which moved it and paths which did not both reach is placed
// instead on the edges where the latter join the former (spec 30). Anything else is an error at
// its location.
//
// It runs on every function: a `ts.Func`, and the `func.func` the async lowering outlines an
// `await`'s continuation or a `for await` body into, whose arguments are the values it captures.
class OwnershipInferencePass
    : public mlir::PassWrapper<OwnershipInferencePass, mlir::InterfacePass<mlir::FunctionOpInterface>>
{
    // finds the constructor calls as classifyBorrowingObjects does (calleeName)
    friend struct BorrowingConstructorsAnalysis;
    friend struct ParamWritesAnalysis;

  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnershipInferencePass)

    explicit OwnershipInferencePass(bool countsFallback = false, bool report = false)
        : countsFallback(countsFallback), report(report)
    {
    }

    OwnershipInferencePass(const OwnershipInferencePass &other)
        : mlir::PassWrapper<OwnershipInferencePass, mlir::InterfacePass<mlir::FunctionOpInterface>>(other),
          countsFallback(other.countsFallback), report(other.report)
    {
    }

    void runOnOperation() override;

    // The release of a field right before it is refilled, where `loadOp` reads that same field for a literal, with nothing
    // between that could see the field empty (`this.head = { v, next: this.head }`); null for any other read
    static mlir::Operation *literalRefillOf(mlir_ts::LoadOp loadOp);

    mlir::FunctionOpInterface getFunction();

    // false: run it again, with overwriteCounts (its first dry run refused a borrow of that shape)
    bool runOnFunction();

    // A read through an interface's field that a getter may have made (OWN_CELL_READ_ATTR_NAME), whose value and
    // what is borrowed from it stay in its block: a release after their last use, for the getter's path only. One
    // nothing uses - what an assignment `i.f = v` leaves of the place it wrote - goes.
    void releaseCellReads();
    // The returns of the function, where a read through a parameter's interface field put in a `let` that is
    // only read is released (releaseCellReads); none when the read does not reach them all or may leave.
    llvm::SmallVector<mlir::Operation *> localHeldToExits(mlir_ts::LoadOp read);
    // The class of this module that fills an interface's field of this name with accessors, if any.
    llvm::StringRef accessorFiller(llvm::StringRef field);

    // The analysis of one function; true when it passed. In a dry run it erases nothing and strips
    // no facts.
    bool analyze(llvm::SetVector<mlir::Operation *> &toErase);

    // Each analysis starts from nothing this function has not set up again.
    void resetFunctionState();

    // What the ownership operations of one function name, in the order the walk meets them
    // (collectOwnershipOps).
    struct FunctionOps
    {
        // every value some ownership operation names, in the order the walk meets them
        llvm::SetVector<mlir::Value> candidates;
        llvm::SmallVector<mlir::Operation *> retains;
        // reads out of fields and elements, and results that borrow an argument, and what may
        // destroy what they read (spec 2.3, 2.4)
        llvm::SmallVector<mlir::Operation *> placeReads;
        // reads of what a mortal global holds (isGlobalRead)
        llvm::SmallVector<mlir_ts::LoadOp> globalReads;
        // calls whose callee keeps an argument: each such argument moves into the call
        llvm::SmallVector<mlir::Operation *> keepingCalls;
    };

    struct SlotReceiver
    {
        mlir::Operation *retain;
        mlir::Value value;
        mlir_ts::LoadOp load;
    };

    // the receivers of each owning local, or of each parameter this function keeps
    using Receivers = llvm::MapVector<mlir::Value, llvm::SmallVector<SlotReceiver>>;

    // Every op of the function that names an ownership: the values to check, the retains to
    // decide, the reads out of places and globals, the calls that keep an argument, and the drops.
    void collectOwnershipOps(FunctionOps &ops, llvm::SetVector<mlir::Operation *> &toErase);

    // The owner check of each value, then of each read out of a place and of a mortal global. The
    // fresh values proven, whose retains go.
    llvm::DenseSet<mlir::Value> checkOwnershipOps(const FunctionOps &ops, llvm::SetVector<mlir::Operation *> &toErase);

    // Each retain: erased, given to the receivers of an owning local or of a kept parameter, or
    // reported.
    void decideRetains(const FunctionOps &ops, const llvm::DenseSet<mlir::Value> &proven, Receivers &slotReceivers,
                       Receivers &paramReceivers, llvm::SetVector<mlir::Operation *> &toErase);

    // The arguments a callee keeps, given to the receivers of the local or kept parameter they come
    // from.
    void giveKeptArguments(const FunctionOps &ops, Receivers &slotReceivers, Receivers &paramReceivers);

    // The facts were for this pass only.
    void stripFacts();

  private:
    // computes the module's answer with the same class and object tests
    friend struct DescriptorObjectsAnalysis;

    mlir::DominanceInfo *dominance = nullptr;

    // While non-zero, verdicts are tried without reporting: the next verdict gets its turn first.
    unsigned quiet = 0;

    // The dry run (spec 22.3): the whole analysis, but nothing reported and nothing changed. A
    // report it would make is counted in `failures`.
    bool dryRun = false;
    // the second trial run of --own-fallback=count: a dry run that classifies the borrowing `let`s as the real run does
    bool trialRun = false;
    unsigned failures = 0;

    // Whether a report is to be emitted: not under `quietly`'s trial, and not in the dry run, which
    // only counts it - or, with --own-fallback=count, records it (dryRunCapture).
    bool reporting();

    // --own-fallback=count (own rc fallback design, section 3): where the dry run fails, a value it
    // reports keeps every retain and release rc placed for it, and is counted at run time from then
    // on. The invariant this protects: rc's IR is balanced, and every erasure own makes is balanced
    // (a second owner's retain with the releases it pairs with, a move with the source's releases).
    // A counted value keeps its ops as rc placed them, so its owners beyond the first are counted
    // (the word is rc's count minus one: own's first owner holds an implicit share) and the block
    // lives at least as long as own's analysis assumes, never shorter - every fact derived
    // elsewhere stays true.
    bool countsFallback = false;

    // --own-report: after the real run of a function that is built, a remark for each counted retain, string or
    // `any` copy and value made immortal (reportDecisions)
    bool report = false;

    // A diagnostic a report site emitted, kept to be the counted value's warning's notes.
    struct RecordedDiagnostic
    {
        mlir::Location loc;
        std::string message;
        llvm::SmallVector<std::pair<mlir::Location, std::string>> notes;
    };

    struct SubjectScope
    {
        OwnershipInferencePass &pass;
        mlir::Value saved;
        SubjectScope(OwnershipInferencePass &pass, mlir::Value subject) : pass(pass), saved(pass.fn.reportSubject)
        {
            pass.fn.reportSubject = subject;
        }
        ~SubjectScope()
        {
            pass.fn.reportSubject = saved;
        }
    };
    // `reporting()` for a refusal the fallback does not count (beyond tier 1: closures that escape,
    // parameters the callers cannot be told about)
    bool reportingUncounted();
    // --own-fallback=count: is the root (its unit) stored into a closure's capture box here (#1367)?
    bool capturedByClosure(mlir::Value root);
    // a `let` a try, catch or finally declares, hoisted with no initializer and given one value only (#1390)
    bool isHoistedAlias(mlir_ts::VariableOp varOp);
    bool isFieldReadAlias(mlir_ts::VariableOp varOp);
    // --own-fallback=count: does the op take a value read out of an object literal whose box borrows (#1359)?
    bool readsBorrowingLiteral(mlir::Operation *op);
    void disarmReport()
    {
        fn.armedSubject = {};
    }
    // while non-zero, a report refuses a shape by design (collectOwnershipOps' walk, the rest takes,
    // the share checks, a getter's read): never counted, never a counted value's note
    unsigned refusingByDesign = 0;

    // The flag's own: what a site's failure says is decided after the real run (countsFallback).
    void signalPassFailure();

    // The unit a value is counted as: its root, or the slot of a local or a parameter it is read from.
    mlir::Value countedUnitOf(mlir::Value value);
    // ...of what a retain or a release (a local's slot's too) acquires or gives back, or null.
    mlir::Value countedUnitOfOp(mlir::Operation *op);
    // A retain or a release of a counted value (a slot's too).
    bool touchesCounted(mlir::Operation *op);
    // Can `unit` keep rc's ops as they are, its count balanced? Values born owning one share under
    // both models (a `new`, a fresh call's result), reads of a place and borrowed parameters (none
    // under either), owning locals (rc's slot retain is the local's share), and parameters this
    // function keeps (released at its exits, the share the caller moved in). Anything else stays an
    // error.
    bool countable(mlir::Value unit);
    // `unit` and every value its block's rc ops pass between in this function (countedGroup's note), all
    // countable, into `group`; false when one is not.
    bool holdsOnlyMethodValues(mlir::Value slot);
    bool countedGroup(mlir::Value unit, llvm::SetVector<mlir::Value> &group);
    // `new`'s own object made in this function and not counted here (a field take empties it plainly)
    bool isNewMadeHere(mlir::Value object);
    // May an object a value of this static type refers to have a field reachedThroughDescriptor: a
    // class (its storage, its bases' and the module's subclasses'), an object; an interface, `any`,
    // `unknown` or Opaque when any object the module makes or names may (it hides which)
    bool mayHoldDescriptorField(mlir::Type type);
    static bool classMayHoldDescriptorField(mlir::ModuleOp module, mlir_ts::ClassType classType);
    // what a value of this type holds is reached only through a type descriptor (a tagged union's
    // payload, a closure): under own nothing can give it an owner, so it is never counted
    static bool reachedThroughDescriptor(mlir::Type type);
    // A method of a class object taken as a value (`v.get`, the isView case of `ts.ThisSymbolRef` /
    // `ts.ThisVirtualSymbolRef`), or a method read through an interface (`ts.InterfaceSymbolRef` giving the bound method,
    // or a function-typed property's value bound to the interface's object: `ts.CreateBoundFunction` of its `this`),
    // seen through casts (a `hybrid_func` it is stored as): the method value op, or null.
    // --own-fallback=count counts such a value through its object's tag (own fallback method values design)
    static mlir::Operation *methodValueOf(mlir::Value value);
    // does an object of this type (a class or object instance) have a field reachedThroughDescriptor
    static bool holdsDescriptorField(mlir::Type objectType);
    // The value stored into a field right before `read` reads it again: the signature pass's read of
    // the field in place of a local moved into it (TSLANG 47), or null.
    mlir::Value fieldReadPartner(mlir::Value read);
    // After a failed dry run: the values its leftover retains and lent reads belong to, which its
    // reports name, counted (the repair, runOnFunction).
    void countRefusedValues(const llvm::SetVector<mlir::Operation *> &erased);
    // #1245: a call's result handed only to `let`s whose every release the dry run erased (they borrow it)
    bool takenOnlyByLetsReleasingNothing(mlir::Value result, const llvm::SetVector<mlir::Operation *> &erased);
    // the store of a held value into the hidden local holdReadUntilExit made for it
    bool isHoldStore(mlir_ts::StoreOp storeOp);
    // --own-fallback=count (USER RULING 12-11, docs/superpowers/specs/2026-12-11-own-fallback-records-design.md): a
    // borrowing record made here (spec 32's box) that the dry run refused for outliving what it borrows is rc's record:
    // its reports are notes of a warning, and ownCountedRecords gives the box a count of each field it borrowed
    void countRefusedRecords();
    void ownCountedRecords();
    // --own-fallback=count: a captured parameter that is assigned keeps rc's count in its cell (countsParamCell): a
    // counted ts.RetainSlot of the cell on entry, and a cell released as an owning one
    bool countsParamCell(mlir_ts::VariableOp varOp);
    void countParamCells();
    void useOrdinaryVTable(mlir_ts::NewInterfaceOp newInterfaceOp);
    // --own-fallback=count (#1201): a refused group whose locals are declared from or given results calls lend
    // (`let e = nn(p); e = nn(q)`): each such call's result is given a count right after the call, and the group is
    // counted. False, with nothing changed, where the group is refused for any other reason.
    bool countedGroupWithLentResults(mlir::Value unit, llvm::SetVector<mlir::Value> &group);
    // a retain LowerToLLVM would refuse under own (neither erased nor `__own_counted`, no handle's, or a cell's)
    mlir::Operation *leftUncountedRetain();
    // The repair of letsUsedAfterCalls, under plain own and the flag alike
    // (from: the first candidate to decide - those before it were decided by an earlier call)
    void countLetsUsedAfterCalls(llvm::SetVector<mlir::Operation *> &erased, size_t from = 0);
    // The candidates of countLetsUsedAfterCalls from `from` on (a probe or trial run's) that the run took for `let`s that
    // only borrow (localBorrowingLets, borrowsOnly: a walk, a copy of one) kept, the others dropped; whether any is left
    bool keepBorrowingLetsFrom(size_t from);
    mlir::Operation *copyJoinedBranchRead(mlir::Operation *read);
    void countFoldedConstRead(mlir::Operation *read);
    // ...and of a text read whose store became a copy: seen by the run after the copies
    void copyTextReadsFrom(size_t from);
    // --own-fallback=count, where countFoldedConstRead can't say where the read's count goes back (a use in
    // another region, a return before its last use, a holder that keeps it): the read is given a count and held in a
    // hidden local until the read runs again (a loop) or the function's exits, which give it back - the object lives
    // longer than its last use through the read, never shorter (the fallback's invariant); what else keeps it has
    // rc's own count, which stays (countedValues). True when held; a string, an `any`, a function with a `try` are not.
    bool unwindHandlersGiveBack(const llvm::DenseSet<mlir::Block *> &usersBlocks, llvm::DenseSet<mlir::Block *> &passHandlers,
                                bool &tries);
    // unwindHandlersGiveBack for counts of `values`: touched (touchesCount) where each is used, and for a local where it is
    // given a new value, retained or released, or where what is read out of it is. True where the function has no handler.
    bool handlersGiveBackFor(llvm::ArrayRef<mlir::Value> values);
    bool holdReadUntilExit(mlir::Operation *read, bool warn = true);
    void holdRefusedBorrows(const llvm::SetVector<mlir::Operation *> &erased);
    // The real run: a call the signature pass left to inference (OWN_GLOBAL_ARGUMENT_LENT_ATTR_NAME) whose read of a
    // global is not counted across it is refused, with the signature pass's error
    void refuseGlobalArgumentsLent();
    // --own-fallback=count, after the trial run: a `let` that only borrows (classifyLocalBorrowingLets) given a read the
    // trial refused, in a loop that carries it into the next round (a walk of a list cut while it is walked), is
    // counted with its group - rc's ops kept, no borrower made of it. True when one was: the trial runs again.
    bool countWalkingLets();
    // May something after `call` - a call that drops, given the objects `lender` was read through (any such call,
    // when those are not this function's own), or an overwrite under them - free what `lender` reads?
    bool mayFreeLentAfter(mlir::Operation *call, mlir::Value lender);
    // A call's result arrives, in rc's IR, owning the count rc's callee took for the return: rc gives it back
    // where the statement ends, or where the `let` declared from it does. Own's callee lends the result and takes
    // none. Where the result is a counted value's (its rc ops stay, lentRootOf) and one of those releases stays,
    // the count is taken right after the call: left out, a `let` given `k.at(i)` of a counted `k` released the
    // element once more than anything had counted it (mm_fuzz --deep, --own-fallback).
    void addLentResultCounts(const llvm::SetVector<mlir::Operation *> &toErase);
    // `c.next = (c = c.next, null)` of a counted `c`: the object whose field is stored into, held across the
    // store into `c` (after the analysis, runOnFunction).
    void holdFieldObjectsAcrossReassign();
    // A call that keeps a counted value's argument takes one owner of it: a retain of its own before
    // the call (rc's callee retains for what it keeps; own's erases that).
    void retainKeptCountedArguments();
    // The real run: every op of a counted value stays, its retains marked OWN_COUNTED_ATTR_NAME.
    // --own-fallback=count: rc's retain of a counted named const's read, moved to right after the read (namedReadHoists)
    void hoistCountedNamedReads();
    bool literalFieldStore(mlir_ts::StoreOp storeOp);
    bool literalTupleOperand(mlir::Operation *tuple);
    void keepCountedOps(llvm::SetVector<mlir::Operation *> &toErase);
    // an op toErase holds that a counted value keeps (touchesCounted), but not a borrowing record's retain
    bool keptForCounted(mlir::Operation *op);
    void markCountedRetains();
    // One warning per counted value, its recorded error and notes as notes.
    void warnCounted();
    // an object moved into a place in itself (--own-fallback=count): its warning, given only when the function
    // is built, as warnCounted's are; emptied once given
    llvm::SmallVector<mlir::Location> cycleWarnings;
    void warnCycles();
    // the function fails after its real run (with the flag: an error nobody counted; under plain own: any error), so
    // none of its counts is said
    bool functionFails = false;

    // --own-report: a remark for each decision the function's real run left that costs at run time or changes a
    // lifetime without a warning - a counted retain, a string or `any` copy, a value made immortal. Only for a function that is built; nothing from the dry or the trial run.
    void reportDecisions();

    // USER RULING 2026-12-10: a count own makes for a borrow on its own (countLetsUsedAfterCalls, markMergeShares,
    // countUninitializedLets) warns, as --own-fallback=count's do. collectSilentCounts reads what those repairs
    // counted right after them (the ops may be gone after the real run); warnSilentCounts says it once the function
    // is built, but not for a value warnCounted warns about with its report.
    struct SilentCount
    {
        mlir::Location loc;
        std::string message;
        mlir::Value unit;
        std::optional<std::pair<mlir::Location, mlir::Location>> event;
    };
    // (letsFrom, letsOnly: the `let`s used after calls from that one on, and nothing else - a later repair's)
    void collectSilentCounts(size_t letsFrom = 0, bool letsOnly = false);
    void warnSilentCounts();
    // what ended a candidate's borrow, seen by the dry run where it put the candidate in letsUsedAfterCalls: the use
    // after it, and the call or the overwrite (the warning's notes)
    struct SilentCountEvent
    {
        mlir::Location use;
        mlir::Location end;
    };
    void noteSilentCountEvent(mlir::Operation *candidate, mlir::Operation *use, mlir::Operation *end);

    // `op->setAttr(name, unit)`, undone after the dry run when the op did not have it
    void setAttrTracked(mlir::Operation *op, llvm::StringRef name);
    // the op carries the attribute, or this run decided it (setAttrTracked in a dry or trial run)
    bool hasFact(mlir::Operation *op, llvm::StringRef name) const;

    // Strings as values (spec 22.3): each string retain the dry run did not erase is rewritten, where
    // its one use can be found, into a copy for that use.
    void makeStringCopies(const llvm::SetVector<mlir::Operation *> &erased);
    // The calls other than `call` that keep `value` in a parameter, each once for every count they are given it in less
    // the retains of it right before them.
    llvm::SmallVector<mlir::Operation *> otherKeepersOf(mlir::Operation *call, mlir::Value value);
    // `let dir = this.dir; if (turn) dir = rotate(dir); this.dir = normalize(dir);` (TSLANG 66): a `let`
    // borrowing a field, then given a fresh value, the dry run found it could not be assigned. The fresh
    // values go into an owning slot of their own (its holder), released where the `let` is, and the
    // `let` borrows the holder's value: it then holds only borrows (borrowsOnly).
    llvm::SetVector<mlir::Operation *> splitLetCandidates;
    void splitBorrowingLets();
    // Would splitBorrowingLets split `varOp`? Its fresh assignments into `fresh`, the releases at its
    // ways out into `exits`.
    bool splitsLet(mlir_ts::VariableOp varOp, llvm::SmallVectorImpl<mlir_ts::StoreOp> &fresh,
                   llvm::SmallVectorImpl<mlir::Operation *> &exits);
    // The checks of a split `let`'s borrows of its holder's values: none outlives the holder's value
    // nor escapes.
    void checkLetHolders(llvm::SetVector<mlir::Operation *> &toErase);

    // The value a parameter of this function is, when its callers were told this function keeps it
    // or returns a borrow of it (spec 15): copying it would leak what the caller gave up.
    bool borrowsKnownParam(mlir::Value value);

    // Rewrites one string retain into a copy for the use it was made for (spec 22.3), and erases it;
    // false, leaving it for the real run to report, where there is no single such use in its block,
    // or the value is not a string or is a known parameter's (spec 22.4). Its use walk is takerOf's
    // without the twinReadAfter fallback: a retain whose value has no use of its own is not copied,
    // so its error stays.
    bool copyForRetain(mlir::Operation *retain);

    // a text retained for a merge that this function gives back (`const t = c ? x : x + 1`, only read): the merge's own (#2843)
    bool isForDroppedMerge(mlir::Operation *retain);

    // ...or one of a kept parameter that is given away again after it (`const k = c ? x : "p" + x; xs.push(x); return k;`)
    bool isForMergeBeforeGiven(mlir::Operation *retain);
    // May what this local holds be what the function returns - read and returned, or handed to
    // another local that may be?
    bool mayBeReturned(mlir_ts::VariableOp varOp);
    // A retain of a tuple `ts.CreateTuple` made from borrowed strings and handles (`[s, shared]`): the
    // strings are copied into it instead, each handle is retained alone, and the retain goes.
    bool copyIntoTuple(mlir_ts::RetainOp retainOp);

    // ---- Closures (spec 2.5, phase 5) ----
    //
    // A closure is `ts.CreateBoundFunction(box, @f) {__owns_capture}`; its box holds a cell for each
    // variable it captures by reference and a copy of each it captures by value. One that does not
    // escape borrows all of it: rc's references for the box go, the box frees itself only
    // (OWN_BORROWS_CAPTURES_ATTR_NAME), and nothing that may run the closure may come after anything
    // it borrows is given back. One that escapes would own all of it, which is not done yet.
    struct Closure
    {
        mlir_ts::CreateBoundFunctionOp op;
        mlir::Value box;
        // each store that fills the box, with the field it fills
        llvm::SmallVector<std::pair<int64_t, mlir_ts::StoreOp>> fills;
        bool hasCells = false;
        // the first use that takes the closure out of this function's hands
        mlir::Operation *escape = nullptr;
        // what may run the closure: calls given it, called through it, or through its box
        llvm::SmallVector<mlir::Operation *> uses;
        // the calls through the box itself, made without the closure value (a folded `const f`)
        llvm::SmallVector<mlir::Operation *> boxUses;
        // where the closure value is given back: its releases, and those of the `let`s holding it
        llvm::SmallVector<mlir::Operation *> ends;
        // rc's references for the box: `ts.RetainCell` of each cell, `ts.Retain` of each copy
        llvm::SmallVector<mlir::Operation *> retains;
        // held by a local that owns nothing (`let f: () => number; f = () => ...`): an alias, so
        // the closure's own releases stay its owner
        bool aliased = false;
        // a generator's box whose state object borrows from the generator's arguments
        // (OWN_BORROWING_FIELDS_ATTR_NAME): a parameter's cell moves in, and the box frees the cell only
        bool borrowsValues = false;
        // copies only, and given to a generator's maker that borrows from it (`.map(f)`): the box
        // borrows its copies, as a box with cells would
        bool borrowsCopies = false;
    };

    bool countableOverwrite(mlir::Operation *end);

    // USER RULING 2026-12-10 (the deferred release removed, what it covered counted): a function whose dry run under
    // plain own refuses a borrow used after this function overwrites, once, the field it borrows from
    // (countableOverwrite) is run again counting as --own-fallback=count counts, per value, with a warning - but only
    // those reports: any other stays an error (the handler takes it as a refusal by design).
    bool overwriteCounts = false;
    unsigned overwriteReport = 0;

    // --own-fallback=count: a function where taking the copies of borrows for borrows (borrowsOnce) leaves something
    // refused is run again without: its copies are owners, which the repairs count. The repairs choose what to count
    // before the borrow of such a copy is checked, and a copy they took for a borrow stayed an error.
    bool copiesCounted = false;
    struct OverwriteReportScope
    {
        OwnershipInferencePass &pass;
        bool shaped;
        unsigned failuresBefore;
        OverwriteReportScope(OwnershipInferencePass &pass, bool shaped)
            : pass(pass), shaped(shaped), failuresBefore(pass.failures)
        {
            pass.overwriteReport += shaped ? 1 : 0;
        }
        ~OverwriteReportScope()
        {
            pass.overwriteReport -= shaped ? 1 : 0;
            if (shaped && pass.dryRun && pass.failures > failuresBefore)
            {
                pass.fn.sawOverwriteRefusal = true;
            }
        }
    };
    // counting as --own-fallback=count does: given by the user, or for this function (overwriteCounts)
    bool countingMode() const
    {
        return countsFallback || overwriteCounts;
    }
    // " (--own-fallback=count)" in a counted value's warning when the flag made the count
    llvm::StringRef fallbackTag() const
    {
        return countsFallback ? " (--own-fallback=count)" : "";
    }

    // Is `kept`, which keeps `value`, the capture of an adapter's box (`.value_adapter.`), `value` a closure?
    bool capturedByAdapter(mlir::Operation *kept, mlir::Value value);
    // A move out of a field of an owning record local, being checked (spec 48): its retain and its
    // taker, which walkBorrowed takes for uses of the borrow and not for keeps
    llvm::SmallPtrSet<mlir::Operation *, 2> takenOps;

    // Finds the closures over cells and what they borrow, before anything else: whether a box's
    // stores are reads or takers depends on it. A closure with copies only keeps what phase 4 does
    // with it - its box owns them, and each copy moves in.
    void classifyClosures();
    bool isBackReference(Closure &closure);
    // An object literal's `.captured` box (its arrows' captures, spec 67): when the literal stays in
    // this function, the box borrows the copies it holds, as a closure that does not escape does
    void classifyLiteralCaptures();

    // The fields of a generator's state object of this type that borrow from its arguments
    // (OWN_BORROWING_FIELDS_ATTR_NAME, the signature pass's), the `.captured` box's first.
    llvm::SmallVector<int32_t> borrowingFieldsOf(mlir::Type recordType);

    // Is this the state object of a generator that says `@keeps` - one that owns its arguments
    // (spec 38; -1 in place of the box in borrowingFieldsOf)?
    bool ownsKeptState(mlir::Type recordType);

    // Is `ref` a field of a generator's state object that only yields (OWN_YIELDED_FIELDS_ATTR_NAME)?
    bool isYieldedField(mlir::Value ref);

    // Is `ref` a field of a generator's state object that borrows (other than the `.captured` box)?
    bool isBorrowingField(mlir::Value ref);

    // A store into a borrowing field holds what it stores without owning it, as a borrowing box's
    // copy does (OWN_CAPTURE_BORROW_ATTR_NAME), and rc's retain for it goes; its release, when the
    // field is overwritten, gives nothing back.
    void classifyBorrowingFields();
    // The arrays a rest parameter is given that only borrow their elements for the call (spec 49):
    // rc's references for the elements go, and the array is released after the call without them.
    void classifyArgumentArrays();
    // An array literal held in a local, made only of reads of places and parameters and only read
    // (TSLANG 55): it borrows its elements while it is used, and its releases are shallow.
    void classifyLocalBorrowingArrays();
    // `const w = a.view(0, 1)` only read borrows the elements it copies (spec 91)
    void classifyArrayViews();
    // `(<T><any>s).f` - a box made of a value it does not own, only cast back and read, borrows it (spec 92)
    void classifyBorrowingBoxes();
    // what may free a value another owns, run between `made` and one of `uses` (spec 91)
    mlir::Operation *freedWhileUsed(mlir::Operation *made, llvm::ArrayRef<mlir::Operation *> uses,
                                    llvm::ArrayRef<mlir::Operation *> ownReleases);
    // An owning `let` given only reads of places and parameters, and assigned at least once
    // (TSLANG 56): each value it is given is a borrow until the next assignment.
    bool borrowsOnly(mlir_ts::VariableOp varOp);
    // Is `value` a read a `let` given it only borrows (borrowsOnly)?
    bool letBorrows(mlir::Value value);
    bool mergeOfPatternDefault(mlir::BlockArgument argument, unsigned depth);
    // The `let` (borrowsOnly) that `user` assigns `value` to - the store itself, or rc's retain right
    // before it - or null.
    mlir_ts::VariableOp borrowingAssignmentOf(mlir::Operation *user, mlir::Value value);
    void classifyLocalBorrowingLets();

    // Is this local, never assigned, declared from a borrow - a place's or a parameter's read, a call's result lent back?
    // A copy of it that is kept nowhere borrows the same (`const y = os[0].m; const x = y; x[0]`, #2414)
    bool borrowsOnce(mlir_ts::VariableOp varOp);

    // Does this function declare a local from one of those (once its dry run refused something)?
    bool copiesBorrow();

    // The owning, uncaptured local `value` reads: through views, and calls whose result borrows their one argument
    static mlir_ts::VariableOp localReadBy(mlir::Value value);
    void noteLocalLetCandidate(mlir::Operation *op, llvm::StringRef name);
    void noteMergedBorrow(mlir::Operation *op);
    void markMergeShares();
    // a call's lent result merged with anything else (`c ? t.l : t.get()`), what `op` takes: noted for a share of its own
    void noteMergedCalls(mlir::Operation *op);
    static mlir::Operation *shareStart(mlir::Value value, mlir::Block *block);
    // a merge's share of `value`: its retain, or the branch that hands it on
    static bool isMergeShareUse(mlir::Operation *user, mlir::Value value);
    static mlir_ts::StoreOp storeAfterRetain(mlir_ts::RetainOp retainOp);
    static mlir_ts::RetainOp retainBeforeStore(mlir_ts::StoreOp storeOp);
    void noteUninitializedLet(mlir::Operation *op);
    // `let x: C;` (rc's default value) or `let v: number[] | string;` (its type's default) declared without a value
    static bool isUninitializedLet(mlir_ts::VariableOp varOp)
    {
        return varOp.getInitializer() && (varOp.getInitializer().getDefiningOp<mlir_ts::DefaultOp>() ||
                                          varOp->hasAttr(UNINITIALIZED_LET_ATTR_NAME));
    }
    void countUninitializedLets();
    // The owning, uncaptured local whose slot `value` reads, other than a parameter's, or null.
    mlir_ts::VariableOp owningLocalReadOf(mlir::Value value);
    // The value a named `const` owns that `value` is, seen through its views (`const a = new L(0)`, folded: the name
    // is the value - OWNED_RESULT_NAMED_ATTR_NAME on it or on the view its declaration made,
    // OWNED_RESULT_NAMED_CALL_ATTR_NAME of a call made direct) - fresh, and released where the const's scope ends;
    // else null.
    mlir::Value namedConstValueOf(mlir::Value value);
    // The `let` of localBorrowingLets that `user` gives `used` to - its declaration, or the store of an assignment -
    // and in `from`, that op; else null.
    mlir_ts::VariableOp localBorrowerGiven(mlir::Operation *user, mlir::Value used, mlir::Operation *&from);
    // Is `user` the declaration of a `let` that only borrows (borrowsOnly, TSLANG 56) from `used`, a read of a
    // parameter's slot (`const p = head; let q = p; q = q.next`) or of another `let` that only borrows: a borrow of what
    // that one borrows, never a move of it.
    bool declaresParameterBorrower(mlir::Operation *user, mlir::Value used);
    // The `let`s that only borrow (localBorrowingLets) given `value`, a named `const`'s: each borrows it up to its
    // next assignment, bounded by the const's release and by whatever takes the value. False (reported) when one is
    // used after that.
    bool borrowedByLocalLets(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase);
    // Does `value` read owning locals other than `self` - one, or a merge of several (and of null)?
    bool readsOwningLocals(mlir::Value value, mlir_ts::VariableOp self);
    // a read of a local that only borrows (a walking `let`, or a candidate for one), through views and lending calls
    bool readsBorrowingLocal(mlir::Value value, mlir_ts::VariableOp self, const llvm::DenseSet<mlir::Operation *> &candidateSet);
    int collectDepth = 0;
    // The `let` of localBorrowingLets that an acquisition gives `value` to - its declaration's
    // `ts.RetainSlot`, or rc's retain right before an assignment - and in `from`, that declaration or
    // assignment; else null.
    mlir_ts::VariableOp localBorrowerOf(mlir::Operation *acquisition, mlir::Operation *&from);

    // Is `ref` a cell read out of the `.captured` box of a generator's state object that borrows:
    // `ts.Load(ts.PropertyRef(ts.Load(ts.PropertyRef(state, captured)), i))`?
    bool isBorrowingCell(mlir::Value ref);

    // Is `ref` a field of the `.captured` box of a generator's state object that borrows:
    // `ts.PropertyRef(ts.Load(ts.PropertyRef(state, captured)), i)`? A field copied in by value holds
    // the caller's value itself, a cell field the caller's cell.
    bool isBorrowingBoxField(mlir::Value ref);

    // What a generator reads out of a borrowing cell or field is the caller's: every use of it must
    // be a borrow - a store into another borrowing field is one (classifyBorrowingFields). A yield of
    // it, a push, a return, a store anywhere else would give the caller's value a second owner, and
    // rc retains nothing for some of these, so nothing else would see it.
    void checkBorrowedReads();

    // A call whose result borrows from its arguments (OWN_RESULT_BOUNDED_ATTR_NAME): a generator over
    // a parameter's block. The result is owned as any fresh value is, but nothing may use it after
    // one of those arguments is given back - released, assigned, or dropped from the place it was
    // read from - and it may not be kept anywhere that could outlive them. Its releases are not
    // uses: the state object's release gives back nothing it borrows.
    void checkBoundedResults();

    // An element taken out (`pop`, `shift`) of a rest parameter the function does not keep (spec 72):
    // a caller's array may only borrow the elements it gives, so what comes out is the caller's. A
    // function that keeps what it takes keeps the parameter, and its callers give the elements up.
    void checkRestTakes();

    // A call to, or a reference to, a function made for an element type it cannot give a second owner
    // (`@sharesElements`, OWN_CANNOT_SHARE_ATTR_NAME, spec 73): `slice` of an Array<Item>.
    void checkCannotShare();
    // a call checkCannotShare refuses is in the function: what it leads to is not reported apart (#2065)
    bool refusesCannotShare();

    // The ends of a capture box given to a call with a bounded result: each release of a closure on
    // it (the box goes with its last), and each end of what a field of it was filled from. Reports
    // and returns false when a use of the result comes after one.
    bool checkBoundedByBox(mlir::Operation *call, mlir::Value box, llvm::ArrayRef<mlir::Operation *> uses,
                           llvm::StringRef name);

    // Every use of a bounded result, through its views, the locals that hold it, and the function
    // and object a call through it is made with. Answers the first use that keeps it - anything
    // that is not a read, a call, a local, or rc's bookkeeping - or null.
    // A store `storedIn` answers true for is a use that keeps nothing past the bound (TSLANG 159: a field of
    // the generator state whose borrowed cells bound the result).
    mlir::Operation *boundedUses(mlir::Value result, llvm::SmallVectorImpl<mlir::Operation *> &uses,
                                 llvm::function_ref<bool(mlir_ts::StoreOp)> storedIn = nullptr);

    // The slot of `next()`'s state parameter a value is read out of through a borrowing field of the state -
    // its box of `this` and the arguments, or a field given only what they hold (`this` in a generator
    // method's step, a parameter of a generator function) - or null.
    mlir::Value borrowedStateSlotOf(mlir::Value value);

    // The same slot for a store into a field of that state (`yield* this.range()`'s delegate slot), or null.
    mlir::Value stateSlotOfField(mlir::Value fieldRef);

    // A generator's maker puts what the generator captures - its parameters, an outer local - into
    // a box, and the box into its state object's `.captured` field: the box of a closure that
    // escapes, with the state object, at that store. There is no closure value, so no use runs it
    // here and nothing calls through it. rc's `ts.RetainCell` of the box is the state object's
    // reference, which moves in with it. A box used any other way is left to the RetainCell error.
    void classifyStateBoxes();

    // `ts.Store(box, ts.PropertyRef(state, i))`, where `state` is a local a `ts.Constant`
    // initializes whose every read fills a block `ts.New` made: a generator's initial state.
    static bool isStoreIntoState(mlir::Operation *user, mlir::Value box);

    // rc's reference for the box's copy of `value`: the retain of it nearest before the store that
    // fills the box, in the same block.
    mlir::Operation *retainBefore(mlir::Value value, mlir::Operation *store);

    // Where a closure value goes: through its views and the owning `let`s that hold it, each use
    // that may run it joins `uses`, and each release `ends`. Answers the first use that takes it
    // anywhere else - returned, stored, kept by a callee, captured - or null. Anything this does
    // not know is such a use.
    mlir::Operation *followClosure(mlir::Value closure, llvm::SmallVectorImpl<mlir::Operation *> &uses,
                                   llvm::SmallVectorImpl<mlir::Operation *> &ends, bool &aliased);
    // how many closures followClosure is following into, each captured by the next (bounded)
    int followClosureDepth = 0;

    // A closure that captures this value borrows it rather than owning it: the value is another closure, one
    // that does not escape (classifyClosures has decided it: closureOf), whatever captures it.
    bool isNonEscapingClosureValue(mlir::Value value);

    // Does a call given this value give it a closure, which may run and touch what its box holds?
    static bool holdsCaptures(mlir::Value value);

    // The verdicts on the closures over cells: an escape is an error; a borrow must not be run after
    // anything it borrows is given back - a cell this function owns at its releases, a copy at its
    // owner's ends. A cell an enclosing closure holds and a parameter end nowhere here; a copy of a
    // read out of a container is bounded by the read's own check, which sees the closure's uses
    // (walkBorrowed).
    void decideClosures(llvm::SetVector<mlir::Operation *> &toErase);

    // Is this the store that moves a cell into the box of a closure that escapes?
    bool movesCellAway(mlir::Operation *op);
    bool escapingCellCounted(Closure &closure, mlir::Value cell, mlir::Operation *move);

    // A closure that escapes owns what its box holds (spec 2.5, phase 5b). Its copies moved in as
    // in phase 4. Each cell moves in where the box takes it: that store is the move, rc's
    // `ts.RetainCell` for it goes, and so does each of the frame's `ts.ReleaseCell`s the move reaches,
    // which it must dominate. Nothing in the frame may use the variable after the move - read it,
    // assign it, capture it again - and the move may not come round a loop to a cell made outside
    // it. A cell that borrows its value (a parameter's) or one an enclosing closure holds has
    // nothing to move. And nothing may call through the box once the closure has gone.
    void decideEscaping(Closure &closure, llvm::SetVector<mlir::Operation *> &toErase);

    // A closure that reads a generator's variable holds the address of a field of the generator, which it
    // borrows (GENERATOR_FIELD_CAPTURE_SUFFIX) - as do an object literal whose methods read one, and a
    // generator made in the generator. Such a value stays in the generator (USER RULING 2026-12-09): it is
    // called, kept in a variable of the generator, or given to a function that does not keep it. Anything
    // else - stored elsewhere, given to a keeper, yielded, returned - could run after the generator is
    // gone, and is an error.
    void checkGeneratorBorrowers();
    // The first use by which `value` leaves the generator, or null.
    mlir::Operation *leavesGenerator(mlir::Value value);
    void reportLeavesGenerator(mlir::Operation *made, mlir::Operation *leaves);

    // A closure that escapes owns what it took a copy of as well: the object a `const` names moves
    // into its box, which gives it back when the closure goes (`c.onTick = null`). A use of the
    // object after the capture read it freed once the closure was gone, so it is an error, as a use
    // of a captured variable is. False, with the error reported, when something uses a copy's
    // object after the closure took it.
    bool checkEscapingCopies(Closure &closure);

    // A captured variable whose value this function does not own - a parameter, `this` - has a cell
    // that borrows the value: the cell's release frees the cell only (OWN_CELL_BORROWS_ATTR_NAME),
    // and nothing may assign the variable, here or in a closure over it, since the old value is the
    // caller's. A variable whose value nobody can be said to own is an error.
    void decideCells();

    // An argument read out of a local is lent to the call, but the arguments are read in order: a
    // later one may give the local a new value before the call takes the first - `g(n, (n = mk(), 0))`,
    // in a conditional argument too - or call a closure that assigns it, when it is captured. The
    // assignment drops the block the argument is, and the callee reads freed memory. rc holds such an
    // argument across the call instead (OwnedReturnConsumptionPass, holdGlobalArguments). A read of a
    // global is checkGlobalRead's, and a store into a place in the local the place borrows' (a field
    // read `g(n.v, (n.v = mk(), 0))`); a store into the local's slot ends `n.v` too.
    void checkArgumentsAssigned();

    // Does a closure built over this captured local assign it (OWN_ASSIGNS_CAPTURES_ATTR_NAME)? Yes too
    // when its cell goes where this does not follow.
    bool closureAssigns(mlir_ts::VariableOp local);

    template <typename F> bool quietly(F check)
    {
        ++quiet;
        auto result = check();
        --quiet;
        return result;
    }

    // Move, else borrow, else error (spec 2.2) for the receivers of one owning local.
    void decideSlot(mlir::Value slot, llvm::ArrayRef<SlotReceiver> receivers, llvm::SetVector<mlir::Operation *> &toErase);

    void decideSlotReceiver(mlir::Value slot, const SlotReceiver &receiver, llvm::StringRef owner,
                            llvm::SetVector<mlir::Operation *> &toErase, bool sole);

    // Receivers of one owning local that each read a value of its own (#528): `h.c = a; a = new C();
    // g.c = a`. An assignment comes between every two of their reads on every path from one to the
    // other, so each is decided alone, as the one receiver of the value it reads. So are receivers
    // no path joins at all, assigned or not: `if (c) return a; return a;` moves `a` once on each
    // way out.
    bool takeValuesOfTheirOwn(mlir::Value slot, llvm::ArrayRef<SlotReceiver> receivers);

    // ---- A kept parameter released where it is not moved (spec 33) ----
    //
    // `return v.x > 2 ? acc : V.plus(acc, v)`: `acc` is kept (OwnershipSignaturePass), so the caller
    // moved it in; the path that returns it moves it out, and the others must release it. So must a
    // callback that only borrows the accumulator its family gives it to keep. MLIRGen made no owner
    // of a parameter, so its releases are put in here, before each way out of the body - a return,
    // a throw that leaves the function - as MLIRGen puts an owning local's. The move's own check then
    // erases those it reaches, and places the release on the edges into the join that did not move
    // it (spec 30), statically: no run-time flag. Unwinding out of the function (a call that throws
    // outside a `try`, a `finally` passed on the way out) gives nothing back: it leaks, as an owning
    // local does there.

    // the releases put in for this run
    llvm::SmallVector<mlir::Operation *> exitReleases;

    // The slot of parameter `index` (isParameterSlot), or null.
    mlir_ts::VariableOp parameterSlot(int32_t index);

    // Is `slot` a parameter this function keeps and releases where it does not move it?
    bool isReleasedParam(mlir::Value slot);

    // Does `value` come from a read of `slot`: computed from one, through any op?
    static bool readsSlot(mlir::Value value, mlir::Value slot, int depth = 0);

    void releaseKeptParamsAtExits();

    // A parameter this function keeps (`__own_params`): its caller moved the argument in, and this
    // function has no release for it, so exactly one taker must move it on, on every way out of
    // the function, and nothing may read it after that.
    void decideParam(mlir::Value slot, llvm::ArrayRef<SlotReceiver> receivers, llvm::SetVector<mlir::Operation *> &toErase);
    bool movesOnExclusivePaths(mlir::Value slot, llvm::ArrayRef<SlotReceiver> receivers, bool released,
                               llvm::SetVector<mlir::Operation *> &toErase);

    // The thrown value, read out of the exception object by a catch's copy thunk (`.eh.copy.*`,
    // which the C++ runtime calls to copy the exception into the catch). rc retains it for the
    // copy; own moves it: the exception object never gives its reference back (a throw hands the
    // thrower's reference to it, and nothing releases it - rc leaks it the same way), and each
    // exception is copied into one catch, since a TypeScript rethrow is a new throw.
    bool isReadOutOfException(mlir::Value value);

    // The read of a parameter this function keeps, through its views. None for anything else.
    mlir_ts::LoadOp keptParamLoadOf(mlir::Value value);

    // More than one receiver of one owning local. Each has to borrow: a borrow pins the owner, so
    // none may move it. A receiver that is not a `let` reports its move error - another
    // receiver's reads come after it - or, if its move alone would pass, that a borrow pins it.
    void decideSlotReceivers(mlir::Value slot, llvm::ArrayRef<SlotReceiver> receivers, llvm::StringRef owner,
                             llvm::SetVector<mlir::Operation *> &toErase);

    // A `let` that could borrow: owning, declared from a value, holding a reference it took
    // itself (a `ts.RetainSlot`, not the value's own consumed one), and not captured. With
    // `consumed`, also one that took over the reference rc thought the value carried: a call's
    // result that turned out to borrow an argument carries none.
    static mlir_ts::VariableOp borrowerOf(mlir::Operation *acquisition, bool consumed = false);

    // tryBorrow for the `let` an acquisition gives a reference: a `ts.Retain` of the value a
    // consuming `let` takes over is that `let`'s, and goes with the borrow; a `ts.RetainSlot` is the
    // `let`'s own bookkeeping already.
    bool borrowWith(mlir_ts::VariableOp borrower, mlir::Operation *acquisition, llvm::ArrayRef<mlir::Operation *> ends,
                    llvm::StringRef owner, llvm::SetVector<mlir::Operation *> &toErase, mlir::Operation *from = nullptr);

    // The owning `let` declared from `value` that takes over its reference, or none.
    static mlir_ts::VariableOp consumingLetOf(mlir::Value value);

    // Where an owning local stops holding its value: each release of its slot and each store
    // into it.
    llvm::SmallVector<mlir::Operation *> slotEnds(mlir::Value slot);

    // Where an owning captured local's cell may stop holding its value, for a `let` that borrows it (#1427): any use
    // but a read, its counts, a change of its array in place, or its store into the box of a closure that does not
    // escape (which borrows it) - its release, an assignment, a closure that escapes taking the cell over. None when a
    // closure assigns it (closureAssigns): any call may then give it another value.
    std::optional<llvm::SmallVector<mlir::Operation *>> capturedCellEnds(mlir_ts::VariableOp cell);

    // `return kept` of an owning captured local (#1432): rc's retain of the read is the value moving out of the cell into
    // the result, when nothing may read the cell after - no other use of it, no closure that may run, no loop back to the
    // read - but its releases, each on a path through the read only. Those then free the cell alone
    // (OWN_CELL_BORROWS_ATTR_NAME), which this marks. A closure over the cell that escapes keeps the error.
    bool movesOutOfCell(mlir::Operation *retain, mlir::Value value);

    // A borrow (spec 2.2, verdict 2): `borrower` takes no reference and gives none back, so its
    // retain and every release of its slot go, and the owner keeps its own. Sound while no use of
    // the borrower can run after any of `ends` - the owner's releases and assignments - and while
    // nothing it holds is kept: not stored, returned, retained or assigned. A path back to a use
    // through the borrower's own declaration is a new borrow, not this one. Reports and returns
    // false otherwise. With `from` (a declaration or an assignment of a `let` that only borrows), only
    // the reads it reaches before another assignment are this borrow's.
    bool tryBorrow(mlir_ts::VariableOp borrower, llvm::ArrayRef<mlir::Operation *> ends, llvm::StringRef owner,
                   llvm::SetVector<mlir::Operation *> &toErase, mlir::Operation *from = nullptr);

    // A use of a borrowed value, and where the value it sees is made again: a path from a release
    // to the use through one of `kills` reaches a new value, not this one. For the borrow's own
    // uses that is the read or the borrowing `let`; for a use through a merge it is the merge's
    // block, and through a local that owns nothing, that local's declaration and assignments.
    struct BorrowUse
    {
        mlir::Operation *op;
        llvm::SmallVector<mlir::Operation *, 2> kills;
        // the function value an indirect call goes through: read when the call starts, not while
        // the callee runs
        bool callee = false;
        // where the local the use reads through takes the borrow (its declaration, or the assignment
        // that gives it the read: collectBorrowerUses' `from`); null for a use of the read itself, or
        // where that is not known. A drop the borrow cannot reach from there without a kill comes after
        // the local holds something else (TSLANG 56)
        mlir::Operation *start = nullptr;
        // the read of that local's slot the use is made of: a value read before the local is given
        // something else still holds the borrow wherever it is used after
        mlir::Operation *via = nullptr;
        // the borrowing record (its box) the use reads the borrow through, a field of it (spec 32): a report of the use is
        // the record's, which --own-fallback=count counts as rc's record (countRefusedRecords, #1305)
        mlir::Operation *record = nullptr;
    };

    // A borrowing `let`'s slot: each read, and everything it leads to (walkBorrowed), joins
    // `uses`, made again at `kills`; its `ts.RetainSlot` and `ts.ReleaseSlot`s are `bookkeeping`,
    // which a borrow erases. Answers the first use that would keep what the slot holds - an
    // assignment, or anything else that is not a read - or null. For a `let` given only borrows
    // (borrowsOnly, TSLANG 56) its assignments end each borrow, and with `from` (the store of the
    // value: the declaration or an assignment) only the reads it reaches before one are its uses.
    mlir::Operation *collectBorrowerUses(mlir_ts::VariableOp borrower, llvm::ArrayRef<mlir::Operation *> kills,
                                         llvm::SmallVectorImpl<BorrowUse> &uses,
                                         llvm::SmallVectorImpl<mlir::Operation *> &bookkeeping, mlir::Operation *from = nullptr);

    // (not the store that declares a local of a `try`: declarationStoreOf)
    static bool isAssignmentOf(mlir::Operation *op, mlir_ts::VariableOp varOp);

    // A local declared in a `try`, a catch or a finally clause is declared without a value at the function's start (its
    // cleanup releases it) and given its value by a store where it was declared: that store, or null for any other local
    static mlir_ts::StoreOp declarationStoreOf(mlir_ts::VariableOp varOp);
    // What gives a local its first value where it is declared: that store, or the local itself
    static mlir::Operation *declarationOf(mlir_ts::VariableOp varOp);
    // ...and that value, or null
    static mlir::Value declaredValueOf(mlir_ts::VariableOp varOp);

    // What `use` hands the very value it uses on to, as that value: a cast or a view of it, the
    // argument of the block a branch passes it to (a merge: `a ?? b`) or the `arith.select` that
    // chooses it (the merge folded: `c ? h : h2`), or the reads of a local
    // that owns nothing and is assigned it (`for (x of arr)` into an outer `let x`). Answers
    // whether the use is one of those, even where nothing comes out of it. Where the value lands
    // somewhere that is replaced - a block argument, a local - `renewedAt` gets what replaces it:
    // the block's entry, the local's declaration (when it has an initializer: `let l!: V` stores
    // nothing, and in a loop the slot keeps the last round's value) and assignments.
    bool passesOn(mlir::OpOperand &use, llvm::SmallVectorImpl<mlir::Value> &values,
                         llvm::SmallVectorImpl<mlir::Operation *> *renewedAt = nullptr);

    // Where a borrowed value goes. Every use of it, and of what it produces that may still point
    // into the block, joins `uses`, made again at `kills`. The value itself - through what passesOn
    // hands it on to - must not be kept anywhere; what it produces - a field reference, a value
    // loaded through one, a bound method, a catch clause's non-owning local - still points into
    // the borrowed block, so each of its uses is a use of the borrow too. A value that cannot point
    // anywhere (a number, a boolean) ends the walk. Where passesOn hands the value to something
    // that is replaced, the uses beyond are made again where it is replaced instead; the op that
    // hands it on is itself a use, bounded by `kills`. `isBorrower` accepts a use of the value
    // itself that the caller follows on its own (a borrowing `let`), made again at the kills it is
    // given. Answers the first use that would keep the value.
    //
    // `keeping` names what rc planted around a borrow that it took for an owner and that goes
    // with it: the temporary release of a result that borrows an argument (the start's, or that of
    // a call it is passed to, which is a borrow of it too), and, in a function whose result
    // borrows this very value's parameter, the retain rc made for the caller. Those join
    // `bookkeeping`, not `uses`, and the return itself is a use, not a keep.
    struct Keeping
    {
        // no default member initializers: GCC rejects them in a default argument of the class
        // that encloses the struct
        llvm::SmallVectorImpl<mlir::Operation *> *bookkeeping;
        bool returns;
    };

    mlir::Operation *walkBorrowed(
        mlir::Value start, llvm::ArrayRef<mlir::Operation *> kills, llvm::SmallVectorImpl<BorrowUse> &uses,
        llvm::function_ref<bool(mlir::Operation *, llvm::ArrayRef<mlir::Operation *>)> isBorrower = nullptr,
        Keeping keeping = Keeping{nullptr, false}, bool countedHandle = false, bool startBorrowed = true);

    // Whether a call hands back a block of the caller's own, which points into nothing it was given:
    // walkBorrowed then ends a borrow's walk at the call (the call itself is still a use for as long
    // as it runs). Never a generator's state that borrows its arguments (`__own_result_bounded`).
    // - A call known to make its result (`__own_fresh_result`: an iterator's `next()`, a field that
    //   only ever holds one function, another own module's `..new`) - the `{value, done}` record of
    //   `it.next()` points nowhere into `it`, and what it does after its next call cannot be a use of
    //   the method read out of `it`.
    // - A direct call of a function this module defines (isFresh): its result points into nothing it
    //   was given but what its facts name - a borrow of an argument (`__own_result_borrows`, never
    //   fresh), a borrowing record (isFresh, but bounded by what it borrows), a generator's state
    //   that borrows its arguments - and a body whose callers cannot all know such a fact is an
    //   error. `getPoint(x, scene.camera)` makes a new vector: a call after it that may destroy
    //   `scene.camera` does not end that vector (spec 34).
    static bool callResultIsOwn(mlir::Operation *call);

    // Is this what an indirect call goes through: its callee value, or, for a method read out of
    // a field of an object (`o.m()`, `m` a field holding a function), the object it is bound to,
    // which is the container of what was read, not what was borrowed. A method of a class bound
    // to a borrowed instance (`h.c.m()`) is not one: its `this` is the borrow.
    static bool isCalleeOperand(mlir::OpOperand &use);

    // ---- Borrowing records (spec 32) ----
    //
    // An object literal boxed as an interface that holds values it does not own - `this`, a parameter,
    // a field read, an owning `let`'s value, a captured variable's - beside fresh values, which move
    // in. The signature pass marked its box (OWN_RECORD_BORROWED_FIELDS_ATTR_NAME): its release frees
    // the box and the fields it owns, and leaves the others to their owners. So the box has one owner
    // like any fresh block - the box's own check - and what it borrows bounds every use of it: a read
    // out of a place is checked with the record's uses as its own (walkBorrowed), a local's value
    // against the local's ends, a captured variable's against whatever may assign it. Returned, the
    // record is the caller's to own and to bound (checkRecordResults), which the function's facts
    // must say. Stored anywhere else that may outlive what it borrows, it is an error.
    struct RecordWalk
    {
        llvm::SmallVector<BorrowUse> uses;
        // the first use that would keep the record itself: a store into a place, a callee that keeps
        // it, a capture
        mlir::Operation *kept = nullptr;
        llvm::SmallVector<mlir::Operation *> returns;
    };

    struct BorrowedField
    {
        mlir_ts::StoreOp store;
        RecordFieldSource source;
    };

    struct BorrowingRecord
    {
        // null for an unboxed record (spec 36), whose `reads` of `local` are the record
        mlir_ts::NewOp box;
        mlir_ts::VariableOp local;
        llvm::SmallVector<mlir::Value> interfaces;
        llvm::SmallVector<mlir::Value> reads;
        llvm::SmallVector<BorrowedField> borrowed;
        RecordWalk walk;
    };

    // A borrowing object (USER RULING 11-29, TSLANG 228): `new C(b)` of a class whose constructor keeps `b` only in a
    // field nothing else writes or takes, `b` a value this function does not own (a place read, a parameter, a
    // borrowing local), and the object kept nowhere (walkRecord): the object borrows what the field holds, for as
    // long as it is used, and its end leaves the field to its owner (OWN_BORROWED_OBJECT_FIELDS_ATTR_NAME on the
    // `new`, UnwindReleasePass). The constructor call -> the object's uses, which are the borrow's too
    // (walkBorrowed); and rc's retain for the argument, if any, which goes.
    struct BorrowingObject
    {
        mlir_ts::NewOp object;
        llvm::SmallVector<int32_t> fields;
        // the constructor's arguments it borrows, one for each field
        llvm::SmallVector<mlir::Value> borrowedArgs;
        RecordWalk walk;
    };

    // (borrowingConstructorField, fieldGivenAwayElsewhere: OwnershipFacts.h)
    void classifyBorrowingObjects();

    // Can a value of this type point into a heap block - a reference into one, a block of its own,
    // or a method bound to one? A number or a boolean read out of a borrowed block cannot.
    bool mayPointInto(mlir::Value value);

    // The borrowing record built in `varOp` (classifyRecords), or null.
    BorrowingRecord *borrowingRecordOf(mlir_ts::VariableOp varOp);

    // The boxes the signature pass marked as borrowing records, where every field still holds what it
    // was marked for: a borrowed field a value this pass bounds (recordFieldSource), any other one a
    // fresh value or nothing. A store into a borrowed field takes nothing, and whatever uses the record
    // reads what it stored (walkBorrowed, through recordStoreUses). A box that is not what it was
    // marked for is left to the record's retain, which is then an error.
    void classifyRecords();

    // Every use of a borrowing record (spec 32), and of what is read out of it - each may read what
    // the record borrows - through its views, merges, and the locals that hold it, made again at
    // `kills`. Its own retains and releases are the box's, which its own check decides. The record
    // itself is `kept` when it is stored anywhere but a local, given to a callee that keeps it, or
    // captured; returned, it is in `returns`. A call given it hands back its own block, unless that
    // is a borrowing record that holds it, whose uses are then this one's as well.
    // (`borrowing`: a borrowing object, TSLANG 228 - only a write of a field it borrows keeps it, here or in a callee; its
    // other fields, its vtable among them, are its own)
    void walkRecord(llvm::ArrayRef<mlir::Value> starts, llvm::ArrayRef<mlir::Operation *> kills, RecordWalk &walk,
                    const BorrowingObject *borrowing = nullptr);

    // The fields the callee of `call`, its callees' drops unknown, writes through the parameter `argument` is given to; none
    // when it may write any
    std::optional<ParamWritesAnalysis::Places> placesWrittenThroughArgument(mlir::Operation *call, mlir::Value argument);

    // The name the record goes by: the local that holds it, or a folded `const`'s.
    llvm::StringRef recordName(mlir::Value value);

    // What a borrowed field holds, for an error: `'ray'`, `'this.pos'`, `'livec'`, ...
    std::string describeRecordSource(BorrowedField field);

    // A record this function makes (spec 32): kept, it is an error; returned, each field it borrows
    // must be a parameter's that this function's facts lend (`__own_result_record`), so that its
    // callers bound it; and no use of it may come after what a field borrows may be released or
    // overwritten - an owning local's ends, and whatever may assign a captured variable. A parameter
    // and `this` are the caller's for the whole call; a read out of a place has the record's uses as
    // its own (checkPlaceRead).
    void checkBorrowingRecords();

    // ---- Unboxed records (spec 36) ----
    //
    // A tuple that holds borrows and owns nothing (OWN_RECORD_UNBOXED_FIELDS_ATTR_NAME where it is made,
    // OWN_RESULT_RECORD_UNBOXED_ATTR_NAME on a call that returns one) is a record the way a box is - its
    // uses bounded by what it borrows, moved into the locals that hold it - but there is nothing to give
    // back: rc's retains and releases of it, and of the locals that hold only such records (or nothing
    // at all), are erased, whatever the moves decided.
    enum class UnboxedFlow
    {
        None,    // no unboxed record
        Unboxed, // unboxed records only, or values that hold no block
        Mixed,   // an unboxed record beside a value that owns a block, or a counted one beside one that is not
        Counted  // unboxed records --own-fallback=count counts as rc's (countRefusedRecords) only: rc's counts kept
    };

    // What `value` is, through its views, merges and the owning locals that hold it.
    UnboxedFlow unboxedRecordFlow(mlir::Value value);

    // ...and what an owning local holds: its initializer and every value stored into it.
    UnboxedFlow unboxedRecordSlotFlow(mlir_ts::VariableOp varOp);

    // Erases the counting of every unboxed record; a local or a merge that holds one beside a value it
    // owns is an error (its release could not tell them apart).
    void dropUnboxedRecordCounts(llvm::SetVector<mlir::Operation *> &toErase);

    // A call whose result is a borrowing record (OWN_RESULT_RECORD_ATTR_NAME, spec 32): the box is
    // this function's to own - it is fresh, and its own check decides its moves and releases - but
    // it may hold a borrow of each argument the facts name, as a call's result that borrows them
    // does (checkPlaceRead): somewhere under each. So no use of it, through the locals it moves
    // into, may come after one of those arguments may be released or overwritten, and it may not be
    // kept. Returned, the arguments must be parameters this function's own facts lend. Its releases
    // are not uses: they free only what the record owns.
    void checkRecordResults();

    // ---- Reads out of containers (spec 2.3, phase 3) ----
    //
    // `h.c` and `arr[i]` read a value the container owns. Such a read is a borrow: it may not be
    // kept, and none of its uses - nor any use of what it produces - may run after something that
    // may destroy it (spec 2.2's dropping mutations): an overwrite of a place on the way from the
    // read up to its root, an array op that removes elements, an end of the root itself, or a call
    // that may reach the root. A path back to a use through the read itself is a new borrow.

    // A read of a heap value out of a field or an element, or a call whose result borrows an
    // argument (spec 2.4, phase 4), seen through its views. Null for anything else.
    mlir::Operation *placeReadOf(mlir::Value value);

    // How a handle read out of a place is used (spec 23.3), seen through casts, merges and locals
    // that own nothing. Every use is classified, and nothing falls through (Ruling 9):
    // - `counted`: a receiver that takes a count rc made for that very use
    //   (isCountedHandleReceiver) - a store, a push or an unshift, `new Shared`, an array
    //   literal's element, a return, an `any` box, or an owning local's initializer;
    // - passed on: a cast or a view that is still a handle, a merge, a local that owns nothing -
    //   whose own uses are classified in turn;
    // - `borrowed`: everything else. A use that reads through the place (`f(p, p.child)`, a
    //   `.value` read, `Shared.count`), and every use that is neither of the above: a tuple's
    //   element, an object literal's field, a capture, a `yield`, a receiver rc made no retain
    //   for, any op not named here. The read is then a borrow, and tenure-checked
    //   (checkPlaceRead).
    // rc's retains count for nothing on their own: each is the count of the receiver right after
    // it. `cur = cur.value.next` is counted only.
    struct HandleReadUses
    {
        bool counted;
        bool borrowed;
    };

    HandleReadUses handleReadUses(mlir::Value value);

    // A handle read out of a place that rc gives a count of its own is a counted copy, not a borrow
    // (spec 23.3) - but only when every use of it is one rc counts (Ruling 7), and a use that is
    // not known to be one is not (Ruling 9). A read with one use that reads through the place as
    // well (`f(p, q, q.child = p.child)`), or that keeps it with no count (`[(q.child = p.child),
    // 1]`), is a borrow, and that use is tenure-checked; the counted uses are copies
    // (checkPlaceRead).
    bool isCountedHandleRead(mlir::Value value);

    // A use that gives a handle an owner rc counts, with rc's retain for that very use: rc's
    // retain itself, a store into a field, an element, a global, an owning local or the result
    // slot (a return) that rc retained for (countedStoreRetain); a push or an unshift, `new
    // Shared`, an array literal's element, an `any` box, a `ts.ReturnVal`, each right after rc's
    // retain of what it takes (retainedRightBefore); or the initializer of an owning local, which
    // takes a count of its own (`ts.RetainSlot`). Any of them without its retain is not one: it
    // keeps the read without a count (`{ s: (q.child = p.child) }`'s field).
    static bool isCountedHandleReceiver(mlir::Operation *user, mlir::Value value);

    // A use that passesOn hands on but that takes the value: a return's store into the function's
    // result slot (isResultSlot), and a cast that boxes it into `any`.
    static bool isHandOff(mlir::Operation *user, mlir::Value value);

    // A return or an `any` box of a handle that rc counts (walkBorrowed).
    static bool isCountedHandOff(mlir::Operation *user, mlir::Value value);

    // rc's retains for what `op` takes: MLIRGen puts them in a row right before it
    // (mlirGenRetainCaptured, retainInsertedElements), one for each operand it does not take
    // over. Answers whether that row retains `value` once for each time `operands` hold it. A
    // retain is right before one op only, so no other receiver can count it as well.
    static bool retainedRightBefore(mlir::Operation *op, mlir::ValueRange operands, mlir::Value value);

    // The releases of the old value that rc's counted stores of a handle read make: `ts.Retain` of
    // the value, `ts.ReleaseSlot` of the slot, `ts.Store` of the value into it, in a row. Seen
    // through the read's casts, merges and locals that own nothing, as handleReadUses sees it.
    void collectCountedStoreReleases(mlir::Value value, llvm::SmallPtrSetImpl<mlir::Operation *> &releases);

    // rc's retain for a store of a value, when it made one: `ts.Retain` of the value right before
    // the store, or before the `ts.ReleaseSlot` of the old value right before it -
    // `Retain(v)`, [`ReleaseSlot(slot)`], `Store(v, slot)`. A return's store into the result
    // slot comes after the scope exit's releases of the frame's locals and their slots:
    // `Retain(v)`, [`Release(..)`, `ReleaseSlot(..)`...], `Store(v, result)`. Null for a store rc
    // counts nothing for.
    static mlir::Operation *countedStoreRetain(mlir_ts::StoreOp storeOp);

    // The call a value is the result of, when that result is a plain borrow of an argument. A borrowing
    // record (spec 32) is not one: the caller owns the box (checkRecordResults).
    static mlir::Operation *borrowingCall(mlir::Value value);

    // A merge every way into which brings such a call's result: `c ? t.a() : t.b()` of two methods that each
    // return a borrow (TSLANG 245). rc's release of the merge is its bookkeeping, as one of the call's is.
    static bool mergeOfBorrowingCalls(mlir::Value value);

    // The places from a read up to its roots, and the roots: the values the function reached the
    // first container through. A container reached through a merge (`(c ? a : b).x`) has a root
    // on each way in.
    struct Chain
    {
        enum Kind
        {
            Slot,    // an owning local, or a value-type local reached by reference
            Owned,   // a value this function made
            NotOwned // a parameter, `this`, a global, anything else
        };

        // a field's position and reference type; an element is position -1, a handle's payload
        // (`s.value`) is SharedValue, a field reached through an interface is InterfaceField: its
        // position in the object is not known here (spec 28)
        llvm::SmallVector<std::pair<int64_t, mlir::Type>> places;
        // beside each place, the class storage its field is declared in (fieldOwnerStorage); null where not known
        llvm::SmallVector<mlir::Type> placeClasses;
        void addPlace(std::pair<int64_t, mlir::Type> place, mlir::Type fieldClass = {})
        {
            places.push_back(place);
            placeClasses.push_back(fieldClass);
        }

        static constexpr int64_t SharedValue = -2;
        static constexpr int64_t InterfaceField = OWN_INTERFACE_FIELD_POSITION;
        llvm::SmallVector<std::pair<mlir::Value, Kind>> roots;
        // The roots that are handles - what a `s.value` was read through - each also NotOwned
        // among `roots` (spec 23.3). Known from the op, not the root's type: a view may hide it.
        llvm::SmallVector<mlir::Value> handles;
        // Somewhere under a root, but where is not known: a result that borrows an argument may
        // be any field or element under it. Every overwrite and every removal drops it.
        bool anyPlace = false;

        bool owned() const
        {
            return llvm::none_of(roots, [](auto &root) { return root.second == NotOwned; });
        }
    };

    // With `place`, the chain of that place itself: where a store into it moves a value (spec 29).
    Chain chainOf(mlir::Operation *read, mlir::Value place = {});
    // A plain borrow that says the places its result is read through (TSLANG 236): those added to `chain`.
    static bool knownResultPlaces(mlir::Operation *call, Chain &chain);

    // Where the roots stop holding what the chain reads: a local's releases and assignments and
    // every declaration or retain that may move it away; a made value's releases and every use
    // that takes it; a global's assignments.
    llvm::SmallVector<mlir::Operation *> rootEnds(const Chain &chain);

    // What a call has to be given to reach a root: the root, and where the root is a local
    // declared from another (a borrow, or a move that left the other dead), that one too.
    static llvm::SmallVector<mlir::Value> rootSources(const Chain &chain);
    // rootSources, and what a source lent by a call was read under: the call's arguments it borrows, as far as the
    // lenders go (`k.at(0)`: `k` too). False where a lender's facts name no argument given.
    bool lentSources(const Chain &chain, llvm::SetVector<mlir::Value> &sources);

    // Everything that may point into what `start` points to: the forward closure over users'
    // results that may point anywhere. A call's result is not followed: the call hands back a
    // value it owns.
    const llvm::DenseSet<mlir::Value> &derivedFrom(mlir::Value start);

    // May this op of the function's drops destroy what the chain reads? An overwrite of a place
    // on it, matched by position and type (two references to one field of one object always
    // agree on both; an unrelated field that happens to agree only adds an error); an array op
    // that removes elements of the type of an element on it; a call whose callee may destroy
    // anything (`__own_no_drops`, phase 4) - any such call, for a root this function does not
    // own, since the owner may be a global the callee assigns; else one given something derived
    // from the root that the read did not produce.
    // `borrowed`, when given, is the value the borrow holds in place of the read's result (a value
    // moved into the place, spec 29), and `read` may then be null.
    // Does an overwrite of a place at this position, with this slot type, drop the chain?
    // `fieldClass`: the class storage the overwritten field is declared in, when known - a field of another class is
    // another place, whatever its position and type (#2582).
    bool overwritesChain(int64_t position, mlir::Type slotType, const Chain &chain, mlir::Type fieldClass = {});
    // Is what argument `index` of `call` owns (OWN_DROP_FIELD_OWNERS_ATTR_NAME: its callees overwrite places only under
    // it) apart from the chain? Two values this function does not own may be one (`fill(b, b.names)`), so one of them
    // has to be its own - every root of the chain, or the argument: a new value, or a local nothing assigns or captures
    // that was given one - and neither is made of the other (TSLANG 216).
    bool argumentOwnsApart(mlir::Operation *call, int32_t index, const Chain &chain);

    // Is `value` a call's result lent by its arguments, or a local's that may hold one?
    bool holdsLentResult(mlir::Value value);

    // The borrowing object (TSLANG 228) that `value`, given to `at`, is or is read from; else null
    BorrowingObject *borrowingObjectIn(mlir::Value value, mlir::Operation *at);
    bool storedFromSource(mlir::Value read, mlir::Value source, mlir::Operation *at);
    bool dropsChain(mlir::Operation *drop, const Chain &chain, mlir::Operation *read, mlir::Value borrowed = {});

    // Is `read` a stable field (isStableField) of a stable field ... of a parameter nothing assigns, `this`, or
    // an owning local of `chain` that no closure assigns: what no call drops (dropsChain).
    static bool readsStableFieldsOfHeldRoot(mlir::Operation *read, const Chain &chain);

    // Is `read` a field of a generator's state - a local of its body, the iterator a for-of keeps -
    // read off the state its method runs on? Only the generator's own methods write such a field, and
    // none of them runs again while one does: no call from there drops it, though through the
    // `Generator` interface the call may be any generator's `next()`, this one's too (TSLANG 189).
    // Not `next`, `return`, `throw`, which the interface lets anyone assign, nor the captured box.
    static bool readsRunningGeneratorState(mlir::Operation *read);
    mlir::Operation *generatorMakerOf(mlir::Value value);
    // ...and is `field` such a field, of the state the method runs on?
    static bool isRunningGeneratorStateField(mlir_ts::PropertyRefOp field);

    // A read out of a container is a borrow of it (spec 2.3), and so is a `let` declared from one:
    // its retain and releases go when the check passes, as for any borrowing `let` (phase 2).
    // Reports and returns false when the read is kept, or used after something that may destroy
    // it.
    bool checkPlaceRead(mlir::Operation *read, llvm::SetVector<mlir::Operation *> &toErase);

    // A move out of a field of an owning local that holds a record (spec 48): rc's retain of what
    // is read, the one taker that keeps it, and the field, which the move leaves empty.
    struct FieldTake
    {
        mlir::Operation *retain = nullptr;
        mlir::Operation *taker = nullptr;
        mlir::Value field;
        mlir_ts::VariableOp slot;
        // a field of a temporary (spec 63): the temporary's release, before which the field is emptied
        mlir::Operation *release = nullptr;
        // a field of an object a `const` names (spec 64): emptied right at the read
        bool emptyAtRead = false;
    };

    // Is `kept`, what keeps the borrow `read` (a read of a field of an owning record local), one
    // move of it into a container: rc's retain and a push, a store into a place or a kept argument?
    bool fieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take);

    // ...made once for each value read, with nothing using the borrow after it, and nothing reading
    // the field or the record before the local ends?
    bool fieldTakeHolds(mlir::Operation *read, const FieldTake &take, llvm::ArrayRef<BorrowUse> uses);
    // Is `kept` rc's retain of `read`, a read of a field of a call's own result released as a
    // temporary right after, with nothing else reading that field (spec 63)?
    bool temporaryFieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take);
    // ...or of an object a `const` names, `new`'s or a call's own, or an owning `let` given only such
    // objects holds, that nothing sees after the move but its ends, and that is not taken from twice
    // (specs 64, 65)?
    bool namedFieldTakeOf(mlir::Operation *read, mlir::Operation *retain, mlir_ts::PropertyRefOp field, FieldTake &take);
    // ...or is `kept` rc's retain of `read`, a read of a field or an element of any object, whose
    // taker the place is refilled before (spec 77): `[data, this.data] = [this.data, data]`. The
    // refill's release, which would free what was read, hands it over to the taker. `refill` is that
    // release; nothing but reads and stores of locals runs between the read and the taker.
    bool refilledFieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take, mlir::Operation *&refill);
    // ...or is `read` a read of a field of the object a place holds, stored into that very place:
    // `this.head = this.head.next`, `prev.next = prev.next.next`, also through a `const` that names the
    // object. The store's release of the place frees the object, and with it what the field holds:
    // the field is emptied right before the release, and its value is the place's. `take.release` is
    // that release.
    bool splicedFieldTakeOf(mlir::Operation *read, FieldTake &take);
    // ...or is `kept` a call that keeps `read`, a read of a field of a class object, whose result is
    // stored into that same field right after it: `this.head = new Node(v, this.head)`, `t.left =
    // insert(t.left, v)`. The field is given up right before the call (ts.TakeOutOfField), so that
    // nothing the callee does through another way to the object sees the value twice, and the refill's
    // release frees what the field holds then. `take.release` is that release.
    bool calledFieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take);
    // `this.head = { v, next: this.head }`: the read of a field for a literal that refills it takes the value out of the
    // field, as a call's result is the caller's. Before the dry run, which then decides the literal as one made of a
    // call's result.
    void takeFieldsIntoLiterals();
    // Empties `field`, of an object or of the one an interface sees, before what it holds goes to another owner
    static void takeOutOfField(mlir::OpBuilder &builder, mlir::Location location, mlir::Value field);
    // Are `object` and `other` the same object: sameObject, or two reads of one local in a block
    // with no assignment of it and nothing that runs other code between them?
    static bool sameObjectInBlock(mlir::Value object, mlir::Value other);
    // Can `call` be given a copy of `value`, a string read out of a place, in its place (callCopies)?
    static bool copiesInto(mlir::Operation *call, mlir::Value value);
    // Does `store` put `value`, a string read out of a place, into another place with no retain of
    // rc's for it, so that the place can take a copy instead (callCopies)?
    bool storesCopyOf(mlir::Operation *store, mlir::Value value);
    // The outermost of the calls, each handing back a borrow of one argument, that lead from `read` to an
    // operand of `taker` (`ys.push(id(xs[0]))`), or null.
    mlir::Operation *outerBorrowingCallOf(mlir::Operation *taker, mlir::Value read);
    // What `value` is a borrow of through calls that each hand back a borrow of one argument (`id(id(x))`: x),
    // or its root.
    mlir::Value lentRootOf(mlir::Value value);
    // Is `storeOp` an `await`'s store of its value, from the function the async lowering outlined
    // its region into, through the reference to the caller's local the code after the await reads?
    bool isAwaitResultStore(mlir_ts::StoreOp storeOp);

    // A local that holds a borrow through `user`, and the field path under it that holds it (empty:
    // the local's value itself): a store of it into the local, or into a field of the local's value
    // tuple at any depth (an object literal built in place), or the local declared from it.
    struct BorrowHolder
    {
        mlir_ts::VariableOp local;
        llvm::SmallVector<int64_t, 2> path;
    };

    static std::optional<BorrowHolder> borrowHolderOf(mlir::Operation *user);

    // Where the holder is given a new value: the local's declaration when it has an initializer
    // (`let l!: V` stores nothing, and in a loop the slot keeps the last round's value: fix-up
    // re-review N4), and every store into the field path that holds the borrow or into a prefix of
    // it (the whole local, `o.p` for `o.p.v`). A store into a sibling field, or below the path,
    // gives the path no new value.
    static llvm::SmallVector<mlir::Operation *, 4> holderRenewals(BorrowHolder holder);

    // Whether one field path is on the way to the other: a read of either may reach the other's value.
    static bool pathsMeet(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b);

    // A read of what a mortal global holds (spec 25: an immortal one's one store is its
    // initializer): a heap value it owns, not a handle (spec 23.3 counts those).
    bool isGlobalRead(mlir_ts::LoadOp loadOp);

    // Such a read is a borrow of the value the global owns - `const c = K.w` names the read itself,
    // with no retain - and an assignment of the global releases it. So no use of the read, nor of
    // what it produces (walkBorrowed), may run after one in this function. A path back to a use
    // through the read itself is a new read. A call that may assign the global, itself or through
    // its callees, is such an assignment too (follow-up 11: `const c = G; reset(); print(c.x)`); the
    // read given to that call as an argument is #639's. (C1 of the fix-up review: `const c = K.w; K.w = new V(i + 1); print(c.x)` in a loop
    // read the block the assignment freed.)
    //
    // Where the walk meets a keep, the read is either followed into what holds it or rejected -
    // never let go unchecked (fix-up re-review N2: a kept read is not always another check's). A
    // local holds it (borrowHolderOf): an object literal built in place (`const o = { v: c }`,
    // `{ p: { v: K.w } }`), a `let` or a destructured local declared or assigned from it
    // (`let l = o.v`, `let { v } = o`). Every use of that local under the path that holds the borrow
    // - its reads, a copy, a spread (`ts.DeconstructTuple`), what those lead to - is a use of the
    // read, made again only where the local is given a new value (holderRenewals): never at the
    // read, which renews `c` and not `o.v` - a holder declared before a loop keeps the old borrow
    // across the back edge until it is stored again (fix-up re-review N3). The local's own retain
    // and releases are its bookkeeping, which the owner checks decide. A sibling field never given
    // the borrow is not followed. A value made from the borrow and stored into another local makes
    // that one a holder too. Any other keep - a field of an object, an array, a global, a callee
    // that keeps it, a capture, a return - cannot be bounded here and is an error. A string read is
    // copied where it is kept (spec 22), so its keeps are not this check's.
    void checkGlobalRead(mlir_ts::LoadOp read);

    // A borrow read out of a parameter this function keeps, taken before the parameter moves into a
    // new owner (spec 33, review fix): from the move on it is bounded by that owner, as a read through
    // the owner would be (spec 29) - by the owner's ends and the drops of its place after the move.
    // `const inner = p.v; let r = p; r = new N(...); inner.x` reads what the assignment freed. A move
    // into anything that is not such a place (a call that keeps it, a return, a push) ends the borrow
    // there. So do the releases of the parameter's slot (spec 33's exit releases). True when some use
    // of the borrow comes after one of these (`outlives` reported it).
    bool keptParamOutlives(const Chain &chain, llvm::function_ref<bool(mlir::Operation *)> outlives);

    // A parameter, or a view of one (`<C>u`, the payload `ts.Unbox` reads out of an `any`), that
    // this function returns as a borrow (`__own_result_borrows`). rc retained it for the caller,
    // who now takes no reference: the retain goes, and nothing may keep it. The caller's own
    // borrow of the argument bounds it; nothing here can end that but a call, and a call that may
    // is the caller's use of what it passed (spec 2.4, phase 4).
    void checkReturnedParam(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase);

    // `the result of 'first'`, for a call whose result borrows an argument.
    static std::string describeCall(mlir::Operation *call);

    // The function a call names - directly, or the method it calls through a vtable - or empty.
    static std::string calleeName(mlir::Operation *call);

    // `'h.c'`, `'arr[]'`, `'h.c.v'` - or `a field`, `an element` when the root has no name (a
    // temporary, or no --di).
    std::string describePlace(mlir::Value ref);

    std::string pathOf(mlir::Value ref);

    static std::string fieldName(mlir_ts::PropertyRefOp propertyRefOp);

    // The name of a temporary that owns: a folded `const` has no ts.Variable, but under --di it
    // has a ts.DebugVariable, whose location carries the name.
    static llvm::StringRef ownerName(mlir::Value value);

    // A `ts.RetainSlot`'s slot holds its initializer where the retain is. MLIRGen puts the retain at
    // the declaration (takeOwnershipOfLocal), and nothing between the two may write the slot: in
    // their block, no op is given the slot, no call runs, and no op has regions (a store could hide
    // in them). What is stored into the slot later is decided at its own store; this retain takes
    // only the initializer. A captured `let` (a cell) is no different: a closure reaches the cell through
    // `ts.Capture`, which is given the slot, so no closure made before the retain can write it (#1200).
    static bool slotHoldsInitializerAt(mlir::Operation *op);

    // The value a retain acquires: a Retain's operand, or a RetainSlot's variable's initializer,
    // seen through its views. None for a variable with no initializer - its storage was hoisted
    // in front of a try and its value arrives by a store this phase does not follow.
    static mlir::Value retainedValue(mlir::Operation *op);
    // The store that gives a local declared without a value (one in a `try`) its value, right
    // before rc's `retainSlot` of it, when that is the local's one store; null otherwise.
    static mlir_ts::StoreOp slotDeclarationStore(mlir::Operation *retainSlot);
    // ...and the other way round: rc's `ts.RetainSlot` right after such a store, or null.
    static mlir::Operation *declarationRetainOf(mlir::Operation *store);

    // Does a value of this type own a block that a release would destroy?
    bool ownsHeap(mlir::Value value);

    bool ownsHeap(mlir::Location location, mlir::Type type);

    // A tuple read out of a local that a `ts.Constant` initializes, whose owning fields hold what
    // that constant put there - null, a number, an immortal literal - or a fresh value moved in:
    // the initial state a generator's maker copies into its state object, or a record built to be
    // returned (`return {value: new C(), done: false}`, a `yield`'s result). rc's retain of it is
    // its reference for the values moved in, which own moves instead (recordRetainOf).
    bool holdsConstantsOrMoves(mlir::Value value);
    // The reads of record literals a merge chooses between (`c ? { h: new H(1) } : { h: new H(2) }`,
    // through views and nested merges; null and undefined hold nothing). False when any value merged is
    // something else, or there is none.
    static bool mergedRecordReads(mlir::BlockArgument argument, llvm::SmallVectorImpl<mlir_ts::LoadOp> &reads, unsigned depth = 0);
    // The reads of owning `let`s an owning record's fields are given (`return { s, n }`): each moves
    // out of its local at the record's retain.
    llvm::SmallVector<mlir_ts::LoadOp> recordSlotLoads(mlir::Value value, bool keptParams = false);
    // The store of `value` into a field of the record whose retain `retain` is: the move's taker.
    static mlir::Operation *recordStoreOf(mlir::Operation *retain, mlir::Value value);
    // A move of `value` into `taker` that goes through a method of it taken as a value (`h.f = v.get`,
    // a view, isView): that bound value owns the object now, and is marked so
    // (OWN_BOUND_OWNS_OBJECT_ATTR_NAME) - its release frees the object.
    void markBoundMethodsTaking(mlir::Operation *taker, mlir::Value value);

    // rc's one `ts.Retain` of a record local's one read, where the read is only returned: stored
    // into a local that owns nothing and is read only by returns (the result slot), or copied into
    // the box it is given in as an object or an interface (spec 27). It is the reference rc gives
    // each fresh value stored into the record, so it is where they move in. Null for any other
    // record.
    static mlir::Operation *recordRetainOf(mlir_ts::VariableOp varOp);

    // `const b = [...a, ...a]`: MLIRGen builds the array in a local of its own that owns nothing,
    // starting from a fresh one and pushing into it, and reads it once, when it is done, into the
    // owning local it is made for. That local's `ts.RetainSlot` (`retain`) is the reference: the
    // fresh array moves into the builder and then into the owner, and nothing else holds it.
    bool isBuiltArrayRead(mlir::Operation *retain, mlir::Value value);

    // `return [...a]`: the builder of isBuiltArrayRead, read once, when it is done, and returned.
    // The return's `ts.Retain` (`retain`) is the reference the caller gets: the fresh array moves
    // into the builder and then out of the function, and nothing else holds it. The builder's
    // other reads only bind its `push` (`ts.ThisSymbolRef @__array_push`) or are not used. A store
    // into a field is the same move, into a container: `h.c = [...a]`, and a generator's local
    // (`const groups = [...result]`), which is a field of its state object.
    bool isBuiltArrayReturned(mlir::Operation *retain, mlir::Value value);

    // The one `ts.RetainSlot` of a local; null when there are none or several.
    static mlir::Operation *onlyRetainSlotOf(mlir_ts::VariableOp varOp);

    // A local that owns nothing, is never captured, and is read only to be returned.
    static bool isResultSlot(mlir_ts::VariableOp varOp);

    // The record whose field `taker` stores into, and rc's retain that moves the stored value in;
    // null when `taker` is not such a store.
    static mlir::Operation *recordRetainOfStore(mlir::Operation *taker);

    // A string constant cast to `string` is the global itself, which a release skips; so is a read
    // of an immortal global (spec 25).
    static bool isImmortalLiteral(mlir::Value value);

    // A use that reads the value without keeping it. Kept deliberately short: anything not listed
    // is treated as taking the value, which can only turn a program into an error.
    bool isBorrow(mlir::Operation *user, mlir::Value value);

    // A field of a tuple literal built in place (a local with no owner of its own, filled field by
    // field) whose tuple is only read whole into uses that borrow it.
    bool isBorrowedTupleLiteralField(mlir::Value fieldRef);

    // `ts.CreateBoundFunction(ts.Cast(object), method)` split straight back into `ts.GetThis` and
    // `ts.GetMethod` for a call: a method of another module's class - its constructor, when it is
    // built with `new` - called on an object here. It reads the object as `ts.ThisSymbolRef` does
    // for a method of this module; nothing else may use the cast or the bound function, and the
    // object comes out again only as a call's argument, which is a borrow of its own. An
    // interface's `this` (`ts.ExtractInterfaceThis`) is bound so for a call of a function-typed
    // field (`i.toString()` where `toString: () => string`).
    static bool isBoundForCall(mlir::Operation *thisOp);
    static bool boundOnlyCalled(mlir::Value bound, int depth);

    // Is `value` an argument the call's callee keeps?
    static bool isKeptArgument(mlir::Operation *call, mlir::Value value);

    // The moves out of a fresh or unknown SSA value. Each taking use (spec 11.1) is a move:
    //   - nothing else may use the value after it - another taker included - and a taker that
    //     control comes back to without the value being made again is a move on every iteration
    //     of a loop (spec 2.6);
    //   - where the temporary is also released (`__owned_result` rc gives back at block end), the
    //     taker must be one rc gave its own reference (takerAcquires), and each release the move
    //     reaches must be dominated by it - that release then has nothing to give back and is
    //     erased. A release the move cannot reach stays: it is the owner on the other paths.
    // Reports and returns false otherwise.
    bool checkValueMoves(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase);

    // No release of `value` comes after another on any path. Reports and returns false otherwise.
    bool checkReleasedOnce(mlir::Value value);

    // The move verdict for an SSA value (phase 1). Reports and returns false when it is not one.
    bool movesOf(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase);

    // A field taken out of a record value (`ts.ExtractProperty`, `const r = rec(); r.a.x`) only to be
    // read, through any depth of fields: a read of the record, as a field read through a slot is.
    // Collects what reads it, each a read of the record that can come after a move of it.
    bool fieldOnlyRead(mlir::Operation *extract, llvm::SmallVectorImpl<mlir::Operation *> &reads);

    // What takes a field taken out of a record value, through any depth of fields: each use that is not a
    // read. checkValueMoves lets them borrow it when each is a `let` its record's release bounds.
    void fieldTakersOf(mlir::Operation *extract, llvm::SmallVectorImpl<mlir::Operation *> &takers);

    // What a merge of branches makes of `used` (`c ? h : h2`): the result of an `arith.select` it
    // is a choice of, or each block argument a branch passes it as. Empty for any other use.
    static llvm::SmallVector<mlir::Value, 2> mergedValuesOf(mlir::Operation *user, mlir::Value used);

    // Is the merge `user` makes of `used` only a borrow of it - everything the merged value leads
    // to reads it (walkBorrowed), a `let` declared from it included (`let each = c ? h : h2`: its
    // `ts.RetainSlot` and `ts.ReleaseSlot`s go, as a borrowing `let`'s do), and none of that runs
    // after one of `releases`, the value's own ends? Each such read joins `uses`. False when
    // nothing merges it: the merge then takes the value, as any other use that is not a read does.
    bool borrowsThroughMerge(mlir::Operation *user, mlir::Value used, mlir::Operation *definition,
                             llvm::ArrayRef<mlir::Operation *> releases, llvm::SmallVectorImpl<BorrowUse> &uses,
                             llvm::SetVector<mlir::Operation *> &toErase);

    // A call that keeps an argument and is given the same value again through another operand - the
    // value itself, a view of it, something read out of it, another read of its slot (`f(n, n)`,
    // `f(h, n, n.v)` with only the first `n` kept): the callee takes the value while it borrows it
    // through the other operand, and may free it under that borrow, so the other operand is a use
    // after the move (spec 33, review). `sources` are what the moved value is: the value, or every
    // read of the owning slot it came from. The call itself, or null.
    mlir::Operation *callGivenAgain(mlir::Operation *taker, mlir::Value moved, llvm::ArrayRef<mlir::Value> sources);

    // Does control come back round to `taker` without making the value again? Only then is it a
    // move on every iteration of a loop.
    bool takerLoops(mlir::Operation *taker, mlir::Operation *definition);

    // Can control reach `to` after `from` has run, without passing `kill` on the way? `kill` is
    // the source's definition - the producer of an SSA value, or a local's `ts.Variable` - and a
    // path through it is a new value, not this one. Straight-line order within a block, then the
    // CFG from the block's successors; a path back into `from`'s own block reaches every op in it.
    //
    // Ops nested in a region that is not the function body are compared by their ancestors in the
    // body. That answers "reachable" whenever the two share an ancestor, which can only turn a
    // program into an error. (By this pass async bodies and lambdas are functions of their own;
    // after the affine lowering no op of a body holds a region, so the case is kept for safety.)
    bool reachableAfter(mlir::Operation *from, mlir::Operation *to, mlir::Operation *kill);

    // Whether reachableAfter can order `from` and `to` at all: both inside the function body and not
    // one op of it (nested in the same statement). A check whose safe answer is "not reachable" must
    // refuse what it cannot order, where reachableAfter would answer "reachable".
    bool orderedInBody(mlir::Operation *from, mlir::Operation *to);

    // The same, where a path through any of `kills` is a new value. A use that is itself a kill
    // runs after the value is made again.
    bool reachableAfter(mlir::Operation *from, mlir::Operation *to, llvm::ArrayRef<mlir::Operation *> kills);

    // Is the object whose field `fieldRef` addresses (a read of a local) a value that local was given
    // from another local - `let n2 = n` - which is read again after `read`?
    bool aliasReadAfter(mlir::Operation *read, mlir::Value fieldRef);

    // The use that takes `value` for this retain: the declaration a `ts.RetainSlot` belongs to,
    // or the one use of the value, or of a view of it, after a `ts.Retain` that is not a read.
    mlir::Operation *takerOf(mlir::Operation *retain, mlir::Value value);

    // rc reads a place twice for one copy - `.map(f)` boxes its array so - and retains the first
    // read, whose only use is that retain: the read of the same place that follows it in its block,
    // with nothing stored into the place between, is the same value. Null when there is none.
    // The one op that uses `value`, but `--di`'s ts.DebugVariable, which only names it; or null.
    static mlir::Operation *soleUser(mlir::Value value);

    static mlir::Value twinReadAfter(mlir::Operation *retain, mlir::Value value);

    // A move out of an owning local: `let b = a`, `h.c = a`, `return a`. rc read the slot and
    // retained what it read for the receiver; the move erases that retain and every release of
    // the slot the move reaches, which must be dominated by it - or, with `placeReleases`, is
    // placed on the paths that did not move it (spec 30). Any other use of the slot the
    // move reaches - a read, an assignment's own read of it - is a use after the move. Reports and
    // returns false when it is not a move.
    //
    // An assignment the move reaches gives the slot a new value to own (#528): a path through it
    // is a new value, as a path through the declaration is. Its release before the store goes
    // with the move - what the slot held is the receiver's - and the releases only a path through
    // an assignment reaches stay, to destroy the new value.
    bool checkSlotMove(mlir::Operation *retain, mlir::Value value, mlir_ts::LoadOp load,
                       llvm::SetVector<mlir::Operation *> &toErase, bool placeReleases = false);

    // ---- A move on some paths only (spec 30) ----
    //
    // `if (c) { best = v; }`: after the paths join, `v` holds its value on one and a moved one on
    // the other, and its one release there has no single answer. No run-time record of the move is
    // kept (spec 2.2); instead, where nothing uses the value after the join, the release is placed
    // on each edge into the join that did not move it - freeing the value earlier, where it is
    // already dead - and the releases after the join go. Each path frees the value once: through
    // its new owner where it moved, through the edge where it did not.

    // What the slot of an owning local holds at a point: nothing yet or any more (declared later,
    // released), its value, or a value moved out of it. A point some paths reach holding the value
    // and others having moved it is where the paths join.
    enum SlotState : unsigned
    {
        SlotDead = 1,
        SlotLive = 2,
        SlotMoved = 4
    };

    static bool isJoined(unsigned state);

    // A value of this type can point into a block: anything but a number, a boolean, a literal or
    // an empty value.
    static bool carriesPointer(mlir::Type type);

    // A release on an edge into the join that did not move the local's value (spec 30), put in after
    // the analysis.
    struct EdgeRelease
    {
        mlir::Value slot;
        mlir::Block *from;
        unsigned successor;
        mlir::Location loc;
    };

    // The other moves of the local whose move is being decided, each of a value of its own (decideSlot).
    llvm::SmallVector<mlir::Operation *> otherMoves;

    // The use that kept placeOnUnmovedEdges from placing the releases, for the error's note.
    mlir::Operation *joinedUse = nullptr;

    // Can control reach `to` from the start of `start`, without passing `kills` on the way?
    bool reachableFrom(mlir::Block *start, mlir::Operation *to, llvm::ArrayRef<mlir::Operation *> kills);

    // `release`, in an exception handler, is reached from the read at `acquire` only on paths that
    // never come to its `taker`, nor come to it after the taker: the value has not moved there
    // (spec 95).
    bool unmovedInHandler(mlir::Operation *acquire, mlir::Operation *taker, mlir::Operation *release,
                          llvm::ArrayRef<mlir::Operation *> kills);

    // The blocks of an exception handler: from a landing pad to the end of its catch. A release there
    // would be a call inside an exception funclet.
    llvm::SmallPtrSet<mlir::Block *, 8> handlerBlocks();

    // The move at `acquire` out of the owning local `varOp` reaches a release that other paths reach
    // holding the value. Places a release of the slot on every edge into the join that holds the value
    // and has not moved it, and erases every release a moved value reaches - when nothing uses the
    // value, through the slot or through anything read out of it, where the paths have joined. False,
    // with nothing placed or erased, when it cannot.
    // The slot of an owning local through the function (spec 30): its state at the entry and the exit
    // of each block, and before each op of the body.
    struct SlotStates
    {
        llvm::DenseMap<mlir::Block *, unsigned> entry;
        llvm::DenseMap<mlir::Block *, unsigned> exit;
        llvm::DenseMap<mlir::Operation *, unsigned> before;
    };

    // A value moved on some paths only (TSLANG 81): its release, which the move reaches, goes on the
    // edges into what follows the move from the paths that did not move it. Several moves on ways apart (`if (a)
    // x.push(n); else if (b) y.push(n);`, TSLANG 69): what follows any of them, from the paths that moved it on none.
    // `moves` are each move's (acquire point, taker).
    // (a move may be a branch that hands the value to its merge along some of its edges only: moved along those)
    bool valueUnmovedEdges(mlir::Value value, mlir::Operation *definition,
                           llvm::ArrayRef<std::pair<mlir::Operation *, mlir::Operation *>> moves, mlir::Operation *release);
    llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> movesOf(llvm::ArrayRef<mlir::Operation *> takers,
                                                                               mlir::Value value)
    {
        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> moves;
        for (auto *taker : takers)
        {
            moves.push_back({acquirePoint(taker, value), taker});
        }

        return moves;
    }
    bool placeOnUnmovedEdges(mlir_ts::VariableOp varOp, mlir::Operation *acquire, mlir::Operation *retain,
                             mlir::Operation *taker, llvm::ArrayRef<mlir::Operation *> assignments,
                             llvm::SetVector<mlir::Operation *> &toErase);

    // The releases of the slot, when the local, the move, its assignments and its releases are all in
    // the function's body. False when one is not.
    bool slotReleasesInBody(mlir_ts::VariableOp varOp, mlir::Operation *acquire,
                            llvm::ArrayRef<mlir::Operation *> assignments, llvm::SmallVectorImpl<mlir::Operation *> &releases);

    // The slot's state through the function, forward from its entry: assigned, moved at `acquire`,
    // released.
    SlotStates slotStates(mlir_ts::VariableOp varOp, mlir::Operation *acquire, llvm::ArrayRef<mlir::Operation *> assignments,
                          llvm::ArrayRef<mlir::Operation *> releases);

    // Places a release of the slot on every edge into the join that holds the value and has not moved
    // it. False, with nothing placed, when an edge cannot take one, or there is none.
    bool unmovedEdges(mlir_ts::VariableOp varOp, const SlotStates &states, llvm::SmallVectorImpl<EdgeRelease> &placed,
                      llvm::SetVector<mlir::Block *> &releasedInto);

    // Whether nothing uses the value where the paths have joined, or after an edge released it.
    // False, with the use in `joinedUse` where there is one, when the release cannot be placed.
    bool noUseWhereJoined(mlir_ts::VariableOp varOp, mlir::Operation *retain, mlir::Operation *taker,
                          llvm::ArrayRef<mlir::Operation *> assignments, const SlotStates &states,
                          const llvm::SetVector<mlir::Block *> &releasedInto);

    // Puts in the releases placeOnUnmovedEdges decided: at the end of a block that goes only to the
    // join, else in a block of its own on the edge - and the clears clearsOnUnwind decided.
    void placeEdgeReleases();

    // A slot emptied right after the move out of it, put in after the analysis (clearsOnUnwind).
    struct SlotClear
    {
        mlir::Value slot;
        mlir::Operation *after;
    };

    // The move out of `varOp` at `taker` (rc's retain at `acquire`) reaches `release`, in an exception
    // handler, on some paths only: the scope's release on the unwind leg of a block wrapped in a TryOp
    // - an explicit `try`, or on Itanium any block with a typed `catch` - is reached from before the
    // move and after it. No release can go on an unwind edge, but the slot of a hoisted owned local
    // starts null and a release of null does nothing, so emptying the slot right after the move
    // leaves the handler's release with the value only on the paths that did not move it. The op to
    // put the clear after, or null when the slot is not such a local or the move could unwind
    // part-way (a call taking the value, or one between the read and the taker).
    mlir::Operation *clearsOnUnwind(mlir_ts::VariableOp varOp, mlir_ts::LoadOp load, mlir::Operation *acquire,
                                    mlir::Operation *taker, mlir::Operation *release,
                                    const llvm::SmallPtrSet<mlir::Block *, 8> &handler);

    // The move out of the local `varOp` at `taker` leaves it empty, so that its releases can stay for the paths that did
    // not move it: where no place on the edges answers for them all, as several moves on several paths (#2862). The op to
    // put the clear after, or null: a parameter, a captured or borrowing local, one read again after the move, or a move that
    // could unwind part-way.
    mlir::Operation *clearsAtMove(mlir_ts::VariableOp varOp, mlir_ts::LoadOp load, mlir::Operation *acquire,
                                  mlir::Operation *taker);

    // The move out of `varOp` is a `throw` (`catch (x) { e = x; } ... throw e;`, a YieldingFinally's `throw E`), and a
    // release of it - the scope's, at the end of the function or on an unwind leg - is reached past it as well as on paths
    // that did not move the value: a `catch` around the throw goes on to it. Nothing comes back from a throw, so the
    // slot is emptied right after its read and the release frees nothing on the ways past the throw. The op to put the
    // clear after (the read), or null when the slot is captured or the throw could unwind before it takes the value (a
    // call between the read and the throw).
    mlir::Operation *clearsAtThrow(mlir_ts::VariableOp varOp, mlir_ts::LoadOp load, mlir::Operation *acquire,
                                   mlir::Operation *taker);

    // The stores of the assignments to an owning local: rc releases what the slot holds right
    // before it stores the new value (an assignment, and a `var` declaration met again).
    static llvm::SmallVector<mlir::Operation *> slotAssignments(mlir::Value slot);

    // The store that empties a catch variable's slot right after its release (CAUGHT_VALUE_ATTR_NAME: so that a
    // release made again on another way out of the clause frees nothing). Part of the release, not an assignment:
    // counted as one, `throw x` and `e = x` of a caught value read the slot before the slot was "given another
    // value", and were copies - which -mm=own can't make of an `any` holding an object
    static bool isSlotClear(mlir::Operation *op, mlir::Value slot);

    // A use of what `read` returned - directly or through casts - that the move at `taker` can
    // reach, other than the move's own retain and taker. None if there is none. A path back
    // through `read` itself reaches a use of a value read again: the read, met after the move,
    // is the slot's own use to check (around a loop, of a value an assignment stored).
    // `isRead` accepts a use that reads the value through its new owner (spec 29).
    mlir::Operation *readUsedAfter(mlir_ts::LoadOp read, mlir::Operation *retain, mlir::Operation *taker,
                                   mlir::Operation *kill,
                                   llvm::function_ref<bool(mlir::Operation *, mlir::Value)> isRead = nullptr);

    // ---- Reads after a move, through the new owner (spec 29) ----
    //
    // `h.c = c; print(c.x)`, `best = v; s += v.x`: after the move the value is the new owner's, and
    // a read of it through the old name is a borrow of the place it moved into, as a read of
    // `h.c` would be. It is bounded the way checkPlaceRead bounds such a read - by the ends of the
    // place's roots and by the drops that may destroy what the place holds (an overwrite, through an
    // interface view too; a call whose facts may drop; a call given a closure) - on a path from the
    // move to the read on which the value is not made again or moved again.

    // Every use of `value`, through its views, is a read `isRead` accepts. A retain - rc's reference
    // for an owner - is not.
    static bool onlyReadThroughOwner(mlir::Value value, llvm::function_ref<bool(mlir::Operation *, mlir::Value)> isRead);

    // A use that only reads the value: a field, element or length read through it, a method reached
    // through it, a comparison or arithmetic, a print, an assert, a test, or an argument the callee
    // borrows. Anything else - a store, an owning `let`, a keeping call, a return - would be a second
    // owner.
    bool isReadAfterMove(mlir::Operation *user, mlir::Value value);

    // The place a taker moves its value into, as a chain checkPlaceRead would read it: an owning
    // local (a declaration, or an assignment), or a field or element - of a local or a parameter
    // (`this`). False for anything else: a call that keeps it, a push, a return, a global, a
    // captured variable, a handle's payload.
    bool destinationChain(mlir::Operation *taker, Chain &chain);

    // Is `use`, a use of `value` after `taker` moved it, a read through the place it moved into
    // (spec 29)? `made` is where the value is made again (its definition, the local's declaration
    // and assignments). Sound when no path from the move through an end or a drop of the place to
    // the read - or to anything the read produced - makes the value again or moves it again: such a
    // path is the only way the place can stop holding the value before the read.
    bool readsThroughOwner(mlir::Operation *taker, mlir::Value value, mlir::Operation *use,
                           llvm::ArrayRef<mlir::Operation *> made);

    // Where rc takes the receiver's reference: its `ts.Retain` of the value, when that comes
    // first in the taker's block, else the taker itself (a declaration, whose `ts.RetainSlot`
    // follows it). A release between the two - a `return`'s scope exit runs after its retain
    // and before the store into the return slot - is after the move.
    static mlir::Operation *acquirePoint(mlir::Operation *taker, mlir::Value value);

    // Does the branch hand `value`, or a view of it, to the block its `index`th edge leads to?
    static bool edgeCarries(mlir::Operation *terminator, unsigned index, mlir::Value value);

    // Is `taker` a branch that hands `value` on along some of its edges, and not the others (`return c ? s : "";`)?
    static bool movesOnSomeEdges(mlir::Operation *taker, mlir::Value value);

    // Did rc give this taker a reference of its own - a `ts.Retain` of the value in front of it,
    // or the `ts.RetainSlot` of an owning local declared from it? Only then is there a release on
    // the taker's side to give the value back once it has moved. `ts.NewInterface` is a taker to
    // this pass but a view to rc, which retains nothing for it and relies on the instance's own
    // release; moving the instance into it would leave nothing to release it at all.
    static bool takerAcquires(mlir::Operation *taker, mlir::Value value);

    // A branch into a merge (`return set ? n : undefined`) that carries `value`, where rc retains the
    // merged value in its block: that retain is the reference the merge takes, and `value` moves into
    // it on this way in. Only when every way into the merge brings null, undefined, or a fresh value
    // (each moved as this one is): a borrow brought in would be given an owner. The retain, or null.
    static mlir::Operation *mergeRetainOf(mlir::Operation *taker, mlir::Value value);

    // A select of two fresh values (`return set ? n : m`, folded into `arith.select`) that carries
    // `value`, where rc retains the selected value once, in its block: that retain is the reference
    // the select takes, and each value moves into it. The one not selected is released right after
    // it (selectMoves). The retain, or null.
    static mlir::Operation *selectRetainOf(mlir::Operation *taker, mlir::Value value);

    // A value merged from branches (a block argument, through its views) where every way in brings
    // what nothing owns: data (a literal, null), an immortal global's read, or such a merge. It owns
    // nothing either, so a retain of it takes nothing.
    static bool mergeOwnsNothing(mlir::Value value, unsigned depth = 0);

    // The declaration's name survives only as debug metadata (`--di`). At this level MLIRGen's
    // form of it is a NameLoc first inside the location fused with the scope - what LowerToLLVM's
    // preserveTypesForDebugInfo reads - and after that pass it is a DILocalVariable. Without
    // `--di` the error still points at the right place.
    static llvm::StringRef varName(mlir_ts::VariableOp varOp);

    static llvm::StringRef nameAt(mlir::Location location);
    static llvm::StringRef declaredNameAt(mlir::Location location);
    static std::string quotedFunctionName(llvm::StringRef name);

    static llvm::StringRef describe(mlir::Value value);

    // A second reference nobody proved safe. `value` is the value it is to, when the caller knows
    // it; a retain names its own. The shapes this pass recognises get the rule they break (spec
    // 21.2); anything else, the catch-all.
    bool resolvedByShare(mlir::Operation *op);
    void reportSecondReference(mlir::Operation *op, mlir::Value value = {});
    // --own-fallback=count: the retain of an object literal moved into a box that owns its fields, every field holding a
    // parameter's value or a constant - kept, counted, as rc's count of each field
    bool countsLiteralOfParams(mlir::Operation *retain);
    // `value` is read out of a parameter's place (`p.o`, `p.inner.o`, `p[0]`) which holds it until `retain`: no call and
    // no store but into the literal `record` between them
    static bool readOfParamPlaceUntil(mlir::Value value, mlir_ts::VariableOp record, mlir::Operation *retain);

    // The named shapes of a second reference to `root` (spec 21.2). False when it is none of them.
    bool reportShapeOfSecondReference(mlir::Operation *op, mlir::Value root, llvm::StringRef name);

    // The name of parameter `index`, as its slot carries it (under `--di`).
    llvm::StringRef paramName(int index);

    // Is `root`, or a view of it, stored into the result slot?
    static bool isReturned(mlir::Value root);

    // A return that disagrees with one of a borrow of parameter `param` (with -1, with one that
    // borrows nothing): a store into the result slot of a value that holds a block and borrows
    // another parameter or none - or, for -1, borrows a parameter. Null when there is none.
    mlir::Operation *otherReturn(int param);

    // Where the body would have been fine had its callers known a fact about it, say why they
    // cannot.
    void noteLostFacts(mlir::InFlightDiagnostic &diag);

    void reportKeptOnSomePaths(mlir::Operation *move, mlir::Operation *exit, llvm::StringRef name);

    // A handle made into a union whose other members include one that owns a block (spec 23.2):
    // `Shared<T> | string` given a Shared<T>. gc, none and rc accept it.
    void reportHandleInOwningUnion(mlir::Operation *op);

    static std::string printed(mlir::Type type);

    void reportGivenNotOwned(mlir::Operation *call, mlir::Value arg);

    // What an error says about an op that fills a closure's capture box, or retains for it: the
    // captured variable's name (the box's field has it, with or without --di) and where the
    // closure's body first uses it (CAPTURE_USES_ATTR_NAME). For any other op, no name and its own
    // location.
    struct CaptureSite
    {
        std::string name;
        mlir::Location location;
    };

    mlir_ts::StoreOp captureFillOf(mlir::Operation *op);
    CaptureSite captureSiteOf(mlir::Operation *op);
    static std::string namedByCapture(llvm::StringRef name, const CaptureSite &first, const CaptureSite &second);

    void reportUseAfterMove(mlir::Operation *use, mlir::Operation *move, llvm::StringRef name);
    // the move marked OWN_CYCLE_MOVE_ATTR_NAME that comes after `move` and that `use` is (a read
    // feeding it, or an op it dominates), or null
    static mlir::Operation *cycleMoveBefore(mlir::Operation *use, mlir::Operation *move);
    // the ownership cycle a move marked OWN_CYCLE_MOVE_ATTR_NAME closes, reported at the move
    void reportCycleMove(mlir::Operation *cycleMove);

    void reportMovedInLoop(mlir::Operation *move, llvm::StringRef name);

    void reportBorrowOutlives(mlir::Operation *use, mlir::Operation *end, llvm::StringRef name, llvm::StringRef owner);

    // spec 93: "Node.parent" -> "parent"
    static llvm::StringRef weakFieldShortName(llvm::StringRef weakField);
    // spec 93: a @weak field's read given to a call that may free objects (its receiver or an argument)
    void reportWeakFieldCallDrops(mlir::Operation *call, mlir_ts::WeakRefDerefOp read);
    void reportPlaceBorrowOutlives(mlir::Operation *use, mlir::Operation *drop, llvm::StringRef name,
                                   llvm::StringRef place);

    void reportPlaceBorrowerAssigned(mlir::Operation *op, llvm::StringRef name, llvm::StringRef place);

    void reportPlaceBorrowEscapes(mlir::Operation *op, llvm::StringRef name, llvm::StringRef place);
    void reportMovedBorrowingLet(mlir::Operation *taker, llvm::StringRef name);

    void reportMovedWhileBorrowed(mlir::Operation *op, llvm::StringRef owner, llvm::StringRef borrower);

    void reportBorrowEscapes(mlir::Operation *op, llvm::StringRef name, llvm::StringRef owner);

    void reportBorrowerAssigned(mlir::Operation *op, llvm::StringRef name, llvm::StringRef owner);

    void reportEscapingCellNotOwned(mlir::Operation *capture, mlir::Operation *escape, llvm::StringRef why);

    void reportUsedAfterEscapingCapture(mlir::Operation *use, mlir::Operation *capture, llvm::StringRef name, bool counted = false);

    void reportClosureOutlives(mlir::Operation *use, mlir::Operation *end, llvm::StringRef closure,
                               llvm::StringRef captured);

    void reportCaptureNotOwned(mlir::Operation *op, llvm::StringRef captured);

    void reportCapturedParamAssigned(mlir::Operation *op, llvm::StringRef name);

    void reportMovedOnSomePaths(mlir::Operation *move, mlir::Operation *release, llvm::StringRef name,
                                mlir::Operation *usedAt = nullptr);

    // The state of a function's inference is in two structs: RunState, what one run of `analyze` (the dry run, the
    // trial run, the real run) builds and the next starts without (`resetFunctionState`), and FunctionState, what the
    // runs of one function share and the next function starts without (the top of `runOnFunction`). A few of
    // FunctionState's members are cleared again between the runs, by design (`fn.dryRunCapture` after the trial run).
    // The data members of the pass in neither, and why:
    // - countsFallback, report: the pass's options, set once (the copy constructor copies countsFallback).
    // - dryRun, trialRun, overwriteCounts: the mode of the run in progress, set by `runOnFunction` around each run.
    // - quiet, refusingByDesign, overwriteReport, collectDepth, followClosureDepth: counters that nest inside a run
    //   (a scope adds one and takes it back); state reset in the middle of a scope would lose the count.
    // - failures: the errors of the run in progress, set to 0 by `runOnFunction` before the runs that read it.
    // - dominance: the dominance of the function being analysed, set at the start of `analyze` and of the repairs
    //   that need it.
    // - splitLetCandidates: decided between the runs (`splitBorrowingLets`), cleared by `runOnFunction` itself.
    // - cycleWarnings, functionFails: the result of one function, said and cleared by `runOnOperation` around it.
    // - exitReleases, takenOps, joinedUse: scratch of one step of a run, cleared by that step before it starts.
    struct RunState
    {
        // what a dry or trial run decided about an op (setAttrTracked): the op and the attribute's name (hasFact)
        llvm::DenseSet<std::pair<mlir::Operation *, const void *>> facts;
        // What in this function may destroy a value held by a field or an element: an overwrite of a
        // field or an element, an array op that removes elements, a call.
        llvm::SmallVector<mlir::Operation *> drops;
        llvm::SmallVector<EdgeRelease> edgeReleases;
        llvm::SmallVector<SlotClear> slotClears;
        // derivedFrom's answer for each value it was asked about in this function; held by pointer, so
        // an answer stays put while the next one is added
        llvm::DenseMap<mlir::Value, std::shared_ptr<llvm::DenseSet<mlir::Value>>> derivedCache;
        llvm::SmallVector<std::shared_ptr<Closure>> closures;
        // the capture boxes of object literals that borrow what they capture (classifyLiteralCaptures):
        // `uses` only, what reaches the literal
        llvm::SmallVector<std::shared_ptr<Closure>> literalBoxes;
        // ...the object literals whose box borrows what its methods capture (classifyLiteralCaptures): an escape whose
        // heap-owning operands are read out of one stays an error under --own-fallback=count - a count of the literal would keep it past what
        // its box borrows, which is emptied at its end (#1359)
        llvm::DenseSet<mlir::Value> borrowingLiterals;
        // ...the units stored into a closure's capture box, gathered once a run (capturedByClosure, #1367)
        std::optional<llvm::DenseSet<mlir::Value>> closureCapturedUnits;
        // each closure over a cell, by its `ts.CreateBoundFunction`
        llvm::DenseMap<mlir::Operation *, Closure *> closureOf;
        // each generator's capture box, which escapes with its state object (classifyStateBoxes)
        llvm::DenseMap<mlir::Value, Closure *> stateBoxes;
        // rc's retains for stores into borrowing fields, and those fields' releases (classifyBorrowingFields)
        llvm::DenseSet<mlir::Operation *> fieldBorrowRetains;
        llvm::SmallVector<mlir::Operation *> fieldBorrowReleases;
        // the `ts.RetainSlot`s of the `let`s that borrow a merge (borrowsThroughMerge): erased, and
        // decided there
        llvm::DenseSet<mlir::Operation *> mergeBorrowRetains;
        // the `ts.RetainSlot`s of the `let`s declared from a merge of owning locals (TSLANG 58, `const
        // selected = c ? tensor0 : tensor1`): a receiver of each of those locals, which the `let` borrows
        // (decideSlot)
        llvm::DenseSet<mlir::Operation *> mergedSlotRetains;
        // `let b = q; ... b = r;` of owning locals: a `let` given reads of other owning locals (and of
        // places and parameters), assigned at least once, and whose reads nothing keeps. Each value it is
        // given is a borrow of its owner until the next assignment, never a move (borrowsOnly).
        llvm::SmallPtrSet<mlir::Operation *, 4> localBorrowingLets;
        // a copy stored into a borrowing box -> its closure
        llvm::DenseMap<mlir::Operation *, Closure *> captureStores;
        // rc's references for boxes, which the closures decide
        llvm::DenseSet<mlir::Operation *> captureRetains;
        // A string read out of a place, given to a call that may release it (the dry run's): the call
        // gets a copy instead, released after it (spec 22), read -> call; or stored into a place, which
        // owns the copy (spec 50), read -> store
        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> callCopies;
        // `arith.select`s that two fresh values moved into (selectRetainOf): the real run releases the one
        // not selected right after each
        llvm::SmallSetVector<mlir::Operation *, 2> selectMoves;
        llvm::DenseSet<mlir::Value> returnedParams;
        // The stores of splicedFieldTakeOf's takes: each stores a value that is its place's own from then
        // on, so it is no use of the object the value was read out of, which the store's release frees
        llvm::SmallPtrSet<mlir::Operation *, 4> splicedTakers;
        // The parameter this function's result borrows (`__own_result_borrows`), or -1; and the
        // parameters (or views of them) whose rc reference for the caller was already decided.
        int returnsBorrowOf = -1;
        // The parameters this function's result is a borrowing record of (OWN_RESULT_RECORD_ATTR_NAME,
        // spec 32); empty for none.
        llvm::SmallVector<int> returnsRecordOf;
        llvm::SmallVector<std::shared_ptr<BorrowingRecord>> records;
        // a store of a place read into a borrowing record's field -> the record's uses, which are the
        // read's uses too (walkBorrowed)
        llvm::DenseMap<mlir::Operation *, BorrowingRecord *> recordStoreUses;
        // an array literal that only borrows its elements (classifyLocalBorrowingArrays, TSLANG 55) ->
        // its uses, and those of what is read out of it: uses of each element (walkBorrowed)
        llvm::DenseMap<mlir::Operation *, llvm::SmallVector<BorrowUse>> arrayElementUses;
        llvm::SmallVector<std::shared_ptr<BorrowingObject>> borrowingObjects;
        llvm::DenseMap<mlir::Operation *, BorrowingObject *> borrowingObjectCalls;
    };
    RunState run;

    struct FunctionState
    {
        // The blocks of the body reachable from each block, through its successors (reachableAfter with no kills),
        // computed once a block is asked about and dropped at each run (analyze): the repairs between runs add and
        // remove ops. A search per pair was most of the time of a function with hundreds of counted reads (#1384).
        llvm::DenseMap<mlir::Block *, unsigned> blockIndex;
        // (each block's successors, by index: reading them out of the ops was most of a search)
        std::vector<llvm::SmallVector<unsigned, 2>> successorsOf;
        // (keyed by the block and the block a kill is in, null for none: a block with a kill is entered, not passed)
        llvm::DenseMap<std::pair<mlir::Block *, mlir::Block *>, llvm::BitVector> reachableFrom;
        // The `let`s the dry run refused for being assigned or for keeping what they borrow: the only
        // ones classifyLocalBorrowingLets may make borrowers of, in the real run. A `let` today's
        // analysis accepts keeps its moves.
        llvm::SmallPtrSet<mlir::Operation *, 4> localLetCandidates;
        // The counted values of this function: each the unit countedUnitOf gives - the root of a value,
        // or the slot of a local or a parameter whose reads it is - in the order they were found.
        llvm::DenseSet<mlir::Value> countedValues;
        // the object literals whose whole record's retain is the count of each field (countsLiteralOfParams): a store into
        // one takes no count of its own
        llvm::SmallPtrSet<mlir::Operation *, 4> literalsCountedWhole;
        llvm::SmallVector<mlir::Value> countedOrder;
        // the boxes of the borrowing records counted as rc's (countRefusedRecords), and the stores of the fields they
        // borrowed, each given a count after the real run (ownCountedRecords)
        // the reads of a global lent to a call that may give it a new value (checkGlobalRead, --own-fallback=count only):
        // counted as a folded read even as an interface or an object that may be missing (#1252)
        llvm::SmallPtrSet<mlir::Operation *, 4> globalMethodReads;
        llvm::SetVector<mlir::Operation *> countedRecordBoxes;
        llvm::SmallVector<mlir_ts::StoreOp> countedRecordStores;
        // the locals unboxed records counted as rc's are built in (countRefusedRecords): what flows only from them
        // keeps rc's retains and releases (UnboxedFlow::Counted)
        llvm::SmallPtrSet<mlir::Operation *, 4> countedUnboxedLocals;
        // the captured parameters that are assigned, counted in their cells (countsParamCell, the real run)
        llvm::SetVector<mlir_ts::VariableOp> countedParamCells;
        // ...DescriptorObjectsAnalysis's answer, read once per function, when first asked
        std::optional<bool> moduleHoldsDescriptorObjects;
        // the error each counted value's dry run would have reported (the warning's notes)
        llvm::DenseMap<mlir::Value, RecordedDiagnostic> dryRunDiagnostics;
        // what the dry run's report sites emitted, in order, swallowed (the flag only), each with the
        // value it concerns (reportSubject at its `reporting()`), or null
        llvm::SmallVector<std::pair<mlir::Value, RecordedDiagnostic>> dryRunCapture;
        // the first dry run's errors under --own-fallback=count (plain own's), before the trial run records its own
        llvm::SmallVector<std::pair<mlir::Value, RecordedDiagnostic>> plainOwnErrors;
        // the places of reads held until the exit with a warning of their own, said by warnCounted
        llvm::SmallVector<mlir::Location> heldWarnings;
        // the errors the real run raised about a counted value: notes of its warning, not errors, in order
        llvm::SmallVector<std::pair<mlir::Value, RecordedDiagnostic>> countedErrors;
        // the errors of lent call results holdRefusedBorrows could not hold: they stay errors
        llvm::SmallVector<RecordedDiagnostic> unheldErrors;
        // A `let` given a read of a place, used after a call that may free what it reads (the dry run's): the `let` takes a
        // reference of its own - a copy of a string or an `any`, else a count of the object (USER RULING 11-27, TSLANG
        // 219): countLetsUsedAfterCalls
        llvm::SetVector<mlir::Operation *> letsUsedAfterCalls;
        llvm::DenseMap<mlir::Operation *, SilentCountEvent> silentCountEvents;
        llvm::SmallVector<SilentCount> silentCounts;
        // --own-fallback=count: the calls whose lent result a `let` keeps past its lender, given a count of its own right
        // after the call (countLetsUsedAfterCalls) - born owning a share from there, as a fresh result is
        llvm::DenseSet<mlir::Operation *> lentResultsCounted;
        // A release of a field's old value by this function's own assignment (`a.next = null`) that a borrow outlives:
        // whether a borrow it ends may be counted (countableOverwrite, asked once each; overwriteCounts)
        llvm::DenseMap<mlir::Operation *, bool> overwriteChecks;
        // the count holdReadUntilExit takes for its hidden local: never rc's retain of the value for a place that
        // borrows it (retainBefore), which would then erase the hold's count and keep rc's, never given back
        llvm::DenseSet<mlir::Operation *> holdRetains;
        // the values holdReadUntilExit holds to the function's exit (keptForCounted)
        llvm::DenseSet<mlir::Value> heldUnits;
        // the dry run under plain own saw a refusal of that shape (sawOverwriteRefusal), and the report being made now is
        // one (overwriteReport, OverwriteReportScope)
        bool sawOverwriteRefusal = false;
        // --own-fallback=count: the folded `const` reads countFoldedConstRead left as they are, held if the trial fails
        llvm::SmallVector<mlir::Operation *, 4> foldedReadsLeft;
        // rc's retains of borrows on their way into a merge the dry run refused (noteMergedBorrow): the real run keeps them
        // as the merge's shares (OWN_MERGE_SHARE_ATTR_NAME)
        llvm::SetVector<mlir::Operation *> mergeShareRetains;
        // ...and the results of calls that lend them on their way into such a merge, with those merges (noteMergedCalls):
        // rc takes such a result for a value of its own and has no retain for it - markMergeShares makes it
        llvm::SetVector<mlir::Value> mergeShareCalls;
        llvm::DenseSet<mlir::Value> sharedMerges;
        // `let x: C;` declared without a value, refused in the dry run (noteUninitializedLet): counted for the real run
        llvm::SetVector<mlir::Operation *> uninitializedLets;
        // A closure read out of a place and captured by an adapter this compiler made (the dry run's): counted, the
        // adapter's box holding an extra owner of it (TSLANG 220, capturedByAdapter)
        llvm::SetVector<mlir::Operation *> adapterCaptures;
        // The value the check running now is about (SubjectScope), given to the report a `reporting()`
        // arms: an error is linked to a value only so, never by where it is. A report outside a check
        // that names its value, one a site emits without `reporting()`, and one beyond what the fallback
        // counts (reportingUncounted, disarmReport) concern no value: they stay errors.
        mlir::Value reportSubject;
        // --own-fallback=count: the values the dry run reported used after a move into a select (reportUseAfterMove),
        // offered to countRefusedValues - the move's retain was erased as the move, so no leftover retain names them
        llvm::SetVector<mlir::Value> usedAfterMoves;
        // --own-fallback=count: a `let` lent to a call and given a new value before the call takes it (checkArgumentsAssigned):
        // the read, the call and the value given - the `let` is counted, and the value is given a count of its own right
        // after the read, given back after the call (rc's retain and release there); the calls given one
        llvm::SmallVector<std::tuple<mlir::Operation *, mlir::Operation *, mlir::Value>> reassignedArguments;
        llvm::DenseSet<std::pair<mlir::Operation *, mlir::Value>> countedReassignedArguments;
        // --own-fallback=count: a named const read out of a place (`const nx = n.next`, folded: no slot of its own) whose
        // only taker is the store into a local, rc's retain for that store the read's one count: the read and that
        // retain, moved to right after the read when the read is counted (readCountable, hoistCountedNamedReads)
        llvm::DenseMap<mlir::Operation *, mlir::Operation *> namedReadHoists;
        // (...and how many of those counts each call keeps, per root: retainKeptCountedArguments gives no more)
        llvm::DenseMap<std::pair<mlir::Operation *, mlir::Value>, size_t> reassignedKeptCounts;
        mlir::Value armedSubject;
        // reportSecondReference's subject, put aside while reportShapeOfSecondReference decides the shape: armed again for a
        // parameter returned whose callers cannot be told the result borrows it
        mlir::Value shapeSubject;
        // with the flag, failure is decided after the real run: signalled, and errors left as errors
        bool failureSignalled = false;
        unsigned uncountedErrors = 0;
    };
    FunctionState fn;
};

} // namespace own_inference

#endif // MLIR_TYPESCRIPT_OWNERSHIPINFERENCEPASS_H
