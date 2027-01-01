#ifndef DEFINES_H_
#define DEFINES_H_

#include <string>
#include "TypeScript/DiagnosticCode.h"

#define IDENTIFIER_ATTR_NAME "identifier"
// on a function whose calls the GPU's copy of the code drops: a call until then, in a program with kernels (#2458)
#define GPU_DROPS_CALLS_ATTR_NAME "tslang.gpu_drops_calls"
// on a ts.StringCompare of texts with no length in front of them (the names of symbols): compared as C's strings
#define C_TEXT_ATTR_NAME "__c_text"
#define BUILTIN_FUNC_ATTR_NAME "__builtin"
#define GENERIC_ATTR_NAME "__generic"
// instances of one generic function being made at once, each called from the one before (MLIRGenGenerics.cpp)
#define MAX_NESTED_GENERIC_INSTANCES 64
#define ATOMIC_ATTR_NAME "__atomic"
#define ORDERING_ATTR_NAME "__ordering"
#define SYNCSCOPE_ATTR_NAME "__syncscope"
#define VOLATILE_ATTR_NAME "__volatile"
#define NONTEMPORAL_ATTR_NAME "__nontemporal"
#define INVARIANT_ATTR_NAME "__invariant"
#define INSTANCES_COUNT_ATTR_NAME "InstancesCount"
// Marks a local's storage as holding a reference the scope owns, so that assigning through it
// hands the count over rather than dropping a reference nobody took. Only variable
// declarations set it, which is what keeps parameters and fields - references the frame
// borrows rather than owns - out of the assignment path. See MLIRGen's takeOwnershipOfLocal.
#define OWNED_LOCAL_ATTR_NAME "__owned"
// On a cast of a function to an Opaque that the compiler makes for a table or a comparison of its own: nothing hands
// that function to C, as the program's own `<Opaque>f` may (warnOfTextFromC).
#define OWN_FUNCTION_ADDRESS_ATTR_NAME "__own_function_address"
// On a `ts.ReleaseSlot` a scope exit made for an owned local, while MLIRGen generates the function: a
// closure written later may capture the local, and its storage then is a cell, which a scope exit gives
// back with `ts.ReleaseCell` (releaseCapturedSlotsAsCells). Removed when the function is done.
#define SCOPE_EXIT_RELEASE_ATTR_NAME "__scope_exit_release"
// ...and on one made for a local that owns nothing, listed only because a closure written later may capture
// it (trackPossibleCell): it is the cell's release if one does, and is dropped if none does.
#define POSSIBLE_CELL_RELEASE_ATTR_NAME "__possible_cell_release"
// while a function is generated: a TryOp's number; the number of the TryOp a local was hoisted in front of, or that an exit
// leaves, and when (MLIRGenImpl::markEarlyExit)
#define TRY_NUMBER_ATTR_NAME "__try_number"
#define TRY_MOMENT_ATTR_NAME "__try_moment"

// On a read of a variable whose type was inferred from integer literals - `let s = 0` is an s32 - while MLIRGen generates
// the function: the places in it that were (VariableDeclarationDOM::integerPlaces), so that storing a fraction into one can
// be warned about. See MLIRGen's warnIfIntegerLiteralVariableTruncates.
#define INTEGER_LITERAL_PLACES_ATTR_NAME "__int_literal_places"
// ...and the declaration they are in (MLIRGenImpl::wholeNumberKey)
#define INTEGER_LITERAL_KEY_ATTR_NAME "__int_literal_key"

// Marks the ts.Variable of a `let v: number[] | string;` declared without a value, which MLIRGen starts at its type's
// default (a value of a member: "", 0, an empty array): -mm=own takes it as it takes `let x: C;` (rc's ts.Default),
// counted where it can't prove what it holds (OwnershipInferencePass::countUninitializedLets).
#define UNINITIALIZED_LET_ATTR_NAME "__uninitialized_let"

// Marks an operation whose result already carries a reference the receiver is expected to take
// over, rather than one it must retain for itself. `new C()` is the case that matters. Of a class
// from another module it lowers to a call of that class's generated `C..new`, and every function
// retains its result before returning (§9.24), so the value arrives owned. Of a class defined in
// the module it is the `ts.New` itself that carries this mark, and that is what makes the block
// start with one reference under rc (NewOpLowering) - so a pass that put this mark on any other
// `ts.New` would change what its block is born with. A receiver that retained the value again
// would be one owner above the truth, which is exactly the leak §9.25 removes.
//
// Only set where the producer is known to retain - never inferred from a call being a call. A
// runtime or builtin helper, or a function imported from a module built before that convention,
// returns a heap value without any retain, and treating one of those as owned would skip a
// retain nobody performed and free live memory.
#define OWNED_RESULT_ATTR_NAME "__owned_result"
// On a ts.StringCopy whose source is C's text or a buffer, not a string: it has no length in front of it, so the copy
// measures it (docs/superpowers/specs/2026-12-23-stored-length-strings-design.md)
#define C_TEXT_ATTR_NAME "__c_text"
// -mm=own: the cast of an `any` to an object type that MLIRGen reads only to copy the object's fields out (ownCopyObject):
// a borrow of the box
#define OWN_COPIED_OUT_ATTR_NAME "__own_copied_out"
// a global constructor that reads globals declared before it (a destructuring `var` of the module): it runs after
// their own initializers, which the lowering makes - in the order of the module (GlobalConstructorOpLowering)
#define AFTER_GLOBALS_ATTR_NAME "__after_globals"
// an adapter for calls through `any` (MLIRGenImpl::ensureAnyCallAdapter), and the call of one in `__any_invoke`:
// the call returns what the adapter returns, owned when every adapter here returns owned (OwnedReturnConsumptionPass)
#define ANY_CALL_ADAPTER_ATTR_NAME "__any_call_adapter"
// the helper that reads any kind of value of an `any` as a number, called by the short one that is inlined
#define UNBOX_REST_SUFFIX "_rest"
#define ANY_CALL_ADAPTER_CALL_ATTR_NAME "__any_call_adapter_call"
// the call reading `x[k]` of `x: any` (MLIRGenImpl::mlirGenAnyKey): a value, not a place to write
#define ANY_KEY_READ_ATTR_NAME "__any_key_read"
// on the read of `c[k]` with `k` a union of the class's member names (MLIRGenImpl::mlirGenClassKeyRead): a write
// to it is the same switch, of stores
#define CLASS_KEY_READ_ATTR_NAME "__class_key_read"
#define UNION_FIELD_READ_ATTR_NAME "__union_field_read"

// On a `ts.ValueOrDefault`: an explicit cast in the source (`<T>data` of a `T | undefined`) made
// it, so its lowering does not warn that an optional value is read as it is.
#define EXPLICIT_CAST_ATTR_NAME "__explicit_cast"

// -mm=own only, set by OwnershipInferencePass for the lowering. On a `ts.Release` of an array: the
// array borrowed its elements (the array a rest parameter is given), so its release frees the
// array and not them.
#define OWN_SHALLOW_RELEASE_ATTR_NAME "__own_shallow_release"

// -mm=own --own-fallback=count only, set by OwnershipInferencePass for the lowering. On a
// `ts.Retain` / `ts.RetainSlot` inference kept: the object is counted from then on, an owner beyond
// the first (own rc fallback design, section 3). A retain left behind without it is an error.
#define OWN_COUNTED_ATTR_NAME "__own_counted"
// --own-fallback=count: the count rc's callee would take for a result it returns, taken by the caller right after
// a call whose callee lends its result under own (OwnershipInferencePass::addLentResultCounts)
#define OWN_LENT_COUNT_ATTR_NAME "__own_lent_count"

// -mm=own only, set by OwnershipInferencePass for UnwindReleasePass. On a parameter's slot the function keeps on
// every path it returns by (moved into a field, an array, a keeping call): it owns the value until the move. On the op
// that moves it, OWN_KEPT_PARAM_TAKER_ATTR_NAME. A call that may throw before the move gives it back on its unwind
// (TSLANG 209): the exception leaves the function holding it, and nothing else would.
#define OWN_KEPT_PARAM_ATTR_NAME "__own_kept_param"
#define OWN_KEPT_PARAM_TAKER_ATTR_NAME "__own_kept_param_taker"
// ...and an owned local moved to another owner, `const c = b` (#2606): on the local, its move marked as a kept
// parameter's is. Until then the frame holds it, and no release of it is left to say so
#define OWN_MOVED_LOCAL_ATTR_NAME "__own_moved_local"
// -mm=own: a named call (OWNED_RESULT_NAMED_CALL_ATTR_NAME) whose result is the caller's, not lent to it: what
// UnwindReleasePass may give back when an exception leaves before the result is moved on (#2606)
#define OWN_FRESH_CALL_ATTR_NAME "__own_fresh_call"
// ...and such a call with no name: an element of a literal, an argument that is moved (`[mk(), f()]`, #2693)
#define OWN_FRESH_TEMPORARY_ATTR_NAME "__own_fresh_temporary"
// -mm=own only, set by OwnershipInferencePass for UnwindReleasePass. On a call: the operand indices of the arguments
// its callee keeps (OWN_PARAMS_ATTR_NAME, which inference strips), possibly none. Only those are moved into the call;
// the others are lent to it. A call without the attribute may move any of its operands (#1302).
#define OWN_CALL_MOVES_ATTR_NAME "__own_call_moves"

// -mm=own only, set by OwnershipSignaturePass (markOwnershipCycles) for OwnershipInferencePass. On a store or push that
// closes an ownership cycle no single owner frees: an object moved into a place in itself (`a.self = a`), or into an
// object it already owns - kept by its constructor (`const bb = new B(b); b.inner = bb;`) or moved into it, around a
// ring of any length. The attribute is the location of the move that made it own that object (the store's own, for a
// place in itself). Under plain own each is an error at the store (USER RULING 11-30: a dedicated error); with
// --own-fallback=count the checks run as before and count what they must.
#define OWN_CYCLE_MOVE_ATTR_NAME "__own_cycle_move"

// Marks an owned local that took its reference by consuming an OWNED_RESULT_ATTR_NAME value
// instead of by retaining. The slot still releases at every scope exit - that release is what
// gives the consumed reference back - so the pair is still balanced, but there is no
// `ts.RetainSlot` to pair the release with. The ownership verifier reads this attribute as the
// retain it stands in for.
#define OWNED_LOCAL_CONSUMED_ATTR_NAME "__owned_consumed"
// -mm=rc: the slot of the frame that owns a parameter's default value while it is taken (processOptionalParam)
#define DEFAULT_VALUE_SLOT_ATTR_NAME "__default_value_slot"
#define PATTERN_DEFAULT_SLOT_ATTR_NAME "__pattern_default_slot"
// the owning slot that holds the fresh values a `let` borrowing a field is given (TSLANG 66)
#define OWN_LET_HOLDER_ATTR_NAME "__own_let_holder"

// Marks an OWNED_RESULT_ATTR_NAME operation whose reference some receiver has taken over, so the
// +1 it produced is now somebody's to give back. Set at each of the receiving sites (§9.25) and
// by OwnedReturnConsumptionPass (§9.27) when it removes a receiver's retain.
//
// Its absence is what identifies a discarded temporary: an operation that produced a reference
// nothing took. `f();` on its own, and - far more commonly - a call result used as an argument
// and then dropped, which is what expression-shaped code is made of. See §9.30.
#define OWNED_RESULT_CONSUMED_ATTR_NAME "__owned_result_consumed"

// Marks the producer of a `const` that was folded into its value rather than given storage -
// `const a = new C()`. The name and the value are one SSA value, so every later mention of `a`
// is the operation's own result, and a receiver cannot tell whether this mention is the last.
// None that stores it may take the reference over; each retains, and the reference the producer
// carried is given back where §9.30 gives back any other unclaimed one. A `return` or a `delete`
// still takes it over, on every path it appears on: nothing after either reads the name. See
// MLIROwnedReference.h.
#define OWNED_RESULT_NAMED_ATTR_NAME "__owned_result_named"
// ...kept, under its own name, on the direct call the canonicalizer and the lowering make of a call that had it
// (`const B = mk()`): only -mm=own's rule that a closure which does not escape borrows a named `const` reads it
// (TSLANG 246, the loop form of 238). The other rules keep seeing such a call as they did.
#define OWNED_RESULT_NAMED_CALL_ATTR_NAME "__owned_result_named_call"

// On a read through an interface's field that is owned under rc (MLIRGenImpl::InterfaceFieldAccess): a number
// of its own. A `ts.Load` only reads memory, so CSE would fold two reads of the same field into one - one
// reference taken, two given back. The number makes no two of them alike.
#define OWNED_READ_ID_ATTR_NAME "__owned_read"

// -mm=own. On a read through an interface's field that may be filled by a getter (MLIRGenImpl::InterfaceFieldAccess),
// and on the `ts.Release` OwnershipInferencePass gives it when nothing it read escapes its block
// (releaseCellReads). Through a plain slot the read is a borrow, as any field read is (spec 28); through a cell of
// accessors it is the getter's result, a value of its own that nothing else holds. The release frees it on that
// path only (ReleaseOpLowering). A read that escapes is not given one, and leaks on the getter's path.
#define OWN_CELL_READ_ATTR_NAME "__own_cell_read"

// Marks a release MLIRGen put at the end of a hand-written `finally` for the exceptional leg only:
// what the scopes around the `try` owe once the exception carries on past it. The finally region
// is one region in MLIRGen but several copies after TryOpLowering - the copy the landing pad runs
// before resuming, and the copies normal completion, a `return` and a `break` run - and only the
// first leaves the function's scopes behind; on every other copy they are still live, and their
// own exits release them. TryOpLowering keeps these in the unwind copy and erases them from the
// rest.
#define UNWIND_ONLY_ATTR_NAME "__unwind_only"
// On the slot of a catch clause's caught value when the `try` has a `finally`: its `finally`'s unwind
// copy releases the slot too, so every other release of it empties the slot after it (rc and own).
#define CAUGHT_VALUE_ATTR_NAME "__caught_value"

// The `return` counterpart: the `ts.If` MLIRGen put at the end of a hand-written `finally` around
// what the scopes around the `try` owe - their `using`s to dispose and their locals to release -
// once a `return` from its body or catch clause has run the finally. The `return` itself stops
// short of those scopes, since the finally may still read them (GenContext::finallyGuardScope).
// TryOpLowering keeps it in the copy a `return` runs and erases it from the rest.
#define RETURN_ONLY_ATTR_NAME "__return_only"

// The same for a `break` or `continue` out of the `try` body or catch clause, one `ts.If` per
// place they go. Its value names the jump: JUMP_ONLY_BREAK_KEY or JUMP_ONLY_CONTINUE_KEY followed
// by the label (empty when there is none), as the jump's BreakOp or ContinueOp carries it.
// TryOpLowering keeps it in the copy that jump runs and erases it from the rest.
#define JUMP_ONLY_ATTR_NAME "__jump_only"
#define JUMP_ONLY_BREAK_KEY "break:"
#define JUMP_ONLY_CONTINUE_KEY "continue:"

// Marks a `ts.CreateBoundFunction` whose `this` is a capture box built for it a moment earlier,
// rather than a receiver that belongs to somebody else. Only such a closure owns its `this`, and
// gets the box's type tag at CLOSURE_TYPE_INDEX - a bound method does not own the object it is
// bound to (under rc its receivers count it, see BOUND_OBJECT_TYPE_ATTR_NAME). Set where the
// closure is built and the difference is known.
#define OWNS_CAPTURE_ATTR_NAME "__owns_capture"

// A second `ts.CreateBoundFunction` over the capture box of a closure with a name, bound to an adapter: the closure given as
// another function type. Under rc its receivers count the box, as a bound method's count its object: with no tag their
// retains counted nothing, and the box went with the closure it was made for (#2610).
#define ADAPTED_CLOSURE_ATTR_NAME "__adapted_closure"
// ...and under -mm=own a `ts.Cast` of the closure, which says the function (a symbol) its code is there: the same closure, its
// captures with the one owner, as any cast's value is (#2715)
#define CLOSURE_ADAPTER_ATTR_NAME "__closure_adapter"
// on a closure a `const` names: it may be read again after it is given as another type
#define NAMED_CLOSURE_ATTR_NAME "__named_closure"

// on the function an adapter of a function given as another function type is: the name of the function it calls, bound to
// the same `this`, or the type of the function value its box holds. Two functions are compared through their adapters
// (`handlers.indexOf(f)`, #2714)
#define ADAPTER_OF_ATTR_NAME "__adapter_of"
// on a push, unshift or splice whose arguments may give its variable another array, and on the push of no items before
// them (ArrayReceiverPass)
#define ARRAY_RECEIVER_ATTR_NAME "__array_receiver"
// on a module's private string variable: the symbol of its mark, which holds the variable's text while nothing else has
// seen its buffer, so an append in any function may write its spare room (StringAppendBuilderPass, -mm=gc, #2722)
#define TEXT_MARK_ATTR_NAME "__text_mark"
// on the module: the marks of its classes' text fields, by class and position (#2732)
#define FIELD_TEXT_MARKS_ATTR_NAME "ts.field_text_marks"
// the same on the LLVM function (FunctionAdaptersPass): the name of the function it calls, or what its box holds
#define ADAPTER_FUNCTION_ATTR_NAME "tslang-adapter-of"
#define ADAPTER_HOLDS_PLAIN "*"
#define ADAPTER_HOLDS_WITH_THIS "*this"
// compares two functions through the program's adapters: `(code, this, code, this) => bool`
#define SAME_FUNCTION_NAME "__tslang_same_function"

// On such a closure, under -mm=own: a dictionary from each captured variable's name to where the
// closure's body first uses it, which is where an error about the capture points.
#define CAPTURE_USES_ATTR_NAME "__capture_uses"
// A field of a capture box that holds the address of a generator's variable - a field of the generator
// object, not a cell - is named `<variable>.gen`: the box borrows it, and counts nothing in or out for it
// (MLIRTypeHelper::isGeneratorFieldCapture). In the box's type, so every routine made for the type knows:
// a closure's box, an object literal's `.captured`, a generator's inside the generator.
#define GENERATOR_FIELD_CAPTURE_SUFFIX ".gen"

// On a `ts.CreateBoundFunction` that binds a method to an object: the object's type, which the
// lowering casts `this` away from. Under rc the bound value counts the object through that type's
// tag at CLOSURE_TYPE_INDEX, as an interface over it does.
#define BOUND_OBJECT_TYPE_ATTR_NAME "__bound_object_type"

// On a method bound to an object (`ts.ThisSymbolRef`, `ts.ThisVirtualSymbolRef`, then the `ts.CreateBoundFunction` its
// lowering makes) whose value is stored into a field of that same object (`this.fn = this.m`, `fn = this.twice`):
// under rc it holds the object weakly - no count of it, by ruling (2026-11-30) - as a count would be the object's
// own, a cycle never freed. OwnedReturnConsumptionPass (weakBoundMethodsOnOwnObject) marks it.
#define BOUND_TO_OWN_OBJECT_ATTR_NAME "__bound_to_own_object"

// -mm=own: on a `ts.ThisSymbolRef` read as a value (a method taken from an object, `h.f = v.get`) that
// the object moved into (USER RULING 2026-11-16), and on the `ts.CreateBoundFunction` it lowers to:
// the bound value owns the object, so it gets the object's type tag and its release frees it. Any
// other bound method borrows its object and keeps a null tag.
#define OWN_BOUND_OWNS_OBJECT_ATTR_NAME "__own_bound_owns_object"
// --own-fallback=count: a method value counted as rc counts it - it carries its object's tag, and each retain of it kept
// by the flag is an extra owner of the object (own fallback method values design)
#define OWN_COUNTED_BOUND_ATTR_NAME "__own_counted_bound"

// On the module: each class it made that extends another, as [subclass type, base type]. A release
// routine of the base (OwnershipRoutineLogic) compares an object's vtable with each subclass's and
// releases the fields of the class it is, not only the base's (rc and own).
#define CLASS_BASES_ATTR_NAME "ts.class_bases"
// On the module, under --di: the statements of each file, as {file: [line, column, end line, end column, barrier]...}
// - where a debugger stops (DebugStepLocationsPass, which removes it). A barrier is a function's body.
#define DEBUG_STATEMENTS_ATTR_NAME "ts.debug_statements"
// The file the locations of code made from the compiler's own TypeScript (a helper's source, a library's
// printed declarations - parsePartialStatements) are in: their positions are in that text, not in any file.
// No line of it is a debugger's (DebugStepLocationsPass).
#define HELPER_SOURCE_FILE_NAME "<tslang>"
// The classes the module knows (its own and those it imports or declares) whose objects can't say which class they
// are: a @cpp class (a C++ vtable), a @value or a static one (no RTTI). A union of classes is stored as the object's
// pointer alone, the class asked of the object (`.instanceOf`), unless one of these is among them (user ruling
// 2026-11-23).
#define CLASSES_WITHOUT_RTTI_ATTR_NAME "ts.classes_without_rtti"

// Marks the `ts.Variable` that CaptureOpLowering creates for a capture box. It carries
// `captured = true` only because that is how a variable asks to be allocated in the heap, and
// without this marker it would be indistinguishable from the cell of a captured variable - and
// so would be given a frame's reference it has no owner for. A box's owner is the closure.
#define CAPTURE_BOX_ATTR_NAME "__capture_box"

// On a `ts.CreateArray` or a capture box's `ts.Variable` that stack promotion put on the stack
// (docs/superpowers/specs/2026-10-18-stack-promotion-design.md): its blocks go in the frame, with
// immortal headers, instead of on the heap.
#define STACK_ALLOC_ATTR_NAME "__stack_alloc"

// On a `ts.Try`: the statement has a catch clause. Its catches region may still hold nothing but
// the terminator - an untyped `catch { }` emits no ops - and without this marker it would be
// indistinguishable from the catch-less TryOps that only wrap a scope for its cleanup, so the
// lowering would make no landing pad and the exception would go uncaught.
#define HAS_CATCH_ATTR_NAME "__has_catch"

// -mm=own only, set by OwnershipInferencePass for the lowering. On a `ts.CreateBoundFunction`: the
// closure does not escape, so its box borrows what it captures - the box's routine frees the box
// and nothing it holds. On a `ts.ReleaseCell`: the cell borrows its value (a captured parameter's,
// `this`), so the release frees the cell and leaves the value to its owner.
#define OWN_BORROWS_CAPTURES_ATTR_NAME "__own_borrows_captures"
#define OWN_CELL_BORROWS_ATTR_NAME "__own_cell_borrows"
// -mm=own: a `for (let i ...)` variable a closure in the body may capture that MLIRGen left the loop's one variable, with no copy
// per iteration (the body assigns it): --own-fallback=count never counts its cell (each closure would see the last value)
#define OWN_LOOP_SHARED_BINDING_ATTR_NAME "__own_loop_shared_binding"
// -mm=own only, set by OwnershipSignaturePass on the module for the lowering and the inference: the
// fields of a generator's state object that borrow what they hold from the generator's arguments,
// as [[type, [field...]], ...] keyed by the state's tuple type, the `.captured` box's index first.
// Its release routine skips them, and a borrowing `.captured` box frees its cells but not what
// they hold.
#define OWN_BORROWING_FIELDS_ATTR_NAME "ts.own_borrowing_fields"
// [class storage type, field position] of each field a back-reference is stored into (own spec 70)
#define OWN_BACK_REFERENCE_FIELDS_ATTR_NAME "ts.own_back_reference_fields"
// the private fields of this module's classes nothing writes after the constructor (TSLANG 73)
#define OWN_STABLE_FIELDS_ATTR_NAME "ts.own_stable_fields"
// the fields readonly where declared: [storage type, position, seen outside the module] (markReadonlyFields)
#define OWN_READONLY_FIELDS_ATTR_NAME "ts.own_readonly_fields"
// ...and those of a base class code outside the module may extend, reached through the base part of an object
// of a class it can't (TSLANG 249): [the object's storage type, the base's storage type, position]
#define OWN_CLOSED_READONLY_FIELDS_ATTR_NAME "ts.own_closed_readonly_fields"
// the classes of the module, its own or imported, declared @final: their objects are of that class only,
// so what one holds is what its fields' types can hold (TSLANG 84)
#define OWN_FINAL_CLASSES_ATTR_NAME "ts.own_final_classes"
// -mm=own only, set by OwnershipSignaturePass on the module, in the same shape: the fields of a
// generator's state object - its locals - read only to be yielded (`const groups = [...r]; yield
// groups`). A yield moves what such a field holds to the caller, so the field never owns it: an
// overwrite gives nothing back, and the state's release routine skips it.
#define OWN_YIELDED_FIELDS_ATTR_NAME "ts.own_yielded_fields"
// -mm=own only, set by OwnershipSignaturePass for the inference and the lowering: on the `ts.New`
// that boxes an object literal, and on every `ts.NewInterface` made of that box, the fields of a
// borrowing record (own spec 32) - those holding a value the record does not own (`this`, a
// parameter, a field read, a local's value). The interface's tag then names a release routine of
// its own, which frees the box and the fields it owns and leaves these to their owners: the routine
// travels with the value, so records made at different sites may meet in one local.
#define OWN_RECORD_BORROWED_FIELDS_ATTR_NAME "__own_record_borrowed_fields"
// -mm=own only, set by OwnershipInferencePass on the `ts.New` of a borrowing object (TSLANG 228): a class
// instance kept nowhere whose constructor stored a value it does not own into these fields. Each end of the
// object - its ts.Release, ts.ReleaseContents (stack promotion) or the ts.ReleaseSlot of the local holding it,
// and their copies on the exception path - first empties them without a release (UnwindReleasePass), so they
// are left to their owners.
#define OWN_BORROWED_OBJECT_FIELDS_ATTR_NAME "__own_borrowed_object_fields"
// -mm=own, an object literal its own (a boxed literal, released) whose arrows' `.captured` box borrows (spec 67): the
// position of `.captured` in the literal, then the fields of the box that borrow - emptied before each end of the literal
#define OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME "__own_borrowed_capture_fields"
#define RETURN_VARIABLE_NAME ".return"
#define CAPTURED_NAME ".captured"
#define LABEL_ATTR_NAME "label"
// Windows: a landing pad's catch-pad id, and the id of the catch it is nested in - see tagPad in
// TryOpLowering and ts.internal.eh_pad in Win32ExceptionPass
#define EH_PAD_ID_ATTR_NAME "__eh_pad_id"
#define EH_PAD_PARENT_ATTR_NAME "__eh_pad_parent"
// Itanium (not wasm): the try a landing pad belongs to, read with ts.internal.eh_try (at the
// try's entry) and ts.internal.eh_try_pad (after the pad) by ItaniumEndCatchPass
#define ITANIUM_TRY_ID_ATTR_NAME "__itanium_try_id"
#define UNDEFINED_NAME "undefined"
#define NULL_NAME "null"
// on a ts.parseFloat made by parseFloat(): it reads the number at the start of the text
#define PARSE_FLOAT_PREFIX_ATTR_NAME "ts.prefix"
#define INFINITY_NAME "Infinity"
#define NAN_NAME "NaN"
#define THIS_NAME "this"
// the parameter a function that reads `arguments` is given the count of its arguments in (TSLANG 186)
#define SUPER_NAME "super"
#define STATIC_NAME "static"
#define STATIC_CONSTRUCTOR_NAME "static_constructor"
#define CONSTRUCTOR_NAME "constructor"
#define CONSTRUCTOR_TEMPVAR_NAME ".ctor"
#define VTABLE_NAME ".vtbl"
#define RTTI_NAME ".rtti"
#define SIZE_NAME ".size"
#define INSTANCEOF_NAME ".instanceOf"
#define INSTANCEOF_PARAM_NAME "rttiParam"
// Every interface vtable starts with a header ahead of the interface's own members:
// - the runtime type tag of what implements it (INTERFACE_VTABLE_TYPE_SLOT): the type descriptor of
//   the class or the object literal the vtable is for, through which an interface value is released
//   and retained (see OwnershipRoutineLogic and section 9.31). Null when that type owns no heap
//   memory, and in an interface's null vtable (mlirGenNullInterfaceVTable).
// - the `.instanceOf` of what implements it: a class's own `.instanceOf`, or, for an object literal,
//   which is no instance of any class, INSTANCEOF_NONE_NAME, which answers false. That lets
//   `i instanceof C` and `<C>anyHoldingAnInterface` ask an interface value what it is.
// An interface member's slot (InterfaceSymbolRefOp's index) is its index among the members, so the
// vtable slot is that plus INTERFACE_VTABLE_HEADER_SLOTS.
// a class's own vtable starts with its `.instanceOf`
#define CLASS_VTABLE_INSTANCEOF_SLOT 0
// ...and then the address of its member table (MLIRGenMemberTable.cpp, MEMBERS_NAME): a subclass's
// vtable holds its own, so an object's table is its actual class's. Not in a @cpp class's vtable.
// (the default library's keys adapters read this slot and the header below: a change of either raises
// ANY_KEYS_CONTRACT_VERSION)
#define CLASS_VTABLE_MEMBERS_SLOT 1
#define MEMBERS_HEADER_RTTI 4
#define MEMBERS_HEADER_NAME 5
// ...and the class as a value, {vtable, .new, constructor, rtti} (a class value's storage), `this.constructor` (#1974,
// ts.ActualClassValue); nulls for a class no object is made of (abstract, static)
#define MEMBERS_HEADER_CLASS_VALUE 6
// ...and a function of the object that gives its number, `(o) => number`: what its [Symbol.toPrimitive]("number") or its
// valueOf gives (ts.ActualClassNumber); null for a class with neither. An `any` made a number asks the object through it
#define MEMBERS_HEADER_NUMBER 7
// A class's member table, `<class>.members`: {count: i32, flags: i32, keys: the class's keys adapter
// (TYPE_DESCR_KEYS, null when none was made), entries: ptr, rtti: the class's `.rtti` text, name: its name, `x.constructor.name`
// (ts.ActualClassText)}, each entry {name: string, kind: i32,
// access: i32, readonly: i32, offset: index (a field's, with INTERFACE_OPTIONAL_STORAGE_TAG for an
// optional one; -1 for any other member), size: index (a field's stored size), type hash: i64
// (MLIRHelper::hashOfType of the declared type)}, sorted by name. Public and protected members only. A
// class nothing reads by name has an empty one (count 0).
#define MEMBERS_NAME ".members"
#define MEMBERS_ENTRIES_NAME ".members_entries"
// an importer's view of a library class's table, checked against the library's when it loads
#define MEMBERS_EXPECTED_NAME ".members_expected"
#define MEMBERS_EXPECTED_ENTRIES_NAME ".members_expected_entries"
// the first line of a library's exported declarations (__decls_<module>) when its classes have member tables:
// an importer of a library without it does not check the library's class layout when it loads
#define MEMBERS_MARKER "// @members"
// then, of a module with a default export, `// @default <name>`: the declaration it is (`export default function f`
// is declared as `function f`), which `import x from` of the module names
#define DEFAULT_EXPORT_MARKER "// @default "
// then, of a module that says `export = X`, `// @export= <name>`: what `import x = require(...)` and `import * as x` of
// the module name
#define EXPORT_EQUALS_MARKER "// @export= "
#define MEMBER_KIND_FIELD 0
#define MEMBER_KIND_ACCESSOR 1
#define MEMBER_KIND_METHOD 2
#define MEMBER_ACCESS_PUBLIC 0
#define MEMBER_ACCESS_PROTECTED 1
#define INTERFACE_VTABLE_TYPE_SLOT 0
#define INTERFACE_VTABLE_INSTANCEOF_SLOT 1
#define INTERFACE_VTABLE_HEADER_SLOTS 2
// the name of the type tag's slot in an interface vtable's tuple
#define INTERFACE_VTABLE_TYPE_NAME ".type"
// on the global of an interface's null vtable (mlirGenNullInterfaceVTable): a null interface is seen
// through it, and nothing implements the interface by it
#define NULL_INTERFACE_VTABLE_ATTR_NAME "__null_interface_vtable"
// on the function of a class's abstract member: it has no body and never runs (OwnedReturnConsumptionPass)
#define ABSTRACT_MEMBER_ATTR_NAME "__abstract_member"
// `@final interface I`: on a vtable made for I and on a read of one of I's methods, the name of I.
// Every vtable an I can have is a global of this module that carries it.
#define FINAL_INTERFACE_ATTR_NAME "__final_interface"
// in LLVM IR: the element type of the GEP of such a read is the struct `ts.final:<I>`, and each
// of I's vtables has a global `ts.final:<I>:<vtable>` holding its address (SpeculativeDirectCallPass)
#define FINAL_INTERFACE_IR_PREFIX "ts.final:"
// on the C++ runtime's type_info vtable a `throw`'s exception tables name (`??_7type_info@@6B@`,
// `_ZTVN10__cxxabiv1...`): a foreign global, but no program value is ever read out of it or stored into it
#define EH_TYPE_INFO_ATTR_NAME "__eh_type_info"
// on a ts.Cast from one interface to another whose members are not where the source has them (an
// interface that does not extend the source): for each slot of the target's vtable, the slot of the
// source's that holds it, or -1 for an optional member the source lacks. The cast then gives the
// value a vtable built from its own one, kept once per content (CastOpLowering).
#define INTERFACE_VTABLE_MAP_ATTR_NAME "__vtable_map"
// ...and the function that gives the vtable of the object the value holds, null when it is not known: the target has a
// member the value's own interface does not name (`s as T` of a `T extends S`, #2789)
#define INTERFACE_HELD_VTABLE_ATTR_NAME "__held_vtable"
// An interface `v?: T` field's slot is the field's offset from `this`, or -1 when absent. A class
// stores its `v?: T` as optional<T> - {T, flag}, value first - and its slot carries this bit on top
// of the offset: an access then reads the flag (false is undefined), and a write sets it.
#define INTERFACE_OPTIONAL_STORAGE_TAG(sizeBits) (1LL << ((sizeBits) - 2))
// A function-typed interface field (`fn: () => int`) a class fills with a method (`fn(): int`) has
// no storage in the object: its slot is instead the address of a global cell holding the method,
// plus this bit. An access reads the cell (InterfaceSymbolRefOpLowering), then binds `this` as for
// any function-typed field. The bit is free in every other function-typed slot: an offset of a
// pointer-sized field (or of optional<function>, which starts with one) is pointer-aligned, and so
// is the cell; -1 (absent) is tested before it.
// The cell is {method, flag offset, field offset}, the method first: a class's optional field holding a
// function (`fn?: () => int`, called through a thunk) has its flag at `this` + the flag offset, so a read
// of the interface's optional field (`fn?: () => int`) is absent while the instance's flag is clear; -1
// is always present (a method, or a field that is not optional). The field offset is of the class's
// field the thunk calls, when that field is stored as the interface field's function made a hybrid
// (`f: (v: T) => void` in both): a write through the interface (`h.f = g`) stores there. It is -1
// where nothing can be written - a method, or a field of another type - and the write then stops the
// program (INTERFACE_FUNCTION_FIELD_WRITE_ATTR).
// An object field holding a function the interface can't call with the object as its `this` (a
// closure) is filled the same way, with a thunk calling the field; its cell is always present and
// is not written through.
#define INTERFACE_METHOD_CELL_TAG 1
// MethodInfo::orderWeight of the entry a class's generator method is known by while its own body is generated
#define GENERATOR_SELF_METHOD_ORDER (-777)
// A field (not optional, not function-typed) a class fills with accessors (`get prop()`, `set prop(v)`) has no
// storage in the object: its slot is instead the address of a global cell {getter, setter}, either null where
// the class has none, plus this bit - the sign bit, which an offset never has (a symbol plus a constant, so it
// is relocated as any address). A load through it calls the getter with `this`, and a store the setter
// (LoadOpLowering, StoreOpLowering). On a 32-bit target this holds for a cell below 2 GB.
// On wasm32 it is bit 30 instead: a wasm object keeps a relocation's addend as a signed 32-bit LEB, and the
// sign bit added to an address is out of its range ("LEB is outside Varint32 range", in wasm-ld and in any
// reader of the object). A wasm32 program's static data is at the bottom of its linear memory, far below 1 GB,
// and no offset into an object reaches 1 GB either.
#define INTERFACE_ACCESSOR_CELL_TAG(sizeBits, isWasm) \
    ((isWasm) && (sizeBits) == 32 ? (1ULL << 30) : (1ULL << ((sizeBits) - 1)))
// ...and of an optional field (`name?: T` of `get name()`), whose cell's getter gives, and its setter takes, an optional<T>
// (#3025). On wasm32 two bits, as bit 30 alone is INTERFACE_OPTIONAL_STORAGE_TAG there. A missing member's slot, -1, has
// them too: a read of such a slot finds no address, as of a missing member, and tells the two apart only then
#define INTERFACE_OPTIONAL_ACCESSOR_CELL_TAG(sizeBits, isWasm) \
    ((isWasm) && (sizeBits) == 32 ? (3ULL << 29) : (1ULL << ((sizeBits) - 1)))
// on an InterfaceSymbolRefOp of a `v?: T` field that is stored to: true sets the flag of a tagged slot's
// field, false (a store of undefined) clears it
#define INTERFACE_OPTIONAL_WRITE_ATTR "__optional_write"
// on an InterfaceSymbolRefOp of a function-typed field that is stored to (its result is then a ref to
// the field's function as a hybrid): the address of the class field a tagged slot's cell names, or
// null where the slot can't be written (a method's cell, or an object literal's field of another type)
#define INTERFACE_FUNCTION_FIELD_WRITE_ATTR "__function_field_write"
// on an accessor op, or a load of an interface's field, made for the left side of an assignment (`obj.prop = v`): only a
// place, dropped where nothing reads its value. Any other one calls the getter though nothing uses what it gives (#2877)
#define GETTER_PLACE_ATTR "__getter_place"
#define INSTANCEOF_NONE_NAME ".instanceOf.none"
#define MAIN_ENTRY_NAME "main"
#define TS_NEST_ATTRIBUTE "ts.nest"
#define THIS_TEMPVAR_NAME ".this"
#define EXPR_TEMPVAR_NAME ".expr"
#define TS_GC_ATTRIBUTE "ts.gc"
#define TYPESCRIPT_GC_NAME "tsgc"
#define GLOBAL_CONSTUCTIONS_NAME "llvm.global_ctors"
#define TYPE_BITMAP_NAME ".type_bitmap"
#define TYPE_DESCR_NAME ".type_descr"
// module attribute: the adapter made for each function type boxed in the module, by the type's
// MLIRHelper::hashOfType (TYPE_DESCR_CALL)
#define ANY_CALL_ADAPTERS_ATTR_NAME "ts.any_call_adapters"
// module attribute: the adapter made for each tuple, class, interface or array type boxed in the module,
// by the type's MLIRHelper::hashOfType (TYPE_DESCR_KEYS)
#define ANY_KEYS_ADAPTERS_ATTR_NAME "ts.any_keys_adapters"
// ...and of the default library's Error classes, those the default library has: not in the module, their symbols are
// declared where a descriptor names them (MLIRGenImpl::takeLibraryKeysAdapter)
#define ANY_KEYS_LIBRARY_ADAPTERS_ATTR_NAME "ts.any_keys_library_adapters"
#define NEW_METHOD_NAME ".new"
#define NEW_CTOR_METHOD_NAME ".new_ctor"
// the fields of a class value's storage tuple (ClassValueType), beside NEW_METHOD_NAME
#define CLASS_VALUE_VTABLE_NAME ".vtable"
#define CLASS_VALUE_CONSTRUCTOR_NAME ".constructor"
#define CLASS_VALUE_RTTI_NAME ".rtti"
#define LENGTH_FIELD_NAME "length"
#define INDEX_ACCESS_FIELD_NAME ".index"
#define INDEX_ACCESS_GET_FIELD_NAME "get"
#define INDEX_ACCESS_SET_FIELD_NAME "set"
#define CALL_FIELD_NAME ".call"
#define THIS_ALIAS ".this"
#define GENERATOR_STEP ".step"
// a SetLengthOf of `a[i] = v` past the end of the array under -mm=own (mlirGenGrowArrayForWrite): it only grows -
// it releases no element - so to -mm=own's passes it is what a push is to the array, not a change of length
#define ARRAY_GROWS_ONLY_ATTR_NAME "__grows_only"
// with it, on the SetLengthOf in front of what fills an array literal with a spread: room for that many elements
// behind those it has, and no more - the array's length stays as it is (#2591)
#define ARRAY_ROOM_ONLY_ATTR_NAME "__room_only"
// on the SetLengthOf of a spread's elements in such a literal: the array only ever got longer, so what lies past its
// length has been zeroed by the growth that made it, and is not zeroed again
#define ARRAY_ZEROED_PAST_LENGTH_ATTR_NAME "__zeroed_past_length"
// on an ElementRef: the array's header is known not to be null (__loadInside / __storeInside), so its data is read
// with no empty-array select
#define ARRAY_HEADER_NONNULL_ATTR_NAME "__header_nonnull"

// --check-reads: on a ts.ElementRef of an array, an element the program reads: ArrayReadCheckPass puts a call of
// ARRAY_READ_CHECK_FUNC_NAME in front of it, a function MLIRGen makes in each module that reads an element (true), or
// an assert where there is no RangeError to throw (false)
#define ARRAY_CHECK_READ_ATTR_NAME "__check_read"
// ...and one `a[i] ??= v` reads: checked also where its type is never nullish, so that nothing uses what was read (#2807)
#define ARRAY_ALWAYS_READ_ATTR_NAME "__always_read"
// an element read of a string by an index of the program: NUL past the end (ElementRefOpLowering)
#define STRING_READ_ATTR_NAME "__string_read"
#define ARRAY_READ_CHECK_FUNC_NAME ".array_read_check"
#define GENERATOR_SWITCHSTATE ".switchstate"
#define GENERATOR_STATELABELPREFIX ".state"

#define MLIR_GCTORS "__mlir_gctors"

#define TO_STRING "toString"
#define SYMBOL_TO_STRING_TAG "toStringTag"
#define SYMBOL_ITERATOR "iterator"
#define SYMBOL_ASYNC_ITERATOR "asyncIterator"
#define ITERATOR_NEXT "next"
#define SYMBOL_HAS_INSTANCE "hasInstance"
#define SYMBOL_TO_PRIMITIVE "toPrimitive"
#define SYMBOL_DISPOSE "dispose"

// A module's exported declarations, "__decls_<file>_<hash>" (and "__decls_generic_<file>_<hash>"
// for its generic classes): a global in the module while it is compiled, and the name its block
// goes by in the file of declarations beside a shared library (TypeScript/LibraryDeclarations.h),
// which is where an importer reads them. The global never reaches the binary.
#define SHARED_LIB_DECLARATIONS_2UNDERSCORE "__decls"
// A module records the memory model it was built under as a global named
// "__tsmm_<model>_<file>_<hash>", which the file of declarations carries as the module's `model=`.
// Deliberately not "__decls"-prefixed, so it can never reach the declaration re-parser.
//
// Objects allocated by a module built under a different model must not be freed by this one:
// see docs/reference-counting-evaluation.md section 4.
#define SHARED_LIB_MEMORY_MODEL "__tsmm_"
// A module built under -mm=own also has "__tsown_<file>_<hash>": the names of its exported
// functions that destroy nothing a caller can reach (`__own_no_drops`), one per line, carried by
// the file of declarations as the module's own facts. The importer keeps the names on its module
// (SHARED_LIB_OWN_NO_DROPS_ATTR_NAME), for the ownership signature pass. Only this fact crosses: a
// missing one just makes an importer under own report more, while the facts a callee's body relies
// on cannot be seen by an importer that re-parses source, and would free twice there.
#define SHARED_LIB_OWN_FACTS "__tsown_"
// Which parameters of a module's functions their bodies only borrow, for stack promotion in a
// program linked statically against it: `__tsborrow_<file>_<hash>`, a NUL-terminated char array
// (not a pointer, so it can be read from an object file without relocations), one line per
// function: `<symbol> <index>...`. See docs/superpowers/specs/2026-10-18-borrow-facts-across-modules-design.md.
#define SHARED_LIB_BORROW_FACTS "__tsborrow_"
// [symbol name, text]: set by BorrowFactsExportPass, made into the symbol by the LLVM lowering
#define SHARED_LIB_BORROW_FACTS_ATTR_NAME "ts.borrow_facts"
// A function's borrowed parameters for LLVM (BorrowedParamsPass), "<arity>:<index> <index>...": a function
// attribute through the lowering, made LLVM's captures(address) on those parameters before the optimizer
#define BORROWED_PARAMS_ATTR_NAME "tslang.borrowed"
// a module attribute, so it has to carry the dialect's prefix
#define SHARED_LIB_OWN_NO_DROPS_ATTR_NAME "ts.own_imported_no_drops"
// A module built under -mm=own also publishes its own facts as a char array, readable from its
// object file without relocations (__tsown_ is a pointer to the text, read through the loaded
// library): `__tsownfacts_<file>_<hash>`, one line per exported function - its name alone when
// it destroys nothing a caller can reach (__own_no_drops), or its name followed by a tab-separated
// `<position> <slot type>` per place it may overwrite when that is all it destroys
// (__own_drop_fields). A program compiled against the module's object reads them with
// --own-facts=<object>: see docs/superpowers/specs/2026-10-25-own-facts-from-objects-design.md.
#define SHARED_LIB_OWN_OBJECT_FACTS "__tsownfacts_"
// [symbol name, text]: set by OwnershipSignaturePass, made into the symbol by the LLVM lowering
#define SHARED_LIB_OWN_OBJECT_FACTS_ATTR_NAME "ts.own_object_facts"
// The default library's keys adapters (TYPE_DESCR_KEYS) are taken by a program only where its compiler and the library's
// agree on what one is: the library says so by a symbol of this name with ANY_KEYS_CONTRACT_VERSION after it, and
// a program's compiler looks for the one of its own version (tslang/defaultlibadapters.cpp).
#define SHARED_LIB_KEYS_CONTRACT "__tskeys_contract_"
// [symbol name, text]: set by MLIRGen (makeLibraryErrorAdapters), made into the symbol by the LLVM lowering
#define SHARED_LIB_KEYS_CONTRACT_ATTR_NAME "ts.keys_contract"
// a module attribute: { name -> [[position, slot type]...] } of the functions --own-facts says
// overwrite only those places
#define SHARED_LIB_OWN_DROP_FIELDS_ATTR_NAME "ts.own_imported_drop_fields"
// ...and [name...] of the functions it says return a value their caller owns, borrowing no argument:
// a line's last field is OWN_OBJECT_FACTS_FRESH_RESULT
#define SHARED_LIB_OWN_FRESH_RESULTS_ATTR_NAME "ts.own_imported_fresh_results"
#define OWN_OBJECT_FACTS_FRESH_RESULT "fresh"
// ...and a line `<name>\tany\tfresh` is a function that may destroy anything (it calls a callback, say) but
// whose result is still its caller's to own (TSLANG 246: `surface(fn, ...)` of another module, whose result
// was taken to hold the closure it was given). A reader that does not know the field finds no place in it,
// so gives the function no facts, which is what it had before.
#define OWN_OBJECT_FACTS_DROPS_ANY "any"
// Behind the slot type of a place a function overwrites, when it is a class's field: the class storage it is declared
// in (OWN_DROP_FIELD_CLASSES_ATTR_NAME). Without it - a file of an older compiler - the place is any class's (#2603)
#define OWN_OBJECT_FACTS_PLACE_CLASS " #in "
// ...and a field `@<position> <slot type>` per place the result of a function whose result is a plain borrow of one
// argument (`@lends("this") near(z)`) is read through from it (TSLANG 236, own's OWN_RESULT_PLACES_ATTR_NAME): an
// importer's call then knows that a later overwrite of another place of that type leaves the borrow alone. A reader
// that does not know the field finds no place in it, so gives the function no facts.
#define OWN_OBJECT_FACTS_RESULT_PLACE "@"
// ...and `<name>	local	fresh` a function the module does not export, whose result its caller owns: an importer
// re-parses its declaration, and a call through a value there may reach it (OwnedReturnConsumptionPass). Said of no
// call by name, and never over another module's exported line of the same name.
#define OWN_OBJECT_FACTS_LOCAL "local"
// a module attribute: [name...] of those
#define SHARED_LIB_OWN_LOCAL_FRESH_RESULTS_ATTR_NAME "ts.own_imported_local_fresh_results"
// a module attribute: { name -> [[position, slot type]...] } of the functions --own-facts says read their result
// through those places
#define SHARED_LIB_OWN_RESULT_PLACES_ATTR_NAME "ts.own_imported_result_places"
// `@nodrops declare function strncmp(...)`: a function defined outside TypeScript, a C function,
// that destroys nothing a TypeScript caller can reach. -mm=own calls it the way it calls an
// imported function in SHARED_LIB_OWN_NO_DROPS_ATTR_NAME, so a borrow of a field can be given to
// it. A declaration has no body to check, so this is the declaration's word, and only a
// declaration can give it: never on one that may run TypeScript code (it takes a callback) or
// one re-parsed from a TypeScript library, whose functions may destroy what they are given.
#define NO_DROPS_DECORATOR "nodrops"
// `@cdecl declare function f(cb: (x: T) => R)`: f is a C function, so a parameter of a function type is
// a C function pointer - one code pointer, not the code-and-context a TypeScript function value is.
// Only a function that captures nothing can be passed there (TSLANG_ISSUES 29).
#define CDECL_DECORATOR "cdecl"
// `@stdcall declare function GetCurrentProcessId(): u32`: f is __stdcall, as the Windows API is. On 32-bit
// Windows that is how it is called (the callee pops its arguments) and named (_GetCurrentProcessId@0,
// which is what kernel32.lib exports); on every other target it is the C convention, so the same
// declaration serves both. On a function with a body it is a callback the Windows API calls, as
// `@stdcall function entry(arg: Opaque): u32` for _beginthreadex. It marks the function
// STDCALL_ATTR_NAME, and CxxThrowCallingConvPass gives the function and its calls the convention.
#define STDCALL_DECORATOR "stdcall"
#define STDCALL_ATTR_NAME "tslang.stdcall"
// A library exports a `@stdcall` function, on 32-bit Windows, as a C function under its own name - which an
// importer's calls go through - and as itself under its name with this suffix, which an importer gives to C
#define STDCALL_EXPORT_SUFFIX "$stdcall"
// The memory model a module is compiled for, a string literal: `if (__MEMORY_MODEL__ === "gc")`
// generates the branch taken only (MLIRGenImpl::foldLiteralCompare)
#define MEMORY_MODEL_IDENTIFIER "__MEMORY_MODEL__"
// ...and the target's OS and architecture, as Node's process.platform and process.arch name them
#define TARGET_OS_IDENTIFIER "__OS__"
#define TARGET_ARCH_IDENTIFIER "__ARCH__"
// The constant op one of them generates: only a compare with it is decided while generating, as
// other values' literal types (a narrowed field's, `~1`'s) need not be what they hold at run time
#define COMPILE_TIME_CONSTANT_ATTR_NAME "ts.compile_time_constant"
#define OWN_DECLARED_NO_DROPS_ATTR_NAME "ts.own_declared_no_drops"
// `@keeps("p")` and `@borrows("this", "p")`: the facts of a function's body that its callers rely
// on (OWN_PARAMS_ATTR_NAME, OWN_RESULT_BOUNDED_ATTR_NAME), said in its signature, so every caller
// knows them - one in another module too, which reads them from the declaration it re-parses.
// `@keeps` names the parameters the function keeps: its callers move them in. `@borrows` names the
// arguments a generator's state object borrows: the caller owns the result, but it may not outlive
// them. `@lends` names the arguments the result is a borrow of (OWN_RESULT_BORROWS_ATTR_NAME): one
// for a plain borrow, whose caller owns nothing, or several for a borrowing record (own spec 32),
// whose caller owns the box; the result may not outlive any of them. -mm=own checks a body against what
// it says; the other memory models ignore all three. Each is a FuncOp attribute of argument indices.
#define KEEPS_DECORATOR "keeps"
#define BORROWS_DECORATOR "borrows"
#define LENDS_DECORATOR "lends"
#define OWN_DECLARED_KEEPS_ATTR_NAME "ts.own_declared_keeps"
#define OWN_DECLARED_BORROWS_ATTR_NAME "ts.own_declared_borrows"
#define OWN_DECLARED_LENDS_ATTR_NAME "ts.own_declared_lends"
// on a call whose result is memory nothing owns, as a constant is: gpuShared's (the GPU block's memory) and gpuLocal's
// (the thread's stack, on the CPU too). -mm=own frees none of it (OwnershipFacts.h's isConstantData)
#define OWN_CONSTANT_RESULT_ATTR_NAME "ts.own_constant_result"
// `@record`, beside `@lends`: the result is a borrowing record (own spec 32) - a box the caller owns,
// holding a borrow of each argument `@lends` names - not a borrow of one of them. An importer, which
// sees the declaration without its body, learns it only from this; a function another module can call
// that returns such a record has to say it. A unit attribute on the FuncOp.
#define RECORD_DECORATOR "record"
#define OWN_DECLARED_RECORD_ATTR_NAME "ts.own_declared_record"
// `@owned` on a declaration - a `declare function`, or a `declare class` or `declare namespace`,
// which says it of every function in it: the function is TypeScript compiled under the caller's
// memory model elsewhere (the default library's lib.d.ts declares what lib.ts defines), so under rc
// it returns a reference its caller owns (§9.24), as an imported `export`ed function does. An
// unmarked declaration may be C, or TypeScript that hands back a pointer into a buffer
// (`convertNumber`): nothing can be said of its result, and its callers keep retaining. Said on a
// function with a body it is ignored - a body is read, not trusted. rc and own read it alike (own: its
// result is the caller's to own, as a call of a function here that returns a new value is), except
// where a declaration says it lends its result (`@lends`, or a result type `this`): that is own's to
// go by. A unit attribute on the FuncOp.
// An array literal with a spread of run-time length (`[...xs]`, and the rest argument `f(...xs)` packs)
// is filled through a slot of its own, and what MLIRGen hands on is a read of that slot: this unit
// attribute on the `ts.Load` says it is the new array, born uncounted as a `ts.CreateArray` is. Under rc
// a call given it holds it across the call and gives it back after (OwnedReturnConsumptionPass), as for
// `g([a, b])`; unmarked, `"".concat(...parts)` - Array.join - leaked the array and a count of every
// element on each call.
#define SPREAD_ARRAY_LITERAL_ATTR_NAME "__spread_array_literal"
// A `ts.CreateTuple` a union of tuples cast to a member makes of the member the union holds (MLIRGen castFromUnion,
// TSLANG 216): what it reads of that member, and values that hold no block - a borrow of the union, as the member that
// already is the target is, not a new tuple. -mm=own's borrowedParam sees through it.
#define OWN_UNION_MEMBER_TUPLE_ATTR_NAME "__union_member_tuple"
#define OWNED_DECORATOR "owned"
#define DECLARED_OWNED_RESULT_ATTR_NAME "ts.declared_owned_result"
// a declaration of the default library's (lib.d.ts): a module closed to the program, which no unseen module extends -
// a call of its method through a vtable the program overrides nowhere is that method (#2062)
#define DEFAULT_LIB_DECLARATION_ATTR_NAME "ts.default_lib_declaration"
// A method whose result type is `this`: it returns the object it is called on, on every path, not
// another of its type nor a borrow of something in it. Called on a value the caller owns no more
// after the call - a temporary - the result is that value, the caller's to own (own spec 78). A unit
// attribute on the FuncOp, set by MLIRGen beside OWN_DECLARED_LENDS_ATTR_NAME naming `this`.
#define OWN_DECLARED_RETURNS_THIS_ATTR_NAME "ts.own_declared_returns_this"
// a method with no result type written whose every `return` gives `this`: a call of it on an object of a subclass is of
// that subclass, as TypeScript's `this` type has it (#1969). Read by MLIRGen only
#define RETURNS_THIS_ATTR_NAME "ts.returns_this"
// Beside OWN_DECLARED_LENDS_ATTR_NAME: no `@lends` said it, the result type `this` did. For a function
// no other module calls, -mm=own goes by its body and drops it (a declared `@lends` would want every
// other fact declared too).
#define OWN_IMPLIED_LENDS_ATTR_NAME "ts.own_implied_lends"
// `@copies`: inside this function -mm=own may copy an array whose elements own nothing where it cannot
// prove one owner (own spec 71), as it copies a string anywhere. A copy of an array can be told from
// the array - a change to one is not a change to the other - so only a function that says so makes
// one: reduce's accumulator, which starts as an element. The other models ignore it. A unit attribute.
#define COPIES_DECORATOR "copies"
#define OWN_DECLARED_COPIES_ATTR_NAME "ts.own_declared_copies"
// `@sharesElements`, on a generic method or function that gives an element a second place (`slice`,
// `concat`, `fill`): made for a type argument that owns a block of its own and is not a string, an
// `any` or a Shared<T> (an object, an array), it is marked with that type (OWN_CANNOT_SHARE_ATTR_NAME,
// a string attribute). -mm=own cannot give such an element a second owner (own spec 73): the body
// stops the program if it is ever reached, and a call to it is an error. The other models ignore it.
#define SHARES_ELEMENTS_DECORATOR "sharesElements"
#define OWN_CANNOT_SHARE_ATTR_NAME "ts.own_cannot_share"
// A module `const` beside top-level code (GenContext::rootFunctionConst) is a global the module's code stores once,
// where it is declared: -mm=own takes it for one no call writes, as a const its initializer sets (TSLANG 191)
#define WRITTEN_ONCE_GLOBAL_ATTR_NAME "ts.written_once"
// the priority a module's global takes for its own constructor when its initializer runs at start-up, given in the
// order of the source as the class static constructors' are (MLIRGen reserveGlobalConstructorPriority, TSLANG 191)
#define GLOBAL_CONSTRUCTOR_PRIORITY_ATTR_NAME "ts.ctor_priority"
// `@immortalizes` names the parameters the function keeps for good, in an append-only global (a
// keeper, docs/superpowers/specs/2026-10-25-own-immortal-keepers-design.md): its callers make each
// argument immortal. Checked against a body; trusted on a declaration, a C function that keeps a
// callback for good. A FuncOp attribute of argument indices.
#define IMMORTALIZES_DECORATOR "immortalizes"
#define OWN_DECLARED_IMMORTALIZES_ATTR_NAME "ts.own_declared_immortalizes"
// the names of the arguments of a function that says any, for -mm=own's errors about it
#define OWN_DECLARED_PARAM_NAMES_ATTR_NAME "ts.own_declared_param_names"

// The process-heap allocator of a Windows module (TypeScript/ProcessHeap.h), which ProcessHeapPass
// calls instead of the C runtime's. Defined by the async runtime library a program links,
// TypeScriptRuntime.dll and the JIT - and, served by mimalloc, by TypeScriptMimalloc.lib, which an
// executable links ahead of the async runtime.
#define PROCESS_HEAP_MALLOC "__tslang_heap_malloc"
#define PROCESS_HEAP_CALLOC "__tslang_heap_calloc"
#define PROCESS_HEAP_REALLOC "__tslang_heap_realloc"
#define PROCESS_HEAP_FREE "__tslang_heap_free"
#define PROCESS_HEAP_ALIGNED_ALLOC "__tslang_heap_aligned_alloc"
#define DLL_EXPORT "dllexport"
#define DLL_IMPORT "dllimport"
#define DLL_NAME "dllname"
#define LINK_NAME "linkname"
// @cppname("int Methods::scaled(int)"): @linkname under the symbol the target's C++ compiler gives
// that declaration (see CppMangler.h)
#define CPP_NAME "cppname"
// A class laid over an existing C++ object: its vtable is the C++ one (see ClassInfo::isCppVTable)
#define CPP_VTABLE "cpp"
// `@final class C`: no class may extend C, so a call on a value of type C is a direct call to the
// method C has (docs/superpowers/specs/2026-10-19-final-classes-design.md)
#define FINAL_DECORATOR "final"
// `@value class C` / `@value interface R`: a type whose values are copied, not shared - no identity,
// no vtable, no base (docs/superpowers/specs/2026-10-24-value-types-design.md)
#define VALUE_DECORATOR "value"
// `@atomic class`: objects several threads may use at once (ClassInfo::isAtomic). On a variable,
// an atomic load and store (MLIRGenVariables).
#define ATOMIC_DECORATOR "atomic"
// `@weak parent: Node | null`: a field that does not own its object (own spec 93). Under -mm=own a
// WeakRef whose every read is checked; under gc and none an ordinary field; an error under rc.
#define WEAK_DECORATOR "weak"
// `@sharedElements class Map<K, V>`: a container that keeps what it is given and hands out
// borrows of it. Under -mm=own each of its type arguments has to be a value, a string (copied) or
// a Shared<T> handle (counted): an object, whose block has one owner, goes through Shared<T>.
// The other memory models ignore it.
#define SHARED_ELEMENTS_DECORATOR "sharedElements"
// `@dictionary class ObjectDictionary<T>`: the value of a string index signature (`{ [key: string]: T }`,
// `{ [k]: v }` with a key known only at run time). Outside the class, `d.name` and `d["name"]` are its
// entries, never its members (ClassInfo::isDictionary).
#define DICTIONARY_DECORATOR "dictionary"
// next(value) of a generator typed Generator<T, TReturn, TNext>: the value, the parameter of its next(), is what
// the `yield` it resumes evaluates to
#define GENERATOR_SENT_NAME ".sent"
// ...of a TNext that holds undefined
#define GENERATOR_SENT_OR_UNDEFINED_NAME ".sent_or_undefined"
// return(v) / throw(e) of a generator typed Generator<...>: how the paused generator resumes - 0 as next() asks,
// 1 throwing GENERATOR_THROWN_NAME at its yield, 2 returning there (its finally blocks run)
#define GENERATOR_MODE_NAME ".mode"
#define GENERATOR_THROWN_NAME ".thrown"
// a generator's hidden method that finishes it, for a loop left early (-mm=own)
#define GENERATOR_CLOSE_NAME "__close"
// the box a tuple holds the alias it is in by (`type Ast = number | [string, Ast, Ast]`)
#define RECURSIVE_ALIAS_BOX_SUFFIX "[box]"
// the element of an alias that is an array of itself (MLIRGenImpl::getArrayOfRecursiveElement)
#define RECURSIVE_ALIAS_ELEMENT_SUFFIX "[number]"
#define OBJECT_DICTIONARY_CLASS_NAME "ObjectDictionary"
// in the name of a class expression whose name another class has: what follows the name written (renameClassExpressionsOfOneName)
#define CLASS_EXPRESSION_COPY_MARK "$ce"
// the default library's function a spread of a dictionary into a new one calls
#define OBJECT_DICTIONARY_ASSIGN_NAME "objectDictionaryAssign"
// the default library's functions Object.values, Object.entries and Object.fromEntries of a dictionary call
#define OBJECT_DICTIONARY_VALUES_NAME "objectDictionaryValues"
#define OBJECT_DICTIONARY_ENTRIES_NAME "objectDictionaryEntries"
#define OBJECT_DICTIONARY_FROM_ENTRIES_NAME "objectDictionaryFromEntries"
// On a `ts.ThisVirtualSymbolRef` (a method's) or a `ts.VirtualSymbolRef` (an accessor's): the
// receiver's class is @final, but defined in another module, so the call still goes through the
// vtable. The slot holds the method the reference names, which
// -mm=own calls the way it calls that module's function: its `__own_no_drops` applies.
#define FINAL_RECEIVER_ATTR_NAME "__final_receiver"

// What a program build makes null the vtable slots no virtual call names by (#1339, ProgramClassFacts.h): on the
// module, the method names its virtual calls read a slot by and the classes it reads by name; on a class vtable
// the module defines, its class, the class's bases and [position, method name] of each slot of a method
#define VIRTUAL_SLOT_READS_ATTR_NAME "tslang.virtual_slot_reads"
#define VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME "tslang.virtual_slot_read_by_name"
#define VIRTUAL_SLOT_CLASS_ATTR_NAME "tslang.virtual_slot_class"
#define VIRTUAL_SLOT_BASES_ATTR_NAME "tslang.virtual_slot_bases"
// ...and every class it extends, those of a library too
#define CLASS_ANCESTORS_ATTR_NAME "tslang.class_ancestors"
#define VIRTUAL_SLOT_METHODS_ATTR_NAME "tslang.virtual_slot_methods"
// ...and the driver's plan, carried out after -mm=own's passes: on a vtable, the positions of the slots to make null;
// on the module, the functions to make private
#define VIRTUAL_SLOT_NULL_ATTR_NAME "tslang.virtual_slot_null"
#define VIRTUAL_SLOT_PRIVATE_ATTR_NAME "tslang.virtual_slot_private"
// On a `ts.SafeCast`: a base's field read through a subclass that declared it again with a type of
// its own (`v: number` over `v: number | string`). A store through it is of that declared type, as a
// store to a field of the subclass's own would be - unlike a variable a test narrowed, which may
// still be given anything its declaration allows
#define DECLARED_FIELD_VIEW_ATTR_NAME "__declared_field_view"
// On a ts.SafeCastOp: a read of a @weak field under -mm=own (own spec 93), the declared type over the
// !ts.weak_ref slot's load. A store writes a WeakRef through it; an identity comparison reads the raw
// pointer instead (MLIRGenImpl::weakFieldRead / rawWeakFieldRead).
#define WEAK_FIELD_VIEW_ATTR_NAME "__weak_field_view"
// the old name of @cpp, an error now: unknown, it would leave the class an ordinary one
#define CPP_VTABLE_OLD_NAME "cppvtable"
// A @cpp method's C++ return type has a destructor or a copy constructor (see
// mlirGenClassCppVTableHiddenReturn)
#define CPP_NON_TRIVIAL "cppnontrivial"
// @slot(N) on a method of a @cpp class: a C++ virtual method, slot N of the vtable (counted
// from 0, a base class's slots included); a method without it isn't virtual (see MethodInfo::cppSlot)
#define CPP_SLOT "slot"
// @virtual on a method of a @cpp class: a C++ virtual method whose slot the compiler numbers for the
// target's C++ ABI from the declaration order, as the C++ compiler does (mlirGenClassCppVirtualSlots).
// Its class declares every virtual method of its own, in the C++ header's order.
#define CPP_VIRTUAL "virtual"
// @destructor on a method of a @cpp class: the C++ virtual destructor - one slot under MSVC, two under
// the Itanium ABI. It can't be called: the two ABIs call it differently.
#define CPP_DESTRUCTOR "destructor"
// @vtablesize(N) on a @cpp class: its vtable has N slots, a base class's included, so a class extending
// it numbers its @virtual methods from N. Written into __decls for a class whose size is known.
#define CPP_VTABLE_SIZE "vtablesize"
// The name of a C++ overload after the first one declared, `write#1` (see mlirGenClassCppOverloadNames)
#define CPP_OVERLOAD_SEPARATOR "#"
// On a call (CallIndirect, then CallInternal or Invoke): the index of the argument that is the hidden
// pointer the callee returns a record through, which LowerToLLVM marks `sret` for the target to pass
// it where the C++ ABI does (X8 on AArch64)
#define SRET_ARG_ATTR_NAME "ts.sret_arg"
// On a call: it calls a C++ method (of a @cpp class), whose arguments narrower than 32 bits
// LowerToLLVM marks zeroext / signext, as a C++ caller extends them (clang relies on it)
#define CPP_CALL_ATTR_NAME "ts.cpp_call"
// On a function: a C++ method implemented in tslang (a method with a body of a @cpp class),
// called by C++, whose results narrower than 32 bits LowerToLLVM extends as C++ callers expect
#define CPP_METHOD_ATTR_NAME "ts.cpp_method"

#if __LP64__
#define TRAMPOLINE_SIZE 48
#else
#define TRAMPOLINE_SIZE 40
#endif

#define TS_ATTR(attr) mlir::StringAttr::get(rewriter.getContext(), attr)
#define IDENT(name) mlir::Identifier::get(name, rewriter.getContext())
#define NAMED_TS_ATTR(name, attr) mlir::ArrayAttr::get(rewriter.getContext(), {TS_ATTR(name), TS_ATTR(attr)})

#define DATA_VALUE_INDEX 0
#define THIS_VALUE_INDEX 1

// An interface value is { vtable, this }, sharing the indexes above with every other pair-shaped
// value. The runtime type tag of whatever `this` points at, which an interface needs for the same
// reason an `any` box does - the interface type carries only a name, so the layout behind `this`
// is not recoverable from it - is the vtable's first slot (INTERFACE_VTABLE_TYPE_SLOT): the vtable
// is made for that type, the class's or the object literal's.

// A bound or hybrid function value is { func, this, type }, and the third word is there for the
// same reason as an interface's: the `this` of a closure is its capture box, heap-allocated and
// not named anywhere in the function type, so nothing could give it back. The tag makes it
// releasable through the box's own routine.
//
// Null for every function value that is not a closure over captured variables - a plain function
// pointer, a bound method, an interface's method slot - which is what keeps `obj.m` from taking
// ownership of `obj`. Only CreateBoundFunctionOp builds one of these, so there is no path that
// leaves the slot undefined. See section 9.33.
#define CLOSURE_TYPE_INDEX 2

#define ARRAY_DATA_INDEX 0
#define ARRAY_SIZE_INDEX 1
#define ARRAY_CAPACITY_INDEX 2

#define OPTIONAL_VALUE_INDEX 0
#define OPTIONAL_HASVALUE_INDEX 1

#define UNION_TAG_INDEX 0
#define UNION_VALUE_INDEX 1

#define ANY_SIZE 0
#define ANY_TYPE 1
#define ANY_DATA 2

// Every heap block reserves eight bytes in front of its payload (CompileOptions::heapBlockHeaderBytes):
//
//   | 4 bytes: a string's length (unused in other blocks) | 4 bytes: the header word | payload... |
//
// The word is 32 bits on every target. Static blocks - string literals - carry the same header, the
// word set to this marker, so that a payload pointer is one shape whether it names heap or static
// storage and a release can tell the two apart before calling free.
//
// All bits set, so the marker is the same value whatever the endianness, and it
// is not a value a real count reaches. It is deliberately not zero: a zeroed word is what a
// fresh heap block reads.
//
// Under `-mm=rc` the word holds a live reference count: _MemoryAlloc writes zero into it, and
// a block is freed when a release takes it back to zero (§9.6, §9.24). Under `gc` and `none`
// nothing reads it and nothing writes it - only the static side below is pinned in every model,
// because it is the side that changes a global's layout and so cannot be retrofitted without an
// ABI break. See docs/reference-counting-evaluation.md sections 9.5 and 9.24.
#define HEAP_BLOCK_IMMORTAL -1
#define HEAP_BLOCK_WORD_BITS 32

// The top bit of a counted block's header word says the block is shared: other threads may hold
// references to it, so its count changes are atomic (OwnershipRoutineLogic::emitIncRef and
// emitDecRef). The rest of the word is the count, which never grows into the bit. A block's bit
// is set once, by the thread that holds it before any other can reach it, and never cleared.
// HEAP_BLOCK_IMMORTAL has the bit set too, so an immortal test always comes first. It is the
// word's top bit: 1 << (HEAP_BLOCK_WORD_BITS - 1).

// Under -mm=own a class object's header word holds no count of its own (one owner frees it), so it
// holds the number of WeakRef<T>s to the object instead (own spec 84): the low half of the bits below
// the dead bit (the table below). An object freed while WeakRefs remain releases its fields and keeps its block
// as a tombstone, its word the count with the dead bit set; WeakRef.deref() gives undefined for it,
// and the last WeakRef to go frees the block (the word is then the dead bit alone). Immortal still
// means every bit set, tested first. OwnershipRoutineLogic::emitWeakIncRef, emitWeakDecRef,
// emitFreeOrBury.
//
// The word under own, whole (own rc fallback design, section 1):
//
//   | bits    | meaning                                                      |
//   | all set | HEAP_BLOCK_IMMORTAL, tested first                            |
//   | 31      | shared bit (atomic changes, set by the share routine)        |
//   | 30      | dead bit: a tombstone kept for WeakRefs                      |
//   | 15-29   | extra owners: owners beyond the first, kept by               |
//   |         | --own-fallback=count (a `__own_counted` retain adds one)     |
//   | 0-14    | weak count                                                   |
//
// So 0 is one owner and no WeakRef - every block but a counted or weakly referred one - and a
// release under own tests `word == 0` first and frees; any other word takes the slow path: immortal
// is left alone, extra owners lose one, and with none the caller was the last owner (it destroys the
// block, and buries it while WeakRefs remain). It is rc's count minus one: rc's first owner is
// own's implicit one. An increment that would overflow either count makes the block immortal
// instead (a leak, never a double free). OwnershipRoutineLogic::emitExtraIncRef,
// emitOwnReleaseIsLast. The two counts split what is below the dead bit in equal halves:
#define OWN_EXTRA_OWNERS_SHIFT(bits) (((bits) - 2) / 2)

// Runtime type descriptor.
//
// The ANY_TYPE slot of an "any" box, and the UNION_TAG_INDEX slot of a tagged union, both
// hold a "type tag": a pointer to the NUL-terminated type name, which is what `typeof`
// returns. That name is stored immediately after a fixed-size descriptor record, so the
// descriptor for a tag is reachable at `tag - sizeof(descriptor)` - the same
// header-in-front-of-payload arrangement used for heap blocks. The trailing name is a byte
// array, so it never needs padding in front of it and that offset is exactly the record
// size on every target.
//
// This makes the layout below a cross-module contract even though each module emits its
// own internal-linkage descriptors: a tag produced by one module is read back by another
// (and GpuRuntime.c's GpuTypeRecord says it again).
// Fields may be added, but never reordered or resized, and a new one goes immediately before
// the name's length, as the block header has to stay last - see TYPE_DESCR_BLOCK_HEADER.
// (the default library's keys adapters read it too: a change of the record raises ANY_KEYS_CONTRACT_VERSION)
#define TYPE_DESCR_KIND 0
// For a tuple, an id of its layout - its fields' names and types (TypeOfOpHelper::layoutIdOf) -
// for an interface, an id of its name (which interface a union of interfaces holds, every one's tag
// being "interface": ts.IsTypeTagOf), for a function an id of its signature, and 0 for anything else. A cast from `any` to an object type compares it with the type's own
// (ts.IsTupleOfLayout): the box says only "tuple", and a tuple of other fields read as the type's
// was garbage (`{ n: 5 }` holds an s32, read as a number). Computed from the type's text, so a
// tuple boxed by one module matches the same type in another.
#define TYPE_DESCR_LAYOUT 1
// in a tuple's id: its fields have names, it is an object literal's (an object held in the box itself)
#define LAYOUT_HAS_NAMES 1
// Address of the type's release routine, or null when the type owns no heap memory - null
// says "nothing to release", not "unknown". Generated by OwnershipRoutineLogic.
#define TYPE_DESCR_RELEASE 2
// Address of the type's retain routine, on the same terms as the release slot. Both exist
// because a tagged union carries its payload inline: copying or dropping one has to retain
// or release a value whose type is only known at run time, and the tag is what knows it.
#define TYPE_DESCR_RETAIN 3
// Address of the type's share routine (`Shared.share`, OwnershipRoutineLogic::getOrCreateShareRoutine),
// on the same terms again: it sets the shared bit of every block a value whose type is only known
// at run time reaches. Null under every model but `rc` and `own`.
#define TYPE_DESCR_SHARE 4
// For a function type, the address of the adapter that calls a function of the type held in an
// `any` - `(box: any, args: any[]) => any`, made when the function is boxed (user ruling 11-18,
// MLIRGenImpl::ensureAnyCallAdapter) - and null for any other type, or when none was made.
#define TYPE_DESCR_CALL 5
// For a tuple, class, interface or array type, the address of the adapter that reads a key of a value of
// the type held in an `any` - `(box: any, op: number, key: any, value: any) => any`, made when the value
// is boxed (user ruling 11-19, MLIRGenImpl::ensureAnyKeysAdapter): op ANY_KEYS_OP_GET is `box[key]`,
// undefined for a key the type does not have, ANY_KEYS_OP_HAS is `key in box`, a boolean, and
// ANY_KEYS_OP_SET is `box[key] = value`, `value` (a TypeError for a key the type has not got, a method, or
// an accessor with no setter: no key is added). Null for any other type, or when none was made.
#define TYPE_DESCR_KEYS 6
#define ANY_KEYS_OP_GET 0
#define ANY_KEYS_OP_HAS 1
#define ANY_KEYS_OP_SET 2
// the value's keys, a string[] as `for...in` and Object.keys give them: an array's or a string's indices, an
// object's or a tuple's field names, a class object's public fields (its actual class's, base class first; an
// optional one only while set) - an accessor or a method is no key of an instance, as in JavaScript. A value
// that is no object (a number, null) has none.
#define ANY_KEYS_OP_KEYS 3
// `delete box[key]`: a dictionary's entry deleted (a TypeError when it is sealed or frozen); the keys of any other
// value are fixed when it is made, a TypeError
#define ANY_KEYS_OP_DELETE 4
// how far the value is closed, a number (Object.isExtensible, isSealed, isFrozen of an `any`): a dictionary's 0 open,
// 1 no key added, 2 nor deleted, 3 nor any value written; an array's 0 (it grows); another object's 2 (its keys are
// fixed); what is no object 3
#define ANY_KEYS_OP_CLOSED 5
// Object.preventExtensions, seal, freeze of an `any`: a dictionary closed as far as `value` (1, 2, 3); any other value
// as it was
#define ANY_KEYS_OP_CLOSE 6
// What a program and the default library it takes adapters from (SHARED_LIB_KEYS_CONTRACT) agree on. Raise it when any
// of these changes: an adapter's signature, an ANY_KEYS_OP_* number, the layout of a box, who owns an adapter's result,
// a type descriptor's record (TYPE_DESCR_*), the vtable's slot of the member table (CLASS_VTABLE_MEMBERS_SLOT), or that
// table's header (MEMBERS_HEADER_*).
#define ANY_KEYS_CONTRACT_VERSION 1
// The two halves of a heap block's header (CompileOptions::heapBlockHeaderBytes), 32 bits each. First the length of
// the name: a tag is read as a string (below), and a string's length is there
#define TYPE_DESCR_TEXT_LENGTH 7
// Then the header word, last so that it sits immediately in front of the name bytes. A tag is a
// `typeof` result, and `typeof x` can be assigned to a `string` and released like any other
// string - so a tag has to look like a payload with an immortal block header, exactly as a
// string literal does, on top of being a name preceded by a descriptor. Both reads work off
// the same pointer: the word in front of `tag` is the marker, `tag - sizeof(record)` the record.
#define TYPE_DESCR_BLOCK_HEADER 8

// Coarse category of the described type. These correspond one-to-one with the names
// TypeOfOpHelper::typeOfAsString reports, and are derived from that name so the two cannot
// drift apart - see TypeOfOpHelper::typeKindFromName.
#define TYPE_KIND_UNKNOWN 0
#define TYPE_KIND_NUMBER 1
#define TYPE_KIND_STRING 2
#define TYPE_KIND_BOOLEAN 3
#define TYPE_KIND_CHAR 4
#define TYPE_KIND_ARRAY 5
#define TYPE_KIND_TUPLE 6
#define TYPE_KIND_OBJECT 7
#define TYPE_KIND_CLASS 8
#define TYPE_KIND_INTERFACE 9
#define TYPE_KIND_FUNCTION 10
#define TYPE_KIND_SYMBOL 11
#define TYPE_KIND_UNDEFINED 12
#define TYPE_KIND_NULL 13
#define TYPE_KIND_BIGINT 14

#define DEFAULT_LIB_DIR "defaultlib"
#define DEFAULT_LIB_NAME "TypeScriptDefaultLib"

// The compiled default-lib binaries (dll/ and lib/) are stored in per-build
// subfolders so debug and release artifacts can ship side by side. The
// declaration files (*.d.ts, generics/) are build-mode independent and stay at
// the defaultlib root.
#define DEFAULT_LIB_BUILD_DIR_RELEASE "release"
#define DEFAULT_LIB_BUILD_DIR_DEBUG "debug"

// ...and then per memory model, because a default lib is not model-neutral. Under `-mm=gc` it
// allocates through Boehm and drags libgc in with it; under `-mm=rc` it initialises the block
// header's reference count and follows the +1 return convention (§9.24); under `-mm=none` it
// does neither. Linking one model's library into another model's program is the case §9.7
// warns about, and it is the largest instance of it, since every program that does not pass
// `--no-default-lib` links this one.
//
// The model name is exactly `memoryModelName()`, so the directory and the `-mm=` flag cannot
// drift apart.
#define DEFAULT_LIB_KIND_STATIC "lib"
#define DEFAULT_LIB_KIND_SHARED "dll"

// ...and, outermost under lib/ or dll/, per target, as the LLVM triple names it: arch, vendor, OS
// and environment, each the canonical name LLVM gives the parsed component, so the spellings of
// one target (i686/i386, an Android API level, an MSVC version) share a tree. Every target is
// keyed this way, the host included. There is no fallback to another target's tree: a library
// built for one links into a program for another only to fail on every symbol.
//
// Layout: defaultlib/{lib,dll}/<arch>/<vendor>/<os>/<env>/{debug,release}/{gc,rc,none}/, e.g.
// defaultlib/lib/x86_64/pc/windows/msvc/release/gc or defaultlib/lib/aarch64/unknown/linux/android/
// release/gc. Everything else (*.d.ts, generics/, ...) stays at the defaultlib root, shared by
// every build. Composed in ONE place, getDefaultLibSubDir (tslang/tslang/defaultlib.cpp), which
// the linker, the JIT, --install-default-lib and --print-default-lib-dir all call; the build
// scripts ask --print-default-lib-dir rather than spelling the path out.

#define DEBUG_SCOPE "current"
#define CU_DEBUG_SCOPE "compileUnit"
#define FILE_DEBUG_SCOPE "file"
#define SUBPROGRAM_DEBUG_SCOPE "function"
#define BLOCK_DEBUG_SCOPE "block"
#define NAMESPACE_DEBUG_SCOPE "block"
#define DEBUG_SCOPE_FOR_SUBPROGRAM "scope_for_subprogram"

#define FIRST_GLOBAL_CONSTRUCTOR_PRIORITY 100
#define LAST_GLOBAL_CONSTRUCTOR_PRIORITY 1000
// --emit=exe and dll (CompileOptions::constructorOrder): above those an object given or a library has, each import's
// in turn, then the program's
#define FIRST_IMPORT_CONSTRUCTOR_ORDER 50000
// --emit=obj of a module that imports others: this, and its import depth above it (CompileOptions::importDepth), so it
// runs after the modules it imports whichever order the objects are linked in; below the orders of --emit=exe
#define IMPORTER_OBJECT_CONSTRUCTOR_ORDER 40000
#define PROGRAM_CONSTRUCTOR_ORDER 60000
// --emit=exe and dll with such an object given (--obj): the modules it may import, compiled with the program, from here
// in turn, below it (#2649)
#define FIRST_IMPORT_BEFORE_OBJECT_CONSTRUCTOR_ORDER 30000

#endif // DEFINES_H_