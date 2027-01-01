#ifndef MLIR_TYPESCRIPT_OWNERSHIPFACTS_H
#define MLIR_TYPESCRIPT_OWNERSHIPFACTS_H

#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/Defines.h"
#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <optional>

// What -mm=own's two passes both need to read the ownership ops: which op is a view of the block
// its operand holds, where a value was made, which ops are calls and places. See
// docs/superpowers/specs/2026-09-24-own-memory-model-design.md, sections 3.2, 3.3 and 14.

namespace own_facts
{

namespace mlir_ts = mlir::typescript;

// Is anything going to read this value? A use that is itself dead - a `ts.Cast` of it that
// nothing reads - is not one: the canonicalizer deletes the pair. Nor is a chain of them: a narrowed place
// is taken out of its union and that is a `ts.SafeCast`, unread where the program does not name it again (#2899). (--di's
// record of it only names it to the debugger.)
inline bool hasLiveUse(mlir::Value value)
{
    for (auto *user : value.getUsers())
    {
        if ((!mlir::wouldOpBeTriviallyDead(user) && !mlir::isa<mlir_ts::DebugVariableOp>(user)) || llvm::any_of(user->getResults(), hasLiveUse))
        {
            return true;
        }
    }

    return false;
}

// Erases a read with no live use, and the dead uses it has.
inline void eraseWithDeadUses(mlir::Operation *op)
{
    llvm::SetVector<mlir::Operation *> dead;
    dead.insert(op);
    for (size_t index = 0; index < dead.size(); index++)
    {
        dead.insert(dead[index]->user_begin(), dead[index]->user_end());
    }

    for (auto *deadOp : dead)
    {
        deadOp->dropAllReferences();
    }

    for (auto *deadOp : dead)
    {
        deadOp->erase();
    }
}

// The facts OwnershipSignaturePass pins on a call it resolved, and on a function whose callers all
// know them (spec 2.4, 3.2). Absent means rc's convention: every parameter borrowed, the result
// owned, and the callee may destroy anything it can reach.
//
// The parameters the callee keeps: the caller moves each such argument into the call.
#define OWN_PARAMS_ATTR_NAME "__own_params"
// The arguments a call's callee may store into a closure's capture box, or keep anywhere else (a field, an element, a
// global, an object, an array it pushes them into: #1383), itself or through a call it passes them to (an unknown
// callee: every argument that owns heap memory). --own-fallback=count counts such a capture or keep in the callee, so
// the caller's object is shared from then on, and any call may reach it there (#1373).
#define OWN_CAPTURED_ARGS_ATTR_NAME "__own_captured_args"
// On a function: the parameters it keeps (OWN_PARAMS_ATTR_NAME) that its body never takes into a
// field, an element, a global, a keeping call or an assigned owning local - one it returns on some
// paths only, one a callback family gives it to keep (spec 33). The inference releases each on the
// paths that do not move it, statically.
#define OWN_PARAMS_RELEASED_ATTR_NAME "__own_params_released"
// The arguments the result is a borrow of, as argument indices (the receiver is 0 for a method): the
// result may not outlive any of them. Alone, the caller owns nothing it gets back, and it names one
// argument. With OWN_RESULT_RECORD_ATTR_NAME it may name several (spec 32).
#define OWN_RESULT_BORROWS_ATTR_NAME "__own_result_borrows"
// Beside OWN_RESULT_BORROWS_ATTR_NAME: the result is a borrowing record (spec 32) - an object literal
// box the callee made, holding borrows of those arguments. The caller owns the box and releases it;
// the box's release (its interface's tag, OWN_RECORD_BORROWED_FIELDS_ATTR_NAME) frees only the
// fields the record owns.
#define OWN_RESULT_RECORD_ATTR_NAME "__own_result_record"
// Beside OWN_RESULT_RECORD_ATTR_NAME: the record is unboxed - a tuple value (`@value` or a type
// literal), not a box - and owns nothing: every field that holds a block borrows it. The caller owns
// nothing it gets back; the record is bounded by the arguments named as a boxed one is, and its
// releases, and those of the locals that hold it, give nothing back (spec 36).
#define OWN_RESULT_RECORD_UNBOXED_ATTR_NAME "__own_result_record_unboxed"
// Beside OWN_RESULT_BORROWS_ATTR_NAME naming one argument: the result is that argument itself, on
// every path (`return this`). Given a temporary the caller owns no more after the call, the result is
// the caller's own (spec 78).
#define OWN_RESULT_ITSELF_ATTR_NAME "__own_result_itself"
// Beside OWN_RESULT_BORROWS_ATTR_NAME naming one argument (a plain borrow, no record): the places every path reads the
// result through, from that argument down - [position, slot type] pairs as a chain has them (a field's position,
// OWN_INTERFACE_FIELD_POSITION through an interface, -1 for an element). The caller's chain of the result has these
// places, as if it had read them itself, not "anywhere under the argument": `this.near(n)` returning
// `this.lists[slot]` is not dropped by a call that only writes `this.bag` (TSLANG 236).
#define OWN_RESULT_PLACES_ATTR_NAME "__own_result_places"
// On the local an object literal of tuple type is built in, when it is an unboxed borrowing record
// (OWN_RESULT_RECORD_UNBOXED_ATTR_NAME): the fields it borrows.
#define OWN_RECORD_UNBOXED_FIELDS_ATTR_NAME "__own_record_unboxed_fields"
// ...beside it, when the record is a temporary (only given to calls that do not keep it, and read): a
// fresh value it holds keeps its own owner, the temporary's release, and the record borrows it too.
#define OWN_RECORD_TEMPORARY_ATTR_NAME "__own_record_temporary"
// The callee destroys nothing its caller can reach: no overwrite of a place it did not make, no
// assignment of a global, no call that may.
#define OWN_NO_DROPS_ATTR_NAME "__own_no_drops"
// The callee never throws: no `throw` in its body or in any function it calls, every call it makes
// resolved to functions of this module (OwnershipSignaturePass::computeNoThrow).
#define OWN_NO_THROW_ATTR_NAME "__own_no_throw"
// The function that throws where an interface's optional field is written and the object is without it
#define OPTIONAL_FIELD_NO_PLACE_NAME ".optional_field.no_place"
// On a call that never throws: the names of the fields its callee, and the functions it calls, use, "[]" for an array's
// elements (OwnershipSignaturePass::computeNoThrow).
#define OWN_USED_PLACES_ATTR_NAME "__own_used_places"
// On a ts.TakeOutOfField of an interface's optional field: the object may be without it, and its place is then null
#define OWN_FIELD_MAY_BE_MISSING_ATTR_NAME "__own_field_may_be_missing"
// ...or that the field keeps the value: whoever read it gets an extra owner of it (takeReturnedFields)
#define OWN_FIELD_KEEPS_VALUE_ATTR_NAME "__own_field_keeps_value"
// Beside it, for each used field that may hold an object: [its name, the type of the object it is in, the field's type].
#define OWN_USED_OWNERS_ATTR_NAME "__own_used_owners"
// Beside them: one of those functions reaches objects by another way than its arguments - a global, captured variables. A
// place it uses may be read there, so it is not emptied for the call (#2865).
#define OWN_REACHES_OUTSIDE_ATTR_NAME "__own_reaches_outside"
// The callee destroys nothing its caller can reach but the old values of the places it overwrites:
// [position, slot type] pairs - a field's position (OWN_INTERFACE_FIELD_POSITION for a field reached
// through an interface), -1 for an element - judged as those stores would be if they were the
// caller's own (OwnershipInferencePass::overwritesChain).
#define OWN_DROP_FIELDS_ATTR_NAME "__own_drop_fields"
// Beside OWN_DROP_FIELDS_ATTR_NAME, one for each of its places: the argument of the call whose object owns the place -
// the callee reaches it from that parameter through fields of classes, which own what they hold, and elements of
// arrays, or it is the parameter itself (`this._keys` of `d.set(k, v)`) - or -1: reached otherwise. A borrow of
// something apart from that argument is not dropped by it (OwnershipInferencePass::argumentOwnsApart, TSLANG 216).
#define OWN_DROP_FIELD_OWNERS_ATTR_NAME "__own_drop_field_owners"
// Beside OWN_DROP_FIELDS_ATTR_NAME, one for each of its places: the class storage the field is declared in
// (fieldOwnerStorage), or none where that is not known - an element, a tuple's field, a place of a library of an older compiler.
// Two fields at one position, of one type, in classes apart are two places: a store into one frees nothing the other
// holds (#2582: `this.own = new Dev()` of a Prof ended a borrow of a Sample's `device`).
#define OWN_DROP_FIELD_CLASSES_ATTR_NAME "__own_drop_field_classes"
// A virtual call that may destroy anything only because another module may override the method it
// names (TSLANG 48): the method's symbol, for the error that a borrow ends there
#define OWN_OVERRIDABLE_CALL_ATTR_NAME "__own_overridable_call"
// A call of functions defined here that may destroy anything because a call they reach, directly or
// through others, is such a virtual call (TSLANG 60): [the method's symbol, then the functions on the
// way to it, the callee first], for the same error
#define OWN_OVERRIDABLE_VIA_ATTR_NAME "__own_overridable_via"
// On a `ts.ReleaseSlot` of a field: a fill of the field, tested empty on the way (fillsEmptyField,
// TSLANG 47), which frees nothing. The signature pass decides it, with what calls in between may write.
#define OWN_FILL_ATTR_NAME "__own_fill"
// The position a place reached through an interface is given: its position in the object is not
// known (spec 28)
constexpr int64_t OWN_INTERFACE_FIELD_POSITION = -3;
// The position of a captured variable's cell holding a string, assigned: the old string goes, and a
// string owns nothing else, so only a borrow that is a string may be it (spec 52)
constexpr int64_t OWN_CAPTURED_STRING_POSITION = -4;
// The position of a captured variable's cell holding a block (an object, an array), assigned: the old
// value goes with all it owns, and only the cell owns it, so only a borrow read through a captured
// variable's cell may be under it. A call given anything read through a variable a closure assigns
// is an error where it is made (checkArgumentsAssigned), so no parameter of the callee is under it.
constexpr int64_t OWN_CAPTURED_CELL_POSITION = -5;
// On a function whose body relies on a fact its callers cannot all know (a parameter it keeps, a
// result that borrows): why, for the error the body gets instead.
#define OWN_FACTS_LOST_ATTR_NAME "__own_facts_lost"
// A call of another module's `<class>..new`, from a library built under own: it allocates the
// object and hands it over, so the result is fresh (isFresh). Only such a library says so - it lists
// the function among its `__own_no_drops` - and only its blocks are ones this module may destroy:
// a block made under rc still carries a count its own module holds.
#define OWN_FRESH_RESULT_ATTR_NAME "__own_fresh_result"
// On rc's `ts.Retain` of a borrow on its way into a merge with a new value (`c ? e : new B(1)`), which own's dry run
// refused: the real run keeps it, as the merge's own reference to the block (USER RULING 2026-11-28), and the merge is
// the function's own (isFreshMerge). Made OWN_COUNTED_ATTR_NAME for the lowering.
#define OWN_MERGE_SHARE_ATTR_NAME "__own_merge_share"
// On a closure (`ts.CreateBoundFunction`, OWNS_CAPTURE_ATTR_NAME): the fields of its capture box
// whose captured variable its body assigns, itself or through a closure it builds over the same
// cell. A cell that borrows its value (a captured parameter's) cannot be assigned: the old value is
// the caller's.
#define OWN_ASSIGNS_CAPTURES_ATTR_NAME "__own_assigns_captures"
// The fields of a closure's capture box whose cell its body passes on to a closure that leaves the body (stored,
// returned, pushed, given to a call that keeps it), directly or through a closure it builds: OwnershipSignaturePass.
// A `for (let ...)` variable own leaves the loop's one (OWN_LOOP_SHARED_BINDING_ATTR_NAME) passed on that way from a
// closure made in the loop is refused, as one captured directly is: every such closure would see the last value.
#define OWN_PASSES_ON_CAPTURES_ATTR_NAME "__own_passes_on_captures"
// The arguments a generator's state object borrows from (OWN_BORROWING_FIELDS_ATTR_NAME): the
// result is the caller's to own, but no use of it may come after any of these arguments is given
// back, and it may not be kept anywhere that outlives them.
#define OWN_RESULT_BOUNDED_ATTR_NAME "__own_result_bounded"
// A call of a generator's creator: its result is the generator's state, typed as such or as an interface it
// meets (`: Generator<T>`) - stepping it runs the body on what the call was given (#1378).
#define OWN_GENERATOR_MAKER_ATTR_NAME "__own_generator_maker"
// A generator method's store of `this` into its box (`.this`), when the state borrows it: the store
// keeps nothing, so the method does not keep `this` (OwnershipSignaturePass::keeps).
#define OWN_STATE_BORROW_ATTR_NAME "__own_state_borrow"
// The globals a call may give a new value, by name: a store to one, or its release, in a callee or
// in a call it makes. A call that may drop and whose callees are not known may assign any of them
// (OWN_ASSIGNS_ANY_GLOBAL_ATTR_NAME). A read of a global ends at such a call (checkGlobalRead).
#define OWN_ASSIGNS_GLOBALS_ATTR_NAME "__own_assigns_globals"
#define OWN_ASSIGNS_ANY_GLOBAL_ATTR_NAME "__own_assigns_any_global"
// On the `ts.AddressOf` of a global of this module alone that no function gives another value - a `const` (#2944), or a
// `let` only the module's top-level code writes (#2947), which no call runs again: a call that may assign any global does
// not assign it (pinAssignedGlobals, checkGlobalRead)
#define OWN_NOT_ASSIGNED_BY_CALLS_ATTR_NAME "__own_not_assigned_by_calls"
// --own-fallback=count: a call given a value read out of a global it may give a new value
// (OwnershipSignaturePass::rejectGlobalArgumentsDropped), left to inference instead of refused: the read is
// counted across the call (checkGlobalRead, countFoldedConstRead), or the signature pass's error is given there.
#define OWN_GLOBAL_ARGUMENT_LENT_ATTR_NAME "__own_global_argument_lent"
// An immortal global (spec 25): a class-typed global of this module, not exported, whose only
// write is its initializer, which gives it an object made there (not a call's result) or another
// immortal global's. Like a
// string literal, its block is marked HEAP_BLOCK_IMMORTAL, so every release skips it, and a read of
// it owns nothing and may go anywhere. Pinned by OwnershipSignaturePass on the `ts.Global`, on
// every `ts.AddressOf` of it (isImmortalGlobalRead), and on the `ts.Store` that initializes it,
// whose lowering writes the header word.
#define OWN_IMMORTAL_GLOBAL_ATTR_NAME "__own_immortal"
// A keeper (docs/superpowers/specs/2026-10-25-own-immortal-keepers-design.md): an append-only array
// global of this module, never given another value, whose elements nothing takes out or overwrites.
// What it holds lives to the end of the program, so each value pushed into it is made immortal
// (ts.MakeImmortal). On every `ts.AddressOf` of it, which no global read is (the array is never
// replaced), and on every `ts.Load` of one of its elements (OWN_KEEPER_READ_ATTR_NAME), which is
// immortal and no place read.
#define OWN_KEEPER_GLOBAL_ATTR_NAME "__own_keeper_global"
#define OWN_KEEPER_READ_ATTR_NAME "__own_keeper_read"
// On a function: the parameters it keeps for good, in a keeper or through a callee that does
// (argument indices). Its callers make each argument immortal.
#define OWN_IMMORTALIZES_ATTR_NAME "__own_immortalizes"

// A call inside a try body is a `ts.Invoke` (`ts.InvokeHybrid` through a hybrid function): a
// terminator whose normal and unwind edges are its successors. It names its callee as a symbol, or
// is given the function value as its first call operand.

// The function a call names, or null when it goes through a value.
inline mlir::FlatSymbolRefAttr directCallee(mlir::Operation *op)
{
    if (auto callOp = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(op))
    {
        return callOp.getCalleeAttr();
    }

    if (auto callOp = mlir::dyn_cast<mlir_ts::CallOp>(op))
    {
        return callOp.getCalleeAttr();
    }

    if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op))
    {
        return invokeOp.getCalleeAttr();
    }

    return {};
}

// A function an object literal holds, read out of it as the constant it folds to (`const o = { make: (x) => new P(x) };
// o.make(i)`: a constant tuple of the functions' symbols): that function, named; else null
inline mlir::FlatSymbolRefAttr constantFieldFunction(mlir::Value value)
{
    auto extractOp = value ? value.getDefiningOp<mlir_ts::ExtractPropertyOp>() : mlir_ts::ExtractPropertyOp();
    auto constantOp = extractOp && extractOp.getPosition().size() == 1
                          ? extractOp.getObject().getDefiningOp<mlir_ts::ConstantOp>()
                          : mlir_ts::ConstantOp();
    auto elements = constantOp ? mlir::dyn_cast<mlir::ArrayAttr>(constantOp.getValue()) : mlir::ArrayAttr();
    if (!elements)
    {
        return {};
    }

    auto position = extractOp.getPosition().front();
    return position >= 0 && position < (int64_t)elements.size() ? mlir::dyn_cast<mlir::FlatSymbolRefAttr>(elements[position])
                                                                 : mlir::FlatSymbolRefAttr();
}

// The function value a call goes through, or null when it names its callee.
inline mlir::Value calleeValue(mlir::Operation *op)
{
    if (mlir::isa<mlir_ts::CallInternalOp, mlir_ts::CallIndirectOp, mlir_ts::CallHybridInternalOp,
                  mlir_ts::InvokeHybridOp>(op))
    {
        return op->getOperand(0);
    }

    if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op); invokeOp && !invokeOp.getCalleeAttr())
    {
        return invokeOp.getCallOperands().front();
    }

    return {};
}

// The arguments of a call, without the callee value of an indirect one.
inline mlir::OperandRange callArgs(mlir::Operation *op)
{
    if (mlir::isa<mlir_ts::CallInternalOp, mlir_ts::CallIndirectOp, mlir_ts::CallHybridInternalOp>(op))
    {
        return op->getOperands().drop_front();
    }

    if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op))
    {
        return invokeOp.getCalleeAttr() ? invokeOp.getCallOperands() : invokeOp.getCallOperands().drop_front();
    }

    if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeHybridOp>(op))
    {
        return invokeOp.getCallOperands();
    }

    return op->getOperands();
}

inline bool callNoDrops(mlir::Operation *op)
{
    return op->hasAttr(OWN_NO_DROPS_ATTR_NAME);
}

inline bool callNoThrow(mlir::Operation *op)
{
    return op->hasAttr(OWN_NO_THROW_ATTR_NAME);
}

// The name of a field, by its id in a tuple's or a class's storage: empty for one without a name
inline llvm::StringRef fieldIdName(mlir::Attribute id)
{
    if (auto name = mlir::dyn_cast_or_null<mlir::StringAttr>(id))
    {
        return name.getValue();
    }

    if (auto name = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(id))
    {
        return name.getValue();
    }

    return {};
}

inline llvm::ArrayRef<mlir_ts::FieldInfo> fieldsOfStorage(mlir::Type type)
{
    if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
    {
        type = refType.getElementType();
    }

    if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type))
    {
        type = classType.getStorageType();
    }
    else if (auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(type))
    {
        type = objectType.getStorageType();
    }

    return llvm::TypeSwitch<mlir::Type, llvm::ArrayRef<mlir_ts::FieldInfo>>(type)
        .Case<mlir_ts::ClassStorageType, mlir_ts::ObjectStorageType, mlir_ts::TupleType, mlir_ts::ConstTupleType>(
            [](auto storageType) { return storageType.getFields(); })
        .Default([](mlir::Type) { return llvm::ArrayRef<mlir_ts::FieldInfo>(); });
}

// The name of the place a reference is of, as OWN_USED_PLACES_ATTR_NAME names it: "[]" for an element, empty for a place
// without a name
inline llvm::StringRef placeIdName(mlir::Value ref)
{
    auto *def = ref.getDefiningOp();
    if (auto propertyRefOp = mlir::dyn_cast_or_null<mlir_ts::PropertyRefOp>(def))
    {
        auto fields = fieldsOfStorage(propertyRefOp.getObjectRef().getType());
        auto position = static_cast<size_t>(propertyRefOp.getPosition());
        return position < fields.size() ? fieldIdName(fields[position].id) : llvm::StringRef();
    }

    if (auto symbolRefOp = mlir::dyn_cast_or_null<mlir_ts::InterfaceSymbolRefOp>(def))
    {
        return fieldIdName(symbolRefOp.getIdentifier());
    }

    return mlir::isa_and_nonnull<mlir_ts::ElementRefOp>(def) ? llvm::StringRef("[]") : llvm::StringRef();
}

// May the callee use a place of the name `ref` has, of whatever object it reaches?
inline bool callMayUsePlace(mlir::Operation *call, mlir::Value ref)
{
    auto names = call->getAttrOfType<mlir::ArrayAttr>(OWN_USED_PLACES_ATTR_NAME);
    auto name = placeIdName(ref);
    return !names || (name.empty() || llvm::any_of(names.getAsRange<mlir::StringAttr>(), [&](mlir::StringAttr each) {
                         return each.getValue().empty() || each.getValue() == name;
                     }));
}

inline mlir::Type storageOfObject(mlir::Type type)
{
    if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
    {
        type = refType.getElementType();
    }

    auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type);
    return classType ? classType.getStorageType() : type;
}

// Is `inner` the storage `outer`, or a base class's in it?
inline bool storageHolds(mlir::Type outer, mlir::Type inner)
{
    return outer == inner || (mlir::isa<mlir_ts::ClassStorageType>(outer) &&
                              llvm::any_of(fieldsOfStorage(outer), [&](const mlir_ts::FieldInfo &field) {
                                  return mlir::isa<mlir_ts::ClassStorageType>(field.type) && storageHolds(field.type, inner);
                              }));
}

inline bool storageHasField(mlir::Type storage, llvm::StringRef name)
{
    return llvm::any_of(fieldsOfStorage(storage), [&](const mlir_ts::FieldInfo &field) {
        return fieldIdName(field.id) == name ||
               (mlir::isa<mlir_ts::ClassStorageType>(field.type) && storageHasField(field.type, name));
    });
}

// Does the callee reach no object by the class object `arg`: neither it nor a function it calls uses a field that may hold
// one, of the class, a base or a subclass of it? What it reads, writes and frees is then under its other arguments. (A field
// used through an interface or an object type is told by its name.)
inline bool callReachesNothingBy(mlir::Operation *call, mlir::Value arg)
{
    auto owners = call->getAttrOfType<mlir::ArrayAttr>(OWN_USED_OWNERS_ATTR_NAME);
    auto storage = mlir::isa<mlir_ts::ClassType>(arg.getType()) ? storageOfObject(arg.getType()) : mlir::Type();
    return owners && storage && !call->hasAttr(OWN_REACHES_OUTSIDE_ATTR_NAME) &&
           llvm::none_of(owners.getAsRange<mlir::ArrayAttr>(), [&](mlir::ArrayAttr used) {
               auto name = mlir::cast<mlir::StringAttr>(used[0]).getValue();
               auto owner = mlir::cast<mlir::TypeAttr>(used[1]).getValue();
               return name.empty() || (mlir::isa<mlir_ts::ClassStorageType>(owner)
                                           ? storageHolds(owner, storage) || storageHolds(storage, owner)
                                           : storageHasField(storage, name));
           });
}

// Is an object in a place of this type owned by the place alone: a class's, an object type's, an array of them? Not a
// handle (Shared, WeakRef), a function, `any`.
inline bool isOwnedByPlaceAlone(mlir::Type type, llvm::SmallPtrSetImpl<mlir::Type> &seen)
{
    // (a type that names itself: `type Json = number | Json[]`)
    if (!seen.insert(type).second)
    {
        return true;
    }

    if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
    {
        return llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return isOwnedByPlaceAlone(member, seen); });
    }

    if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
    {
        return isOwnedByPlaceAlone(optionalType.getElementType(), seen);
    }

    if (auto arrayType = mlir::dyn_cast<mlir_ts::ArrayType>(type))
    {
        return isOwnedByPlaceAlone(arrayType.getElementType(), seen);
    }

    return mlir::isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::StringType, mlir_ts::NumberType,
                     mlir_ts::BooleanType, mlir_ts::CharType, mlir_ts::EnumType, mlir_ts::LiteralType, mlir_ts::NullType,
                     mlir_ts::UndefinedType, mlir::IntegerType, mlir::FloatType, mlir::IndexType>(type);
}

// Does the callee reach what is under its arguments only, each step down by a place that alone owns what it holds? It then
// never comes to the place an argument is itself in: the owner is above it, and what is owned makes a tree.
inline bool callReachesDownOnly(mlir::Operation *call)
{
    auto owners = call->getAttrOfType<mlir::ArrayAttr>(OWN_USED_OWNERS_ATTR_NAME);
    auto module = call->getParentOfType<mlir::ModuleOp>();
    if (!owners || !module || call->hasAttr(OWN_REACHES_OUTSIDE_ATTR_NAME))
    {
        return false;
    }

    auto backReferences = module->getAttrOfType<mlir::ArrayAttr>(OWN_BACK_REFERENCE_FIELDS_ATTR_NAME);
    auto borrowing = module->getAttrOfType<mlir::ArrayAttr>(OWN_BORROWING_FIELDS_ATTR_NAME);
    return (!backReferences || backReferences.empty()) && llvm::all_of(owners.getAsRange<mlir::ArrayAttr>(), [&](mlir::ArrayAttr used) {
               auto owner = mlir::cast<mlir::TypeAttr>(used[1]).getValue();
               llvm::SmallPtrSet<mlir::Type, 8> seen;
               return isOwnedByPlaceAlone(mlir::cast<mlir::TypeAttr>(used[2]).getValue(), seen) &&
                      (!borrowing || llvm::none_of(borrowing.getAsRange<mlir::ArrayAttr>(), [&](mlir::ArrayAttr entry) {
                          auto typeAttr = mlir::dyn_cast<mlir::TypeAttr>(entry[0]);
                          return !typeAttr || storageOfObject(typeAttr.getValue()) == owner;
                      }));
           });
}

// ...by another way than its arguments (OWN_REACHES_OUTSIDE_ATTR_NAME)?
inline bool callMayReadPlaceOutside(mlir::Operation *call, mlir::Value ref)
{
    return call->hasAttr(OWN_REACHES_OUTSIDE_ATTR_NAME) && callMayUsePlace(call, ref);
}

// The places a call's callees may overwrite (OWN_DROP_FIELDS_ATTR_NAME), when that is all they
// destroy; none when they may destroy anything.
inline std::optional<llvm::SmallVector<std::pair<int64_t, mlir::Type>>> callDropFields(mlir::Operation *op)
{
    auto attr = op->getAttrOfType<mlir::ArrayAttr>(OWN_DROP_FIELDS_ATTR_NAME);
    if (!attr)
    {
        return std::nullopt;
    }

    llvm::SmallVector<std::pair<int64_t, mlir::Type>> places;
    for (auto entry : attr.getAsRange<mlir::ArrayAttr>())
    {
        places.push_back({mlir::cast<mlir::IntegerAttr>(entry[0]).getInt(), mlir::cast<mlir::TypeAttr>(entry[1]).getValue()});
    }

    return places;
}

// The class storage each place of callDropFields is declared in (OWN_DROP_FIELD_CLASSES_ATTR_NAME), null where it is
// not known; empty when the call says nothing of them.
inline llvm::SmallVector<mlir::Type> callDropFieldClasses(mlir::Operation *op)
{
    llvm::SmallVector<mlir::Type> classes;
    if (auto attr = op->getAttrOfType<mlir::ArrayAttr>(OWN_DROP_FIELD_CLASSES_ATTR_NAME))
    {
        for (auto entry : attr.getAsRange<mlir::TypeAttr>())
        {
            classes.push_back(mlir::isa<mlir::NoneType>(entry.getValue()) ? mlir::Type() : entry.getValue());
        }
    }

    return classes;
}

// The argument owning each place of callDropFields (OWN_DROP_FIELD_OWNERS_ATTR_NAME), -1 where none is known; empty when
// the call says nothing of them.
inline llvm::ArrayRef<int32_t> callDropFieldOwners(mlir::Operation *op)
{
    if (auto attr = op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_DROP_FIELD_OWNERS_ATTR_NAME))
    {
        return attr.asArrayRef();
    }

    return {};
}

// The argument indices a call's callee may capture (OWN_CAPTURED_ARGS_ATTR_NAME).
inline llvm::ArrayRef<int32_t> capturedArgs(mlir::Operation *op)
{
    if (auto attr = op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_CAPTURED_ARGS_ATTR_NAME))
    {
        return attr.asArrayRef();
    }

    return {};
}

// The argument indices a call's callee keeps.
inline llvm::ArrayRef<int32_t> ownedParams(mlir::Operation *op)
{
    if (auto attr = op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_PARAMS_ATTR_NAME))
    {
        return attr.asArrayRef();
    }

    return {};
}

// Every argument a call's (or a function's) result borrows: one for a plain borrow, any number for a
// borrowing record (spec 32). Empty for none.
inline llvm::SmallVector<int> resultBorrowsAll(mlir::Operation *op)
{
    llvm::SmallVector<int> indices;
    if (auto attr = op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RESULT_BORROWS_ATTR_NAME))
    {
        indices.append(attr.asArrayRef().begin(), attr.asArrayRef().end());
    }

    return indices;
}

// A result that is a borrowing record (OWN_RESULT_RECORD_ATTR_NAME): a box the caller owns, bounded by
// the arguments it borrows.
inline bool isRecordResult(mlir::Operation *op)
{
    return op && op->hasAttr(OWN_RESULT_RECORD_ATTR_NAME) && op->hasAttr(OWN_RESULT_BORROWS_ATTR_NAME);
}

// A result that is an unboxed borrowing record (OWN_RESULT_RECORD_UNBOXED_ATTR_NAME): a tuple that owns
// nothing, bounded by the arguments it borrows.
inline bool isUnboxedRecordResult(mlir::Operation *op)
{
    return isRecordResult(op) && op->hasAttr(OWN_RESULT_RECORD_UNBOXED_ATTR_NAME);
}

// The argument a call's result is a plain borrow of, or -1: none, or a borrowing record, which the
// caller owns (isRecordResult). Kept beside resultBorrowsAll for the plain borrow, which names one.
inline int resultBorrows(mlir::Operation *op)
{
    if (isRecordResult(op))
    {
        return -1;
    }

    auto indices = resultBorrowsAll(op);
    return indices.empty() ? -1 : indices.front();
}

// Is `narrow` a member of the union or optional `wide` as it is, so that a cast between them keeps
// its value? With `onlyNullable`, every other member is null or undefined.
inline bool holdsAsIs(mlir::Type wide, mlir::Type narrow, bool onlyNullable = false)
{
    llvm::SmallVector<mlir::Type> members;
    if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(wide))
    {
        members.push_back(optionalType.getElementType());
    }
    else if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(wide))
    {
        members.append(unionType.getTypes().begin(), unionType.getTypes().end());
    }
    else
    {
        return false;
    }

    return llvm::is_contained(members, narrow) &&
           (!onlyNullable || llvm::all_of(members, [&](mlir::Type member) {
                return member == narrow || mlir::isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member);
            }));
}

// A `@value` type is laid out as its storage tuple, and to these passes it is that tuple (the casts
// between the two lower to nothing): the tuple for a value type, the type itself for any other.
inline mlir::Type asStorageTuple(mlir::Type type)
{
    if (auto valueType = mlir::dyn_cast_or_null<mlir_ts::ValueType>(type))
    {
        return valueType.getStorageType();
    }

    return type;
}

// A reference to a `@value` value seen as a reference to its storage tuple, or the other way round:
// the same storage (`ts.Cast` of `this`, or of a local, before a field is reached).
inline bool isValueStorageRefCast(mlir::Operation *op)
{
    auto castOp = mlir::dyn_cast_or_null<mlir_ts::CastOp>(op);
    auto in = castOp ? mlir::dyn_cast<mlir_ts::RefType>(castOp.getIn().getType()) : mlir_ts::RefType();
    auto out = castOp ? mlir::dyn_cast<mlir_ts::RefType>(castOp.getType()) : mlir_ts::RefType();
    return in && out && in != out && asStorageTuple(in.getElementType()) == asStorageTuple(out.getElementType());
}

// The local a reference is, seen through a cast of a `@value` local to its storage tuple (or back).
inline mlir_ts::VariableOp slotVariableOf(mlir::Value ref)
{
    if (isValueStorageRefCast(ref.getDefiningOp()))
    {
        ref = ref.getDefiningOp()->getOperand(0);
    }

    return ref.getDefiningOp<mlir_ts::VariableOp>();
}

// The values stored into a local as a whole: through the local, or through it seen as its storage
// tuple (a `@value` local).
inline llvm::SmallVector<mlir::Value> valuesStoredInto(mlir_ts::VariableOp varOp)
{
    llvm::SmallVector<mlir::Value> refs{varOp.getResult()};
    for (auto *user : varOp->getUsers())
    {
        if (isValueStorageRefCast(user))
        {
            refs.push_back(user->getResult(0));
        }
    }

    llvm::SmallVector<mlir::Value> values;
    for (auto ref : refs)
    {
        for (auto *user : ref.getUsers())
        {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == ref)
            {
                values.push_back(storeOp.getValue());
            }
        }
    }

    return values;
}

// An op whose result is the very block its operand holds: a class widened to a union or an
// optional or narrowed back, a union made from its payload or read back from it, an object seen
// through an interface (`{vtable, this}`, released through `this`), and an interface seen as
// another one or inside a union (`this` is the same; a vtable laid out for the other interface is
// interned, nobody's block). rc's retain or release of
// either is one of the block, so the pass looks through them. A cast that converts (a number
// printed into a string) or boxes (into `any`) makes a new block and is not one.
inline bool isCopyableString(mlir::Type type);
inline bool isMemberThis(mlir::Value value);

inline bool isView(mlir::Operation *op)
{
    // a method of an object taken as a value (`h.f = v.get`, `return v.get`, `let f = v.get`), not
    // called: `{fn, this, tag}` with the class's descriptor as the tag, so a release of it frees the
    // object through the tag beside `this` - it is the object (USER RULING 2026-11-16: storing or
    // returning it moves the object in)
    // (or a virtual one, `ts.ThisVirtualSymbolRef`, whose `this` is its first operand too). Not a method
    // of the member's own `this` (`this.m`): that one borrows `this` - a back-reference (spec 70), or
    // what a keeper holds without owning
    if (mlir::isa_and_nonnull<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(op))
    {
        return mlir::isa<mlir_ts::ClassType>(op->getOperand(0).getType()) && !isMemberThis(op->getOperand(0)) &&
               !op->use_empty() &&
               llvm::none_of(op->getUsers(), [](mlir::Operation *user) {
                   return mlir::isa<mlir_ts::GetThisOp, mlir_ts::GetMethodOp>(user);
               });
    }

    // (`ts.ValueOrDefault` of a class: the optional's object, or null - the same block or none, spec 77;
    // of text, a string or a union holding one (`number | string` of a dictionary's read): the optional's
    // value, or a zero one that owns nothing - copied where it is kept, as the read it shows)
    if (mlir::isa_and_nonnull<mlir_ts::CreateUnionInstanceOp, mlir_ts::GetValueFromUnionOp,
                              mlir_ts::OptionalValueOp, mlir_ts::ValueOp, mlir_ts::NewInterfaceOp>(op) ||
        (mlir::isa_and_nonnull<mlir_ts::ValueOrDefaultOp>(op) &&
         (mlir::isa<mlir_ts::ClassType>(op->getResult(0).getType()) ||
          (mlir::isa<mlir_ts::StringType, mlir_ts::UnionType>(op->getResult(0).getType()) &&
           isCopyableString(op->getResult(0).getType())))))
    {
        return true;
    }

    auto castOp = mlir::dyn_cast_or_null<mlir_ts::CastOp>(op);
    if (!castOp)
    {
        return false;
    }

    auto keeps = [](mlir::Type type) {
        return mlir::isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::UnionType, mlir_ts::OptionalType>(type);
    };
    // a bound function and a hybrid one are the same `{func, this, tag}`: a closure passed on as
    // a function value is still its box
    auto isClosure = [](mlir::Type type) {
        return mlir::isa<mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(type);
    };
    // a block `ts.New` made, seen as the object it is: a generator's state object
    auto isMadeObject = [&]() {
        return mlir::isa<mlir_ts::ValueRefType>(castOp.getIn().getType()) &&
               mlir::isa<mlir_ts::ObjectType>(castOp.getType());
    };
    // a string or an array widened to a union that holds it as it is (`string | null`), or narrowed
    // back from one whose other members are only null or undefined. A union with other members can
    // convert on the way out (a number printed into a string), and an array of another element type
    // is a new array. A closure likewise: `(() => void) | null` is the function value itself, null
    // when it has no code to run.
    // (an object of fields too, object-literal references: `{ k: 6 }` given for `{ k: number } | null`; and a device
    // array's handle, `h.a = mk()` of a `GpuArray<T> | null`, #1659)
    auto isStringOrArray = [&](mlir::Type type) {
        return mlir::isa<mlir_ts::StringType, mlir_ts::ArrayType, mlir_ts::ObjectType, mlir_ts::GpuArrayType,
                         mlir_ts::NpuArrayType>(type) || isClosure(type);
    };
    auto in = castOp.getIn().getType();
    auto out = castOp.getType();
    // `unknown` is the `any` box itself, seen either way (the cast lowers to nothing)
    if ((mlir::isa<mlir_ts::AnyType>(in) && mlir::isa<mlir_ts::UnknownType>(out)) ||
        (mlir::isa<mlir_ts::UnknownType>(in) && mlir::isa<mlir_ts::AnyType>(out)))
    {
        return true;
    }

    auto isNullableView = (isStringOrArray(in) && holdsAsIs(out, in, false)) ||
                          (isStringOrArray(out) && holdsAsIs(in, out, true));
    // ...or text seen as other text, each one pointer: a string, or a union of strings and string
    // literals (and null) that needs no tag - `"yes" | "no"` read as a `string` (TSLANG 68). An optional
    // is `{ptr, i1}`, not one of them; a cast of a literal is a constant's read, which stays one.
    auto isOnePointerText = [](mlir::Type type) {
        return mlir::isa<mlir_ts::StringType, mlir_ts::UnionType>(type) && isCopyableString(type);
    };
    isNullableView = isNullableView || (isOnePointerText(in) && isOnePointerText(out));
    // ...or the text of a union whose member is a literal's type, read out of it (`"s" | number`, what `c ? "s" : 1` gives):
    // the text the union holds, as a `string` member's is, seen as a string or a union of literals (#2842)
    auto inLiteral = mlir::dyn_cast<mlir_ts::LiteralType>(in);
    isNullableView = isNullableView || (inLiteral && mlir::isa<mlir_ts::StringType>(inLiteral.getElementType()) &&
                                        isOnePointerText(out) &&
                                        castOp.getIn().getDefiningOp<mlir_ts::GetValueFromUnionOp>());
    // a `@value` value seen as the tuple it is laid out as, or a tuple seen as the value: the same
    // tuple (the cast lowers to nothing)
    auto isValueStorage = [](mlir::Type value, mlir::Type tuple) {
        auto valueType = mlir::dyn_cast<mlir_ts::ValueType>(value);
        return valueType && valueType.getStorageType() == tuple;
    };

    // ...or a `@value` value seen as its own `T | null`, or read back from it: when T holds null in a
    // pointer of its own (MLIRTypeHelper::getValueNullNiche) the union is T itself, no tag added, and
    // the cast stays a cast where a tagged one becomes CreateUnionInstanceOp
    auto isMissingValueView = [](mlir::Type value, mlir::Type missing) {
        auto valueType = mlir::dyn_cast<mlir_ts::ValueType>(value);
        return valueType && mlir::isa<mlir_ts::UnionType>(missing) &&
               MLIRTypeHelper::getMissingValueElement(missing) == valueType;
    };

    // ...or an object seen as another object type (object-literal references): `{ x, y, len() }` given for
    // `{ x; len(): number }` (MLIRGenImpl::cast's same pointer), `<object>{}` under -mm=own. A cast between two is
    // the pointer - a copy of the fields is a block of its own (`ts.New`), not a cast: one block
    auto isObjectOfFields = [](mlir::Type type) { return mlir::isa<mlir_ts::ObjectType>(type); };

    return (keeps(in) && keeps(out)) || (isClosure(in) && isClosure(out)) || isMadeObject() || isNullableView ||
           (isObjectOfFields(in) && isObjectOfFields(out)) ||
           isValueStorage(in, out) || isValueStorage(out, in) || isMissingValueView(in, out) ||
           isMissingValueView(out, in);
}

// The block a value is a view of.
inline mlir::Value rootOf(mlir::Value value)
{
    while (auto *def = value.getDefiningOp())
    {
        if (!isView(def))
        {
            break;
        }

        value = def->getOperand(0);
    }

    return value;
}

// The `ts.AddressOf` of the global a value is read out of, seen through its views, or null.
inline mlir_ts::AddressOfOp globalReadOf(mlir::Value value)
{
    auto loadOp = rootOf(value).getDefiningOp<mlir_ts::LoadOp>();
    return loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp();
}

// A read of an immortal global (OWN_IMMORTAL_GLOBAL_ATTR_NAME), seen through its views: the
// global's own block, which no release frees. Its fields are not immortal: a read out of one is a
// place read like any other.
// A value made immortal where a keeper keeps it (ts.MakeImmortal), or a keeper's element, seen
// through its views: owned by no one, and no release frees it.
inline bool isKeptForGood(mlir::Value value)
{
    auto *def = rootOf(value).getDefiningOp();
    return def && (mlir::isa<mlir_ts::MakeImmortalOp>(def) ||
                   (mlir::isa<mlir_ts::LoadOp>(def) && def->hasAttr(OWN_KEEPER_READ_ATTR_NAME)));
}

inline bool isImmortalGlobalRead(mlir::Value value)
{
    auto addressOfOp = globalReadOf(value);
    return addressOfOp && addressOfOp->hasAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME);
}

// Does a global's initializer region yield only the default (`ts.Default`, `ts.Null`,
// `ts.Undef`)? A class static's does: the one store in its static constructor gives it its value
// (spec 25). OwnershipSignaturePass marks such a global immortal only with that store, and the
// lowering then makes no `__cctor` of the region, which would put the default back after it.
inline bool regionYieldsDefault(mlir_ts::GlobalOp globalOp)
{
    auto *block = globalOp.getInitializerBlock();
    auto *terminator = block ? block->getTerminator() : nullptr;
    auto *valueOp = terminator && terminator->getNumOperands() == 1 ? terminator->getOperand(0).getDefiningOp() : nullptr;
    return mlir::isa_and_nonnull<mlir_ts::DefaultOp, mlir_ts::NullOp, mlir_ts::UndefOp>(valueOp);
}

// Every user of `root` and of the views of it, with the value it uses. A view itself is not a
// use.
inline void forEachUse(mlir::Value root, llvm::function_ref<void(mlir::Operation *, mlir::Value)> each)
{
    llvm::SmallVector<mlir::Value> values{root};
    while (!values.empty())
    {
        auto value = values.pop_back_val();
        for (auto &use : value.getUses())
        {
            auto *user = use.getOwner();
            if (isView(user) && use.getOperandNumber() == 0)
            {
                values.push_back(user->getResult(0));
                continue;
            }

            each(user, value);
        }
    }
}

inline bool isOwningVariable(mlir_ts::VariableOp varOp)
{
    return varOp->hasAttr(OWNED_LOCAL_ATTR_NAME) || varOp->hasAttr(OWNED_LOCAL_CONSUMED_ATTR_NAME);
}

// A string literal or a constant array cast to its value type. The result is either the
// immortal global itself, which a release skips, or a copy nobody else holds, which a
// release destroys - so, owned once, it has one owner either way. `null` and `undefined`
// widened to a nullable type (`c: C | null = null`), and an empty optional
// (`u: C | undefined = undefined`), hold no block at all.
inline bool isLiteral(mlir::Operation *def)
{
    // ...and so does `ts.Undef` of an optional: the argument left out for a parameter with a default
    if (mlir::isa<mlir_ts::OptionalUndefOp>(def) ||
        (mlir::isa<mlir_ts::UndefOp>(def) && mlir::isa<mlir_ts::OptionalType>(def->getResult(0).getType())))
    {
        return true;
    }

    auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(def);
    if (!castOp)
    {
        return false;
    }

    // ...but a constant boxed into `any` is a new box, and a number printed into a string a new
    // string: blocks of their own, which their releases free (`k.keep(42)` freed the box it kept)
    auto out = castOp.getType();
    if (mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(out) ||
        (mlir::isa<mlir_ts::StringType>(out) && mlir_ts::castToStringAllocates(castOp.getIn().getType())))
    {
        return false;
    }

    // ...nor a constant array copied to the heap as an array that arrives with its reference (`mk([1, 2, 3])` of a
    // generic `mk<T>(xs: T[])`, made owned for the call): a block of its own, which a callee may keep. Taken for
    // constant data, its move into a keeping callee was never checked, and the release given to it after the call
    // freed what the callee kept. (A copy nothing marked - a `let`'s initializer - stays constant data, as before.)
    if (mlir::isa<mlir_ts::ArrayType>(out) && mlir::isa<mlir_ts::ConstArrayType>(castOp.getIn().getType()) &&
        castOp->hasAttr(OWNED_RESULT_ATTR_NAME))
    {
        return false;
    }

    auto *in = castOp.getIn().getDefiningOp();
    return in && mlir::isa<mlir_ts::ConstantOp, mlir_ts::NullOp, mlir_ts::UndefOp>(in);
}

// Made here and held by nobody else: an allocation, a literal cast to its value type, an
// operation rc marks as arriving with a reference, or a direct call of a function this module
// defines (every function returns its result retained, rc 9.24; the call's own mark does not
// survive the affine lowering), or another own module's `..new` (OWN_FRESH_RESULT_ATTR_NAME). A
// declared callee, an indirect call, a parameter, a load, a value merged from branches, or a result
// that borrows an argument is not fresh.
// The rest parameter (`...args`) whose local `slot` is: the last argument of a function whose type
// takes a rest. Null for any other slot.
inline mlir::BlockArgument restParameterOf(mlir::Value slot)
{
    auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>();
    auto argument = varOp && varOp.getInitializer() ? mlir::dyn_cast<mlir::BlockArgument>(varOp.getInitializer())
                                                    : mlir::BlockArgument();
    if (!argument || argument.getArgNumber() + 1 != argument.getOwner()->getNumArguments())
    {
        return {};
    }

    auto funcOp = mlir::dyn_cast<mlir_ts::FuncOp>(argument.getOwner()->getParentOp());
    auto funcType = funcOp ? mlir::dyn_cast<mlir_ts::FunctionType>(funcOp.getFunctionType()) : mlir_ts::FunctionType();
    return funcType && funcType.isVarArg() ? argument : mlir::BlockArgument();
}

// An element taken out (`pop`, `shift`) of a rest parameter its function does not keep (spec 72): the
// array a caller gives a rest parameter only borrows its elements when they are the caller's (spec 49),
// so what comes out of it is a borrow too, not a value of the function's own.
inline bool ownsHeap(mlir::Value value);

inline bool takenOutOfBorrowedRest(mlir::Operation *def)
{
    // a number taken out is a copy of it, whoever's the array is
    if (!mlir::isa<mlir_ts::ArrayPopOp, mlir_ts::ArrayShiftOp>(def) || !ownsHeap(def->getResult(0)))
    {
        return false;
    }

    auto rest = restParameterOf(def->getOperand(0));
    return rest && !llvm::is_contained(ownedParams(rest.getOwner()->getParentOp()), static_cast<int32_t>(rest.getArgNumber()));
}

inline bool isFresh(mlir::Value value);
inline bool holdsNoBlock(mlir::Value value);
inline bool isCall(mlir::Operation *op);

// A value merged from branches (TSLANG 54): `const p = loaded ? device.create() : null`. It is the
// function's own when every way into the merge brings a fresh value that nothing else uses, or null
// or undefined, which holds no block - rc gave it the one reference the merge holds. Not across a
// loop: a block that reaches one of its own predecessors carries a value from one iteration into the
// next, which is not decided here. `anyCall`: a call's result counts as fresh too - for a step that runs
// before the calls' facts are known, as it takes an unmerged call's result (TSLANG 74).
inline bool isFreshMerge(mlir::BlockArgument argument, unsigned depth = 0, bool anyCall = false)
{
    auto *block = argument.getOwner();
    if (block->isEntryBlock() || block->hasNoPredecessors() || depth > 8)
    {
        return false;
    }

    // a loop header: a predecessor it dominates comes back to it (a merge inside a loop's body is
    // fine - each iteration makes its own values)
    mlir::DominanceInfo dominance(block->getParentOp());
    for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
    {
        if (dominance.dominates(block, *predecessor))
        {
            return false;
        }

        auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
        if (!branchOp)
        {
            return false;
        }

        auto operands = branchOp.getSuccessorOperands(predecessor.getSuccessorIndex());
        if (argument.getArgNumber() < operands.getProducedOperandCount())
        {
            return false;
        }

        auto incoming = operands[argument.getArgNumber()];
        if (!incoming)
        {
            return false;
        }

        // null or undefined, seen through its casts
        auto constant = incoming;
        while (auto castOp = constant.getDefiningOp<mlir_ts::CastOp>())
        {
            constant = castOp.getIn();
        }

        if (constant.getDefiningOp<mlir_ts::NullOp>() || constant.getDefiningOp<mlir_ts::UndefOp>() ||
            constant.getDefiningOp<mlir_ts::OptionalUndefOp>())
        {
            continue;
        }

        // a constant text, which nothing frees (`n > 0 ? "p" + n : "z"`, #2849), or a number beside a text (`... : 5`)
        if (mlir::isa<mlir_ts::StringType, mlir_ts::UnionType>(incoming.getType()) && holdsNoBlock(incoming))
        {
            continue;
        }

        // (rc's reference for the merge, beside the branch, is no other use of a new text or array)
        auto isMergeRetain = [&](mlir::Operation *user) {
            return mlir::isa<mlir_ts::RetainOp>(user) && user->getBlock() == *predecessor &&
                   mlir::isa<mlir_ts::StringType, mlir_ts::ArrayType>(user->getOperand(0).getType());
        };

        if (auto nested = mlir::dyn_cast<mlir::BlockArgument>(incoming))
        {
            if (!nested.hasOneUse() || !isFreshMerge(nested, depth + 1, anyCall))
            {
                return false;
            }

            continue;
        }

        // the fresh value and the views it reaches the branch through, used by nothing else - but
        // what makes an object `ts.New` gives (TSLANG 64: `c ? new V(i) : null`): its vtable's store
        // into field 0 and the call of its constructor
        auto constructs = [](mlir::Value value, mlir::Operation *user) {
            if (!value.getDefiningOp<mlir_ts::NewOp>())
            {
                return false;
            }

            if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user))
            {
                return propertyRefOp.getPosition() == 0 && llvm::all_of(propertyRefOp->getUsers(), [&](mlir::Operation *fieldUser) {
                           auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                           return storeOp && storeOp.getReference() == propertyRefOp.getResult();
                       });
            }

            auto callOp = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(user);
            return callOp && callOp->getNumOperands() > 0 && callOp->getOperand(0) == value &&
                   callOp.getCallee().ends_with(".constructor") &&
                   llvm::count(callOp->getOperands(), value) == 1;
        };
        // a borrow given a reference of its own for the merge (USER RULING 2026-11-28: `c ? e : new B(1)`): rc's retain
        // on its way in, kept, is the merge's share, whatever else reads it
        if (llvm::any_of(incoming.getUsers(), [&](mlir::Operation *user) {
                return mlir::isa<mlir_ts::RetainOp>(user) && user->hasAttr(OWN_MERGE_SHARE_ATTR_NAME) &&
                       user->getBlock() == *predecessor;
            }))
        {
            continue;
        }

        for (auto value = incoming;;)
        {
            auto uses = llvm::count_if(value.getUsers(), [&](mlir::Operation *user) {
                return !constructs(value, user) && !isMergeRetain(user);
            });
            if (uses != 1)
            {
                return false;
            }

            auto *def = value.getDefiningOp();
            if (def && isView(def) && def->getNumOperands() == 1)
            {
                value = def->getOperand(0);
                continue;
            }

            if (!isFresh(value) && !(anyCall && def && isCall(def)))
            {
                return false;
            }

            break;
        }
    }

    return true;
}

inline bool isFresh(mlir::Value value)
{
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value))
    {
        return isFreshMerge(argument);
    }

    auto *def = value.getDefiningOp();
    if (!def || resultBorrows(def) >= 0 || takenOutOfBorrowedRest(def))
    {
        return false;
    }

    // a borrowing record (spec 32): the box is the caller's, whatever the call goes through; what it
    // borrows bounds it (OwnershipInferencePass's checkRecordResult)
    if (isRecordResult(def))
    {
        return true;
    }

    // a view is the block it shows: the object literal's interface cast is marked as arriving with
    // a reference, but `let raw = {...}; <I>raw` is `raw`'s block
    if (isView(def))
    {
        return isFresh(rootOf(value));
    }

    // splice's result too: a new array that holds the elements it took out of the source
    if (mlir::isa<mlir_ts::NewOp, mlir_ts::CreateArrayOp, mlir_ts::NewArrayOp, mlir_ts::StringConcatOp,
                  mlir_ts::StringResizeOp, mlir_ts::StringCopyOp, mlir_ts::CharToStringOp, mlir_ts::ArraySpliceOp>(def))
    {
        return true;
    }

    // what the signature pass knows of a call: another own module's `..new`, a `@borrows` callee's
    // state, an iterator's `next()` - a declared callee included
    if (def->hasAttr(OWN_FRESH_RESULT_ATTR_NAME))
    {
        return true;
    }

    if (mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::InvokeOp>(def) && directCallee(def))
    {
        auto callee = mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::FuncOp>(def, directCallee(def));
        return callee && !callee.isDeclaration();
    }

    // the same call made through the function's symbol: a generator called at the top level of a
    // script, an extension call (`g().take(2)`)
    if (auto callIndirectOp = mlir::dyn_cast<mlir_ts::CallIndirectOp>(def))
    {
        auto symbolRefOp = callIndirectOp.getCallee().getDefiningOp<mlir_ts::SymbolRefOp>();
        auto callee = symbolRefOp ? mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::FuncOp>(def, symbolRefOp.getIdentifierAttr())
                                  : mlir_ts::FuncOp();
        return callee && !callee.isDeclaration();
    }

    if (mlir::isa<mlir_ts::CallOp, mlir_ts::CallIndirectOp, mlir_ts::CallInternalOp, mlir_ts::CallHybridInternalOp,
                  mlir_ts::InvokeOp, mlir_ts::InvokeHybridOp>(def))
    {
        return false;
    }

    return def->hasAttr(OWNED_RESULT_ATTR_NAME) || isLiteral(def);
}

// A SetLengthOf that only grows the array (`a[i] = v` past its end): it releases no element
inline bool growsOnly(mlir::Operation *op)
{
    return mlir::isa<mlir_ts::SetLengthOfOp>(op) && op->hasAttr(ARRAY_GROWS_ONLY_ATTR_NAME);
}

// Is successor `index` of `terminator` a call's way out by an exception: an invoke's unwind destination, whose
// block begins with its landing pad (nothing may come before it)?
inline bool isUnwindEdge(mlir::Operation *terminator, unsigned index)
{
    if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(terminator))
    {
        return terminator->getSuccessor(index) == invokeOp.getUnwindDest() && invokeOp.getUnwindDest() != invokeOp.getNormalDest();
    }

    if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeHybridOp>(terminator))
    {
        return terminator->getSuccessor(index) == invokeOp.getUnwindDest() && invokeOp.getUnwindDest() != invokeOp.getNormalDest();
    }

    return false;
}

inline bool isCall(mlir::Operation *op)
{
    return mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallOp, mlir_ts::CallIndirectOp,
                     mlir_ts::CallInternalOp, mlir_ts::CallHybridInternalOp, mlir_ts::InvokeOp,
                     mlir_ts::InvokeHybridOp>(op);
}

// A field of an object seen through an interface (`i.f`): the object's own field, reached by the
// offset the interface's vtable holds. A method of the interface is a bound function, not a place.
inline bool isInterfaceField(mlir::Value ref)
{
    return ref.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>() && mlir::isa<mlir_ts::RefType>(ref.getType());
}

// The kinds of place (isPlace), and the value each is reached through (placeBase).
enum class PlaceKind
{
    None,
    Field,         // `o.f`: the object
    Element,       // `a[i]`: the array
    SharedValue,   // `s.value`, a handle's payload (spec 23.1): the handle
    InterfaceField // `i.f`, a field reached through an interface (spec 28): the interface value
};

struct PlaceBase
{
    mlir::Value base;
    PlaceKind kind = PlaceKind::None;

    explicit operator bool() const
    {
        return kind != PlaceKind::None;
    }
};

// The one definition of a place: every walk from a place up to what holds it starts here, so a
// new kind of place is seen by all of them. Each walk decides for itself what a kind means.
inline PlaceBase placeBase(mlir::Value ref)
{
    auto *def = ref.getDefiningOp();
    if (auto propertyRefOp = mlir::dyn_cast_or_null<mlir_ts::PropertyRefOp>(def))
    {
        return {propertyRefOp.getObjectRef(), PlaceKind::Field};
    }

    if (auto elementRefOp = mlir::dyn_cast_or_null<mlir_ts::ElementRefOp>(def))
    {
        return {elementRefOp.getArray(), PlaceKind::Element};
    }

    if (auto sharedValueRefOp = mlir::dyn_cast_or_null<mlir_ts::SharedValueRefOp>(def))
    {
        return {sharedValueRefOp.getShared(), PlaceKind::SharedValue};
    }

    if (auto interfaceRefOp = mlir::dyn_cast_or_null<mlir_ts::InterfaceSymbolRefOp>(def); interfaceRefOp && isInterfaceField(ref))
    {
        return {interfaceRefOp.getInterfaceVal(), PlaceKind::InterfaceField};
    }

    return {};
}

// A field, an element, or `s.value` - the payload of a handle (spec 23.1) - and a field reached
// through an interface (spec 28).
inline bool isPlace(mlir::Value ref)
{
    return static_cast<bool>(placeBase(ref));
}

// The storage a reference addresses - a local's `ts.Variable` or a global's `ts.AddressOf` - itself
// or through the places in what it holds (a field, an element, a handle's value): `n`, `n.v`,
// `G.items[0]`. Null for anything else.
inline mlir::Operation *slotOfRef(mlir::Value ref)
{
    for (auto depth = 0; depth < 16 && ref; depth++)
    {
        auto *def = ref.getDefiningOp();
        if (mlir::isa_and_nonnull<mlir_ts::VariableOp, mlir_ts::AddressOfOp>(def))
        {
            return def;
        }

        if (!isPlace(ref))
        {
            return nullptr;
        }

        // what the place is in: a read of a slot, or the slot itself (a field of a local tuple)
        auto in = def->getOperand(0);
        while (auto castOp = in.getDefiningOp<mlir_ts::CastOp>())
        {
            in = castOp.getIn();
        }

        auto loadOp = in.getDefiningOp<mlir_ts::LoadOp>();
        ref = loadOp ? loadOp.getReference() : in;
    }

    return nullptr;
}

// The storage a value is read out of (slotOfRef), through casts.
inline mlir::Operation *slotOf(mlir::Value value)
{
    while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
    {
        value = castOp.getIn();
    }

    auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
    return loadOp ? slotOfRef(loadOp.getReference()) : nullptr;
}

// One storage: a local's slot, or a global - each access of which is a `ts.AddressOf` of its own.
inline bool sameSlot(mlir::Operation *a, mlir::Operation *b)
{
    if (a == b)
    {
        return true;
    }

    auto globalA = mlir::dyn_cast_or_null<mlir_ts::AddressOfOp>(a);
    auto globalB = mlir::dyn_cast_or_null<mlir_ts::AddressOfOp>(b);
    return globalA && globalB && globalA.getGlobalName() == globalB.getGlobalName();
}

// A place a `ts.Swap` exchanges, as an overwrite of it names it: a field's position, or -1 for an
// element (spec 42).
inline int64_t swappedPosition(mlir::Value place)
{
    int64_t position = -1;
    if (auto propertyRefOp = place.getDefiningOp<mlir_ts::PropertyRefOp>())
    {
        position = propertyRefOp.getPosition();
    }
    else if (isInterfaceField(place))
    {
        position = OWN_INTERFACE_FIELD_POSITION;
    }

    return position;
}

// The storage an op gives a new value to or releases: a store, `ts.ReleaseSlot`.
inline mlir::Operation *slotWritten(mlir::Operation *op)
{
    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
    {
        return slotOfRef(storeOp.getReference());
    }

    if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
    {
        return slotOfRef(releaseSlotOp.getSlot());
    }

    return nullptr;
}

// An op for which `found` holds that may run after `read` and before `call`: the ops between them
// in a block, those of every block on a path from one to the other, and what each of them nests.
// The arguments of a call are read in order, so one read early may be freed by a later one before
// the call takes it - `f(n, (n = mk(), 0))` - and a conditional argument puts that in a block of its
// own. Null when there is none.
inline mlir::Operation *findBetween(mlir::Operation *read, mlir::Operation *call,
                                    llvm::function_ref<bool(mlir::Operation *)> found)
{
    // the two in the innermost region holding both
    mlir::Operation *readTop = nullptr;
    mlir::Operation *callTop = nullptr;
    for (auto *region = call->getParentRegion(); region && !readTop; region = region->getParentRegion())
    {
        readTop = region->findAncestorOpInRegion(*read);
        callTop = readTop ? region->findAncestorOpInRegion(*call) : nullptr;
    }

    if (!readTop || !callTop || readTop == callTop)
    {
        return nullptr;
    }

    mlir::Operation *at = nullptr;
    auto scan = [&](mlir::Operation *op) {
        op->walk([&](mlir::Operation *inner) {
            if (!at && inner != call && found(inner))
            {
                at = inner;
            }
        });
    };

    // the statement the call is in, when the call is not one itself
    if (callTop != call)
    {
        scan(callTop);
    }

    auto *fromBlock = readTop->getBlock();
    auto *toBlock = callTop->getBlock();
    if (fromBlock == toBlock && readTop->isBeforeInBlock(callTop))
    {
        for (auto *op = readTop->getNextNode(); op != callTop; op = op->getNextNode())
        {
            scan(op);
        }

        return at;
    }

    for (auto *op = readTop->getNextNode(); op; op = op->getNextNode())
    {
        scan(op);
    }

    for (auto *op = &toBlock->front(); op != callTop; op = op->getNextNode())
    {
        scan(op);
    }

    // the blocks on a path: reached from the read's, and reaching the call's. Not through the read's
    // block again: a path back into it reads again (a loop's `continue`), and the call is given that
    // read
    llvm::SmallPtrSet<mlir::Block *, 16> after;
    llvm::SmallVector<mlir::Block *> work(fromBlock->getSuccessors().begin(), fromBlock->getSuccessors().end());
    while (!work.empty())
    {
        auto *block = work.pop_back_val();
        if (block != fromBlock && after.insert(block).second)
        {
            work.append(block->getSuccessors().begin(), block->getSuccessors().end());
        }
    }

    llvm::SmallPtrSet<mlir::Block *, 16> before;
    work.assign(toBlock->getPredecessors().begin(), toBlock->getPredecessors().end());
    while (!work.empty())
    {
        auto *block = work.pop_back_val();
        if (block != fromBlock && before.insert(block).second)
        {
            work.append(block->getPredecessors().begin(), block->getPredecessors().end());
        }
    }

    for (auto *block : after)
    {
        if (!before.contains(block))
        {
            continue;
        }

        for (auto &op : *block)
        {
            scan(&op);
        }
    }

    return at;
}

// A handle (spec 23.2): counted in every model that tracks ownership, and left alone by own.
inline bool isHandle(mlir::Value value)
{
    return value && MLIRTypeHelper::isSharedHandleType(value.getType());
}

// A retain or release of a handle, or of a slot holding one: rc's, which own leaves in place.
inline bool touchesHandle(mlir::Operation *op)
{
    if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(op))
    {
        return isHandle(op->getOperand(0));
    }

    if (mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp>(op))
    {
        auto slotType = mlir::dyn_cast<mlir_ts::RefType>(op->getOperand(0).getType());
        return slotType && MLIRTypeHelper::isSharedHandleType(slotType.getElementType());
    }

    return false;
}

// The values the branches into its block pass for `argument`, each seen through its views.
// False, adding nothing, when a way in is not a branch that passes one - the entry block's
// parameters, a region's arguments.
inline bool mergedInto(mlir::BlockArgument argument, llvm::SmallVectorImpl<mlir::Value> &values)
{
    auto *block = argument.getOwner();
    if (block->isEntryBlock())
    {
        return false;
    }

    llvm::SmallVector<mlir::Value> found;
    for (auto *predecessor : block->getPredecessors())
    {
        auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>(predecessor->getTerminator());
        if (!branchOp)
        {
            return false;
        }

        for (unsigned index = 0; index < branchOp->getNumSuccessors(); ++index)
        {
            if (branchOp->getSuccessor(index) != block)
            {
                continue;
            }

            auto passed = branchOp.getSuccessorOperands(index)[argument.getArgNumber()];
            if (!passed)
            {
                return false;
            }

            found.push_back(rootOf(passed));
        }
    }

    values.append(found.begin(), found.end());
    return true;
}

// Is this reference a place reached through a handle's payload (`s.value.items`), at any depth?
inline bool reachesSharedValue(mlir::Value ref)
{
    llvm::SmallVector<mlir::Value> work{ref};
    llvm::SmallPtrSet<mlir::Value, 8> seen;
    while (!work.empty())
    {
        auto value = rootOf(work.pop_back_val());
        if (!seen.insert(value).second)
        {
            continue;
        }

        if (auto place = placeBase(value))
        {
            if (place.kind == PlaceKind::SharedValue)
            {
                return true;
            }

            work.push_back(place.base);
        }
        else if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>(); loadOp && isPlace(loadOp.getReference()))
        {
            work.push_back(loadOp.getReference());
        }
        else if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value))
        {
            llvm::SmallVector<mlir::Value> merged;
            if (mergedInto(argument, merged))
            {
                work.append(merged.begin(), merged.end());
            }
        }
    }

    return false;
}

// The load of an owning local that `value` was read from, through its views (a class widened
// to a union with null, an upcast, a union made from it). None when the value is anything
// else - a parameter, a field, a boxing cast - which phase 1 does not move out of.
inline mlir_ts::LoadOp slotLoadOf(mlir::Value value)
{
    auto loadOp = rootOf(value).getDefiningOp<mlir_ts::LoadOp>();
    if (!loadOp)
    {
        return {};
    }

    auto varOp = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
    if (!varOp || !isOwningVariable(varOp) || varOp.getCaptured().value_or(false))
    {
        return {};
    }

    return loadOp;
}

// A merge of owning locals' values (TSLANG 58): `const selected = c ? tensor0 : tensor1`. Every way
// into it brings a read of an owning local (slotLoadOf), null or undefined, or another such merge;
// `loads` gets the reads. Not across a loop, as isFreshMerge.
inline bool slotLoadsOfMerge(mlir::BlockArgument argument, llvm::SmallVectorImpl<mlir_ts::LoadOp> &loads, unsigned depth = 0)
{
    auto *block = argument.getOwner();
    if (block->isEntryBlock() || block->hasNoPredecessors() || depth > 8)
    {
        return false;
    }

    mlir::DominanceInfo dominance(block->getParentOp());
    for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
    {
        auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
        if (dominance.dominates(block, *predecessor) || !branchOp)
        {
            return false;
        }

        auto operands = branchOp.getSuccessorOperands(predecessor.getSuccessorIndex());
        if (argument.getArgNumber() < operands.getProducedOperandCount())
        {
            return false;
        }

        auto incoming = operands[argument.getArgNumber()];
        if (!incoming)
        {
            return false;
        }

        auto constant = incoming;
        while (auto castOp = constant.getDefiningOp<mlir_ts::CastOp>())
        {
            constant = castOp.getIn();
        }

        if (constant.getDefiningOp<mlir_ts::NullOp>() || constant.getDefiningOp<mlir_ts::UndefOp>() ||
            constant.getDefiningOp<mlir_ts::OptionalUndefOp>() ||
            // the empty arm of a cast out of an optional (`<T[]>results` when it holds nothing)
            constant.getDefiningOp<mlir_ts::DefaultOp>())
        {
            continue;
        }

        if (auto nested = mlir::dyn_cast<mlir::BlockArgument>(incoming))
        {
            if (!nested.hasOneUse() || !slotLoadsOfMerge(nested, loads, depth + 1))
            {
                return false;
            }

            continue;
        }

        auto load = slotLoadOf(incoming);
        if (!load)
        {
            return false;
        }

        loads.push_back(load);
    }

    return true;
}

// The ownership passes ask MLIRTypeHelper about types only, under the default options.
inline MLIRTypeHelper typeHelper(mlir::MLIRContext *context)
{
    return MLIRTypeHelper(context, CompileOptions{});
}

// Does a value of this type own a block that a release would destroy?
inline bool ownsHeap(mlir::Location location, mlir::Type type)
{
    return typeHelper(type.getContext()).ownsHeapMemory(location, type);
}

inline bool ownsHeap(mlir::Value value)
{
    return ownsHeap(value.getLoc(), value.getType());
}

// The release of a slot whose type owns no block - a captured number assigned (`t += v.n` in a
// callback) - destroys nothing (spec 52)
// A WeakRef's release (own spec 84) frees at most a tombstone, which nothing can reach: it ends no
// borrow and makes no function one that drops.
inline bool releasesNothing(mlir_ts::ReleaseSlotOp releaseSlotOp)
{
    auto refType = mlir::dyn_cast<mlir_ts::RefType>(releaseSlotOp.getSlot().getType());
    return refType && (!ownsHeap(releaseSlotOp.getLoc(), refType.getElementType()) ||
                       MLIRTypeHelper::isWeakRefType(refType.getElementType()));
}

// ---- Fills (TSLANG 47) ----
//
// A lazy cache is filled only when it is empty: `if (!this.cached) this.cached = new Q()`. The store's
// release of the old value then frees nothing, so a call of the method destroys nothing a caller
// borrows, and a borrow of the cache taken before the call still reads the same object after it.

// Does a value of this type that tests falsy hold no block? An object, an array or an interface is
// truthy whenever it is there; a string is not (`""`), nor anything else that may be falsy and own one.
inline bool falsyHoldsNoBlock(mlir::Location location, mlir::Type type)
{
    if (!ownsHeap(location, type))
    {
        return true;
    }

    if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
    {
        return falsyHoldsNoBlock(location, optionalType.getElementType());
    }

    if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
    {
        return llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return falsyHoldsNoBlock(location, member); });
    }

    return mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType, mlir_ts::InterfaceType>(type);
}

// The cond_br that ends `block`'s one predecessor, when `block` is one of its two ways and not both:
// the condition (seen through its `ts.DialectCast` to i1), and whether `block` is the way taken when
// it holds. Null otherwise.
inline std::pair<mlir::Value, bool> branchInto(mlir::Block *block)
{
    auto *predecessor = block->getSinglePredecessor();
    auto condBrOp = predecessor ? mlir::dyn_cast<mlir::cf::CondBranchOp>(predecessor->getTerminator()) : mlir::cf::CondBranchOp();
    if (!condBrOp || condBrOp.getTrueDest() == condBrOp.getFalseDest())
    {
        return {};
    }

    mlir::Value condition = condBrOp.getCondition();
    if (auto castOp = condition.getDefiningOp<mlir_ts::DialectCastOp>())
    {
        condition = castOp->getOperand(0);
    }

    return {condition, condBrOp.getTrueDest() == block};
}

// The value a truthiness test reads, when it tests falsy and falsy means it holds no block: `HasValue(v)`,
// `<boolean>v`, `<boolean>Value(v)`, and MLIRGen's `HasValue(v) ? <boolean>Value(v) : false` lowered to
// a merge whose `false` comes only from the way `HasValue(v)` did not take. Null otherwise.
inline mlir::Value truthinessOf(mlir::Value test, int depth = 0)
{
    mlir::Value tested;
    if (auto hasValueOp = test.getDefiningOp<mlir_ts::HasValueOp>())
    {
        tested = hasValueOp.getIn();
    }
    else if (auto castOp = test.getDefiningOp<mlir_ts::CastOp>())
    {
        tested = castOp.getIn();
        if (auto valueOp = tested.getDefiningOp<mlir_ts::ValueOp>())
        {
            tested = valueOp.getIn();
        }
    }
    else if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(test); argument && depth < 2)
    {
        auto *block = argument.getOwner();
        if (block->isEntryBlock())
        {
            return {};
        }

        for (auto *predecessor : block->getPredecessors())
        {
            auto brOp = mlir::dyn_cast<mlir::cf::BranchOp>(predecessor->getTerminator());
            if (!brOp)
            {
                return {};
            }

            auto passed = brOp.getDestOperands()[argument.getArgNumber()];
            mlir::Value from;
            if (passed.getDefiningOp<mlir_ts::DefaultOp>())
            {
                // false, on the way HasValue(v) did not take
                auto [condition, holds] = branchInto(predecessor);
                auto hasValueOp = condition ? condition.getDefiningOp<mlir_ts::HasValueOp>() : mlir_ts::HasValueOp();
                if (!hasValueOp || holds)
                {
                    return {};
                }

                from = hasValueOp.getIn();
            }
            else
            {
                from = truthinessOf(passed, depth + 1);
            }

            if (!from || (tested && tested != from))
            {
                return {};
            }

            tested = from;
        }
    }

    if (!tested || !falsyHoldsNoBlock(tested.getLoc(), tested.getType()))
    {
        return {};
    }

    return tested;
}

// The value `condition` tests to be empty when it is `holds` (the way taken when it is true, or
// false): `!v`, `v == null`, `v === undefined` when true; `v`, `v != null`, `v !== undefined` when
// false. Null when it proves nothing.
inline mlir::Value testedEmpty(mlir::Value condition, bool holds)
{
    auto isNullish = [](mlir::Value value) {
        return mlir::isa<mlir_ts::NullType, mlir_ts::UndefinedType>(value.getType()) &&
               mlir::isa_and_nonnull<mlir_ts::NullOp, mlir_ts::UndefOp>(value.getDefiningOp());
    };

    if (auto unaryOp = condition.getDefiningOp<mlir_ts::ArithmeticUnaryOp>();
        unaryOp && unaryOp.getOpCode() == static_cast<int32_t>(SyntaxKind::ExclamationToken))
    {
        return testedEmpty(unaryOp.getOperand1(), !holds);
    }

    if (auto binaryOp = condition.getDefiningOp<mlir_ts::LogicalBinaryOp>())
    {
        auto opCode = static_cast<SyntaxKind>(binaryOp.getOpCode());
        auto equals = opCode == SyntaxKind::EqualsEqualsToken || opCode == SyntaxKind::EqualsEqualsEqualsToken;
        auto differs = opCode == SyntaxKind::ExclamationEqualsToken || opCode == SyntaxKind::ExclamationEqualsEqualsToken;
        if ((equals && holds) || (differs && !holds))
        {
            if (isNullish(binaryOp.getOperand2()))
            {
                return binaryOp.getOperand1();
            }

            if (isNullish(binaryOp.getOperand1()))
            {
                return binaryOp.getOperand2();
            }
        }

        return {};
    }

    return holds ? mlir::Value() : truthinessOf(condition);
}

inline bool isUnassignedSlot(mlir::Value slot);

// Is `object` the same object `other` is: the same value, or read out of the same local or
// parameter that nothing assigns or captures (`this`, read again for each `this.f`)?
inline bool sameObject(mlir::Value object, mlir::Value other)
{
    if (object == other)
    {
        return true;
    }

    auto loadOp = object.getDefiningOp<mlir_ts::LoadOp>();
    auto otherLoadOp = other.getDefiningOp<mlir_ts::LoadOp>();
    return loadOp && otherLoadOp && loadOp.getReference() == otherLoadOp.getReference() &&
           isUnassignedSlot(loadOp.getReference());
}

// A local or a parameter that nothing assigns or captures: every read of it is the same value.
inline bool isUnassignedSlot(mlir::Value slot)
{
    auto *def = slot.getDefiningOp();
    if (auto varOp = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(def); !(varOp && !varOp.getCaptured().value_or(false)))
    {
        auto paramOp = mlir::dyn_cast_or_null<mlir_ts::ParamOp>(def);
        if (!paramOp || paramOp.getCaptured().value_or(false))
        {
            return false;
        }
    }

    return llvm::none_of(slot.getUsers(), [&](mlir::Operation *user) {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
        return (storeOp && storeOp.getReference() == slot) || mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::SwapOp>(user);
    });
}

// Does `op` give its function's result: the return, or a store into the slot that is only returned?
inline bool isResultUse(mlir::Operation *op)
{
    if (mlir::isa<mlir_ts::ReturnInternalOp>(op))
    {
        return true;
    }

    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
    auto slot = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    return slot && !slot.getInitializer() && !isOwningVariable(slot) && !slot.getCaptured().value_or(false) &&
           llvm::any_of(slot->getUsers(), [](mlir::Operation *user) {
               return mlir::isa<mlir_ts::LoadOp>(user) && llvm::any_of(user->getUsers(), llvm::IsaPred<mlir_ts::ReturnInternalOp>);
           });
}

// Is `field` the same field of the same object as `other`?
inline bool sameField(mlir_ts::PropertyRefOp field, mlir_ts::PropertyRefOp other)
{
    return field.getPosition() == other.getPosition() && field.getType() == other.getType() &&
           sameObject(field.getObjectRef(), other.getObjectRef());
}

// May `op`, or anything in its regions, write `field` (or the local `local`, when given)? An overwrite
// of a field at its position and of its type, of a place that may be any field (an interface's), a
// delete, a call `callMayWrite` does not clear, or a point where other code runs (a generator's
// state switch, an await).
inline bool mayWriteField(mlir::Operation *op, mlir_ts::PropertyRefOp field, mlir::Value local,
                          llvm::function_ref<bool(mlir::Operation *call)> callMayWrite)
{
    auto writesPlace = [&](mlir::Value ref) {
        if (local && ref == local)
        {
            return true;
        }

        if (auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>())
        {
            return propertyRefOp.getPosition() == field.getPosition() && propertyRefOp.getType() == field.getType();
        }

        // a local, a parameter, a global or an element is never a field of an object
        return !mlir::isa_and_nonnull<mlir_ts::VariableOp, mlir_ts::ParamOp, mlir_ts::AddressOfOp, mlir_ts::ElementRefOp>(
            ref.getDefiningOp());
    };

    auto writes = false;
    op->walk([&](mlir::Operation *inner) {
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(inner))
        {
            writes = writesPlace(storeOp.getReference());
        }
        else if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(inner))
        {
            // (a slot owning a default value - a parameter's or a pattern's - frees what a parameter or local
            // reading its field may be: `m(p = mk(1)) { return p.x; }` read it after the release)
            auto slotOp = releaseSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
            writes = writesPlace(releaseSlotOp.getSlot()) || (slotOp && slotOp->hasAttr(PATTERN_DEFAULT_SLOT_ATTR_NAME));
        }
        else if (auto swapOp = mlir::dyn_cast<mlir_ts::SwapOp>(inner))
        {
            writes = writesPlace(swapOp.getFirst()) || writesPlace(swapOp.getSecond());
        }
        else if (isCall(inner))
        {
            writes = callMayWrite(inner);
        }
        else
        {
            writes = mlir::isa<mlir_ts::DeleteOp, mlir_ts::YieldReturnValOp, mlir_ts::StateLabelOp, mlir_ts::SwitchStateOp,
                               mlir_ts::SwitchStateInternalOp>(inner) ||
                     inner->getDialect() == nullptr || inner->getDialect()->getNamespace() == "async";
        }

        return writes ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
    });

    return writes;
}

// Does every way from `definition`, where `value` is made, to `release` that does not run `move`'s
// block leave a branch on which `value` was tested empty (testedEmpty): `if (l) { this.f = l; }`? On
// those ways the value holds no block, and its release there frees nothing (TSLANG 49). A way back to
// the definition's block makes a new value; it ends there.
inline bool emptyWhereNotMoved(mlir::Value value, mlir::Operation *definition, mlir::Operation *move, mlir::Operation *release)
{
    auto *start = definition ? definition->getBlock() : nullptr;
    if (!start || !move || start == release->getBlock() || start->getParent() != release->getBlock()->getParent() ||
        start->getParent() != move->getBlock()->getParent())
    {
        return false;
    }

    auto root = rootOf(value);
    llvm::SmallPtrSet<mlir::Block *, 16> seen{start};
    llvm::SmallVector<mlir::Block *> work{start};
    while (!work.empty())
    {
        auto *block = work.pop_back_val();
        auto *terminator = block->getTerminator();
        auto condBrOp = mlir::dyn_cast_or_null<mlir::cf::CondBranchOp>(terminator);
        for (unsigned index = 0; terminator && index < terminator->getNumSuccessors(); ++index)
        {
            auto *successor = terminator->getSuccessor(index);
            if (condBrOp && condBrOp.getTrueDest() != condBrOp.getFalseDest())
            {
                mlir::Value condition = condBrOp.getCondition();
                if (auto castOp = condition.getDefiningOp<mlir_ts::DialectCastOp>())
                {
                    condition = castOp->getOperand(0);
                }

                auto tested = testedEmpty(condition, successor == condBrOp.getTrueDest());
                if (tested && rootOf(tested) == root)
                {
                    continue; // empty from here on
                }
            }

            if (successor == release->getBlock())
            {
                return false;
            }

            if (successor == move->getBlock() || successor == start || !seen.insert(successor).second)
            {
                continue;
            }

            work.push_back(successor);
        }
    }

    return true;
}

// Is `ref` a field of a generator's state object that only yields (OWN_YIELDED_FIELDS_ATTR_NAME)?
inline bool isYieldedField(mlir::Value ref)
{
    auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
    if (!propertyRefOp)
    {
        return false;
    }

    auto recordType = propertyRefOp->getOperand(0).getType();
    if (auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(recordType))
    {
        recordType = objectType.getStorageType();
    }

    if (auto storageType = mlir::dyn_cast<mlir_ts::ObjectStorageType>(recordType))
    {
        recordType = mlir_ts::TupleType::get(ref.getContext(), storageType.getFields());
    }

    auto module = propertyRefOp->getParentOfType<mlir::ModuleOp>();
    auto entries = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_YIELDED_FIELDS_ATTR_NAME) : mlir::ArrayAttr();
    if (!entries)
    {
        return false;
    }

    for (auto entry : entries.getAsRange<mlir::ArrayAttr>())
    {
        if (mlir::cast<mlir::TypeAttr>(entry[0]).getValue() == recordType &&
            llvm::is_contained(mlir::cast<mlir::DenseI32ArrayAttr>(entry[1]).asArrayRef(),
                               static_cast<int32_t>(propertyRefOp.getPosition())))
        {
            return true;
        }
    }

    return false;
}

// Is this release of a field's old value a fill (TSLANG 47): the field was tested empty on the way
// here, and nothing that may write it ran since? The test reads the field itself, or a `let` or
// `const` declared from it that nothing assigns before the test (`let r = this.cached; if (!r) {...}`),
// in the block that reads the field. Every way to the release comes from that block, through no
// loop that skips it, and nothing on those ways may write the field. `callMayWrite` answers for
// each call on the way.
inline bool fillsEmptyField(mlir_ts::ReleaseSlotOp releaseSlotOp, llvm::function_ref<bool(mlir::Operation *call)> callMayWrite)
{
    auto field = releaseSlotOp.getSlot().getDefiningOp<mlir_ts::PropertyRefOp>();
    auto *block = releaseSlotOp->getBlock();
    if (!field || field->getParentRegion() != releaseSlotOp->getParentRegion())
    {
        return false;
    }

    // the branch that proves the field empty: on the way into the release's block, or into a block
    // that is the only way to it
    mlir_ts::LoadOp testOp;
    llvm::SmallPtrSet<mlir::Block *, 8> chain;
    for (auto *on = block; on && !testOp && chain.insert(on).second; on = on->getSinglePredecessor())
    {
        auto [condition, holds] = branchInto(on);
        if (!condition)
        {
            continue;
        }

        auto tested = testedEmpty(condition, holds);
        testOp = tested ? tested.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
    }

    if (!testOp || testOp->getParentRegion() != releaseSlotOp->getParentRegion())
    {
        return false;
    }

    // what the test reads holds the field's value: the field, or a local declared from it in its block
    mlir::Operation *fieldRead = testOp;
    mlir::Value local;
    if (auto propertyRefOp = testOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>())
    {
        if (!sameField(propertyRefOp, field))
        {
            return false;
        }
    }
    else if (auto varOp = testOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
             varOp && !varOp.getCaptured().value_or(false) && varOp.getInitializer())
    {
        auto initOp = varOp.getInitializer().getDefiningOp<mlir_ts::LoadOp>();
        auto initField = initOp ? initOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        if (!initField || !sameField(initField, field) || initOp->getBlock() != testOp->getBlock() ||
            varOp->getBlock() != testOp->getBlock() || !initOp->isBeforeInBlock(varOp) || !varOp->isBeforeInBlock(testOp))
        {
            return false;
        }

        fieldRead = initOp;
        local = varOp.getResult();
    }
    else
    {
        return false;
    }

    auto *start = fieldRead->getBlock();
    if (start == block)
    {
        return false; // the test branches away from its own block
    }

    // the blocks on the ways from the read to the release: every way into them comes from the read's
    // block, and none comes round to the release's block again
    llvm::SmallPtrSet<mlir::Block *, 8> between;
    llvm::SmallVector<mlir::Block *> work(block->getPredecessors().begin(), block->getPredecessors().end());
    if (work.empty())
    {
        return false;
    }

    while (!work.empty())
    {
        auto *on = work.pop_back_val();
        if (on == block || (on != start && on->isEntryBlock()))
        {
            return false;
        }

        if (on == start || !between.insert(on).second)
        {
            continue;
        }

        work.append(on->getPredecessors().begin(), on->getPredecessors().end());
    }

    // nothing on those ways writes the field, nor the local before the test
    for (auto *op = fieldRead->getNextNode(); op; op = op->getNextNode())
    {
        auto beforeTest = op->isBeforeInBlock(testOp);
        if (mayWriteField(op, field, beforeTest ? local : mlir::Value(), callMayWrite))
        {
            return false;
        }
    }

    for (auto *on : between)
    {
        for (auto &op : *on)
        {
            if (mayWriteField(&op, field, mlir::Value(), callMayWrite))
            {
                return false;
            }
        }
    }

    for (auto *op = &block->front(); op != releaseSlotOp.getOperation(); op = op->getNextNode())
    {
        if (mayWriteField(op, field, mlir::Value(), callMayWrite))
        {
            return false;
        }
    }

    return true;
}

// Holds no block: a number, `null` or `undefined` widened, an empty optional, a string literal.
// Also a view of a value whose type owns none: a union's number payload made into another union
// (`GetValueFromUnion`, then `CreateUnionInstance`) is a number all the way. A `value_ref` is not
// such a type: it owns nothing by type, but one `ts.New` made is the object its view shows.
inline bool holdsNoBlock(mlir::Value value)
{
    if (!ownsHeap(value))
    {
        return true;
    }

    for (auto *def = value.getDefiningOp(); def; def = def->getOperand(0).getDefiningOp())
    {
        if (isLiteral(def))
        {
            return true;
        }

        // a function made a hybrid one (`f(double)`, `f((x) => x * 2)`): its `this` is null
        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(def);
            castOp && castOp.getIn().getDefiningOp<mlir_ts::SymbolRefOp>() && mlir::isa<mlir_ts::FunctionType>(castOp.getIn().getType()))
        {
            return true;
        }

        if (!isView(def))
        {
            return false;
        }

        auto in = def->getOperand(0);
        if (!ownsHeap(in) && !mlir::isa<mlir_ts::ValueRefType>(in.getType()))
        {
            return true;
        }
    }

    return false;
}

// An argument that holds no block (holdsNoBlock) - but not an opaque pointer, by which a call through
// an interface or a bound method is given its receiver (`ts.GetThis`), whose type owns nothing.
inline bool argumentHoldsNoBlock(mlir::Value arg)
{
    return !mlir::isa<mlir_ts::OpaqueType>(arg.getType()) && holdsNoBlock(arg);
}

// The one value a merge can bring a block in by: every other way into the block passes a default
// (`ts.Default`, `ts.Null`, `ts.Undef`) or what holds no block. `let [x, y] = a` reads each element
// behind a test of the array's length whose other side is the default, so `x` is that element read.
// Null when no way in, or more than one, passes a block.
inline mlir::Value soleBlockMergedInto(mlir::Value value)
{
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    llvm::SmallVector<mlir::Value> passed;
    if (!argument || !mergedInto(argument, passed))
    {
        return {};
    }

    mlir::Value sole;
    for (auto incoming : passed)
    {
        if (mlir::isa_and_nonnull<mlir_ts::DefaultOp, mlir_ts::NullOp, mlir_ts::UndefOp>(incoming.getDefiningOp()) ||
            holdsNoBlock(incoming))
        {
            continue;
        }

        if (sole && sole != incoming)
        {
            return {};
        }

        sole = incoming;
    }

    return sole;
}

// A value -mm=own copies rather than give a second owner (spec 22.1): a string, a string literal,
// a union of strings and null that needs no tag (one pointer), or an optional of one of those
// (`{ptr, i1}`).
inline bool isCopyableString(mlir::Type type)
{
    auto isText = [](mlir::Type member) {
        if (auto literalType = mlir::dyn_cast<mlir_ts::LiteralType>(member))
        {
            return mlir::isa<mlir_ts::StringType>(literalType.getElementType());
        }

        return mlir::isa<mlir_ts::StringType>(member);
    };

    // data nothing owns beside a string in a tagged union (`number | string`): copied as it is
    std::function<bool(mlir::Type)> isPlainData = [&](mlir::Type member) {
        if (auto literalType = mlir::dyn_cast<mlir_ts::LiteralType>(member))
        {
            return isPlainData(literalType.getElementType());
        }

        return mlir::isa<mlir::IntegerType, mlir::FloatType, mlir::IndexType, mlir_ts::NumberType, mlir_ts::BooleanType,
                         mlir_ts::CharType, mlir_ts::NullType, mlir_ts::UndefinedType>(member);
    };

    if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
    {
        // `{ptr, i1}`, or `{union, i1}` of a tagged union (`(number | string) | undefined`, a dictionary's
        // read): ts.StringCopy copies what it holds when the flag says it holds something
        return !mlir::isa<mlir_ts::OptionalType>(optionalType.getElementType()) &&
               isCopyableString(optionalType.getElementType());
    }

    if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
    {
        if (!llvm::any_of(unionType.getTypes(), isText))
        {
            return false;
        }

        // one that lowers to one pointer (strings and null): copied as a string is
        if (!typeHelper(type.getContext()).isUnionTypeNeedsTag(mlir::UnknownLoc::get(type.getContext()), unionType))
        {
            return llvm::all_of(unionType.getTypes(),
                                [&](mlir::Type member) { return isText(member) || mlir::isa<mlir_ts::NullType>(member); });
        }

        // a tagged one, `{tag, payload}`: its string payload copied when the tag says string, any other
        // member, data nothing owns, as it is (ts.StringCopy's lowering)
        return llvm::all_of(unionType.getTypes(), [&](mlir::Type member) { return isText(member) || isPlainData(member); });
    }

    return isText(type);
}

// A value -mm=own may copy rather than give a second owner (ts.StringCopy of it): a string as
// above, or an `any` box, copied into a new box with a copy of a string payload in it. Neither can
// change in place, so the copy cannot be told from the original.
inline bool isCopyableValue(mlir::Type type)
{
    return isCopyableString(type) || mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type);
}

// An array whose elements own nothing (`number[]`): a copy is a new header over a copy of the data
// block. It can be told from the original, so it is made only where a function says `@copies`.
inline bool isCopyableArray(mlir::Type type)
{
    auto arrayType = mlir::dyn_cast<mlir_ts::ArrayType>(type);
    return arrayType && !ownsHeap(mlir::UnknownLoc::get(type.getContext()), arrayType.getElementType());
}

// What -mm=own may copy at `at`: a copyable value anywhere, and an array in a function that says
// `@copies`.
inline bool isCopyableValueAt(mlir::Operation *at, mlir::Type type)
{
    if (isCopyableValue(type))
    {
        return true;
    }

    auto funcOp = at ? at->getParentOfType<mlir_ts::FuncOp>() : mlir_ts::FuncOp();
    return funcOp && funcOp->hasAttr(OWN_DECLARED_COPIES_ATTR_NAME) && isCopyableArray(type);
}

// Some view of `value` is a `ts.NewInterface`, which boxes what it shows into a block.
inline bool boxedByView(mlir::Value value)
{
    llvm::SmallVector<mlir::Value> values{value};
    while (!values.empty())
    {
        for (auto &use : values.pop_back_val().getUses())
        {
            auto *user = use.getOwner();
            if (isView(user) && use.getOperandNumber() == 0)
            {
                if (mlir::isa<mlir_ts::NewInterfaceOp>(user))
                {
                    return true;
                }

                values.push_back(user->getResult(0));
            }
        }
    }

    return false;
}

// Data nothing owns: what holds no block, a `ts.Constant` (its strings are immortal) or a field of
// one, and a tuple built of such (`[1, "a"]`, an object literal's fields read out of its constant).
// Retaining it takes nothing anyone gives back.
inline bool isConstantData(mlir::Value value)
{
    // a view that boxes it makes a block of its own: a folded object literal given as an interface
    // is a new block each time, which its own release destroys. And a `ts.New` is a block, though
    // its `value_ref` type owns nothing: it is the object its view shows.
    if (value.getDefiningOp<mlir_ts::NewOp>() || boxedByView(value))
    {
        return false;
    }

    if (holdsNoBlock(value))
    {
        return true;
    }

    auto *def = value.getDefiningOp();
    if (!def)
    {
        return false;
    }

    // (a type's descriptor - a union's tag - is its name, in read-only data)
    if (mlir::isa<mlir_ts::ConstantOp, mlir_ts::SymbolRefOp, mlir_ts::TypeDescriptorOp>(def))
    {
        return true;
    }

    // memory nothing owns that a call gives: gpuShared's and gpuLocal's (seen through its views too)
    if (def->hasAttr(OWN_CONSTANT_RESULT_ATTR_NAME))
    {
        return true;
    }

    if (auto *rootDef = rootOf(value).getDefiningOp(); rootDef && rootDef->hasAttr(OWN_CONSTANT_RESULT_ATTR_NAME))
    {
        return true;
    }

    // null or undefined seen as what may hold a block (`on() ? mk(3) : null` as a `Node | null`):
    // it holds none - but not one boxed into `any` (or `unknown`) on the way, a block of its own which
    // its release frees: taken for constant data, `{ t: <any>undefined }` was not checked for a move,
    // so the store into the object took the box and the temporary's release gave it back as well (a
    // double free, which wasm's checked heap and Linux caught; TSLANG 153)
    auto root = value;
    while (auto castOp = root.getDefiningOp<mlir_ts::CastOp>())
    {
        if (mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getType()))
        {
            return false;
        }

        root = castOp.getIn();
    }

    if (root.getDefiningOp<mlir_ts::NullOp>() || root.getDefiningOp<mlir_ts::UndefOp>() ||
        root.getDefiningOp<mlir_ts::OptionalUndefOp>())
    {
        return true;
    }

    // a function, which a `ts.SymbolRef` names, seen as a function value: it has no capture box.
    // Seen through its views too - that function value given as a `(() => void) | null`
    if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(def))
    {
        auto functionCastOp = rootOf(value).getDefiningOp<mlir_ts::CastOp>();
        if (functionCastOp && functionCastOp.getIn().getDefiningOp<mlir_ts::SymbolRefOp>())
        {
            return true;
        }
    }

    // a field of such data: of a `ts.Constant`, or of a tuple of literals re-made as a named one
    if (auto extractOp = mlir::dyn_cast<mlir_ts::ExtractPropertyOp>(def))
    {
        return isConstantData(extractOp.getObject());
    }

    // ...and a union made of such data and its tag (`[{ c: "" }, { c: 0 }]` makes each `c` a
    // `string | s32`): the same literal or number, tagged
    if (mlir::isa<mlir_ts::CreateTupleOp, mlir_ts::CreateUnionInstanceOp>(def))
    {
        return llvm::all_of(def->getOperands(), [](mlir::Value operand) { return isConstantData(operand); });
    }

    return false;
}

// A non-owning local a `ts.Constant` initializes, used only through its fields and its reads: the
// local MLIRGen builds an object literal in.
inline bool isConstantRecordLocal(mlir_ts::VariableOp varOp)
{
    if (isOwningVariable(varOp) || varOp.getCaptured().value_or(false) || !varOp.getInitializer() ||
        !varOp.getInitializer().getDefiningOp<mlir_ts::ConstantOp>())
    {
        return false;
    }

    return llvm::all_of(varOp->getUsers(), [](mlir::Operation *user) {
        return mlir::isa<mlir_ts::LoadOp, mlir_ts::PropertyRefOp>(user);
    });
}

// The block an object literal is boxed into when it is given as an object or an interface: a
// `ts.New` of a `value_ref`, filled by one store of the record's read (spec 27). Its views (the
// object, the interface) are it. Null for anything else.
inline mlir_ts::NewOp recordBoxOf(mlir::Value value)
{
    auto newOp = rootOf(value).getDefiningOp<mlir_ts::NewOp>();
    if (!newOp || !mlir::isa<mlir_ts::ValueRefType>(newOp.getType()))
    {
        return {};
    }

    mlir_ts::StoreOp fill;
    for (auto &use : newOp->getUses())
    {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(use.getOwner());
        if (!storeOp || storeOp.getReference() != use.get())
        {
            continue;
        }

        if (fill)
        {
            return {};
        }

        fill = storeOp;
    }

    auto read = fill ? fill.getValue().getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
    auto varOp = read ? read.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    return varOp && isConstantRecordLocal(varOp) ? newOp : mlir_ts::NewOp();
}

// The local an object literal is built in, from its read, or from the box it is copied into (or a
// view of that box). Null for anything else.
inline mlir_ts::VariableOp recordLocalOf(mlir::Value value)
{
    if (auto boxOp = recordBoxOf(value))
    {
        for (auto *user : boxOp->getUsers())
        {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (storeOp && storeOp.getReference() == boxOp.getResult())
            {
                value = storeOp.getValue();
            }
        }
    }

    auto read = value.getDefiningOp<mlir_ts::LoadOp>();
    auto varOp = read ? read.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    return varOp && isConstantRecordLocal(varOp) ? varOp : mlir_ts::VariableOp();
}

// An object literal that owns what it holds (spec 27): its read, the box it is copied into, or a view
// of that box (the interface it is given as), where every field that owns a block holds what the
// constant put there (null, a number, an immortal literal), nothing at all, or a fresh value stored
// into it - a new object, a call's result, a literal, a `const` local folded into the value it holds.
// Each such value moves into the record: its own check, against the record's retain, decides that
// nothing uses it after (OwnershipInferencePass's recordRetainOf). A read out of a place (`this.pos`)
// or a parameter is a borrow, and such a record is not this one. A read of an owning `let` (`return
// { s, n }`) moves out of the local: the record's retain is that slot's receiver, whose move check
// cancels the slot's release and refuses a use after it (OwnershipInferencePass::recordSlotLoads).
// An owning record built in a local of its own and read once into the field (`{ t: [i, [i]] }`) moves
// in whole (nestedRecordRead).
inline bool isOwningRecord(mlir::Value value);

// The one read of a record local (`[i, [i]]` inside `{ t: [i, [i]] }`) that owns what it holds, given
// only as `value`: it moves into what takes it, with what it holds. Null for anything else.
inline mlir_ts::LoadOp nestedRecordRead(mlir::Value value)
{
    auto loadOp = rootOf(value).getDefiningOp<mlir_ts::LoadOp>();
    auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    if (!varOp || !isConstantRecordLocal(varOp) || !loadOp->hasOneUse())
    {
        return {};
    }

    auto reads = llvm::count_if(varOp->getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::LoadOp>(user); });
    return reads == 1 && isOwningRecord(loadOp.getResult()) ? loadOp : mlir_ts::LoadOp();
}

inline bool isParameterSlot(mlir_ts::VariableOp varOp, int &index);

// The read of a parameter its function keeps (OWN_PARAMS_ATTR_NAME): the caller gave it up, so what
// it is stored into owns it (`return { k }` of a kept string `k`, own spec 95). Null for anything else.
inline mlir_ts::LoadOp keptParamRead(mlir::Value value)
{
    auto loadOp = rootOf(value).getDefiningOp<mlir_ts::LoadOp>();
    auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    auto index = -1;
    auto *function = varOp ? varOp->getParentOfType<mlir_ts::FuncOp>().getOperation() : nullptr;
    if (!function || varOp.getCaptured().value_or(false) || !isParameterSlot(varOp, index) ||
        !llvm::is_contained(ownedParams(function), index))
    {
        return {};
    }

    return loadOp;
}

// What a field of an owning record may be given: a fresh value, one that holds no block, an owning `let`'s read, a
// nested record's read, a kept parameter's read - or a tuple made of such values for it (`[x, [x, a]]`), which moves in
// with them
inline bool ownedFieldValue(mlir::Value value)
{
    if (auto createTupleOp = value.getDefiningOp<mlir_ts::CreateTupleOp>())
    {
        return llvm::all_of(createTupleOp->getOperands(), [](mlir::Value operand) { return ownedFieldValue(operand); });
    }

    return isFresh(rootOf(value)) || holdsNoBlock(value) || slotLoadOf(value) || nestedRecordRead(value) || keptParamRead(value);
}

inline bool isOwningRecord(mlir::Value value)
{
    auto varOp = recordLocalOf(value);
    if (!varOp)
    {
        return false;
    }

    auto mth = typeHelper(value.getContext());
    for (auto *user : varOp->getUsers())
    {
        auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
        if (!propertyRefOp)
        {
            continue;
        }

        // a method's field is a `!ts.bound_ref`, which holds a function, not a block
        auto field = propertyRefOp.getResult();
        auto refType = mlir::dyn_cast<mlir_ts::RefType>(field.getType());
        if (refType && !mth.ownsHeapMemory(field.getLoc(), refType.getElementType()))
        {
            continue;
        }

        for (auto *fieldUser : field.getUsers())
        {
            if (mlir::isa<mlir_ts::LoadOp>(fieldUser))
            {
                continue;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
            if (!storeOp || storeOp.getReference() != field || !ownedFieldValue(storeOp.getValue()))
            {
                return false;
            }
        }
    }

    return true;
}

// A captured variable's cell, as a closure body reaches it: read out of a field of its capture box
// (or of any other block - a RefType loaded from somewhere is a cell). Its variable lives in
// whatever function declared it, so an assignment through it may destroy a value that function, and
// the closures over the same cell, hold borrows of.
inline bool isLoadedCell(mlir::Value value)
{
    auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
    return loadOp && mlir::isa<mlir_ts::RefType>(loadOp.getType());
}

// A read of a catch clause's variable, which ts.SaveCatchVar fills with what was thrown and
// nothing else assigns: the exception's value, not this function's nor any global's.
inline bool isCaughtValue(mlir::Value value)
{
    auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
    auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    if (!varOp || varOp.getInitializer() || varOp.getCaptured().value_or(false))
    {
        return false;
    }

    auto saved = false;
    for (auto *user : varOp->getUsers())
    {
        if (mlir::isa<mlir_ts::SaveCatchVarOp>(user))
        {
            saved = true;
        }
        else if (!mlir::isa<mlir_ts::LoadOp, mlir_ts::DebugVariableOp>(user))
        {
            return false;
        }
    }

    return saved;
}

// A captured variable's cell, in the function that declared it.
inline bool isCellVariable(mlir::Value value)
{
    auto varOp = value.getDefiningOp<mlir_ts::VariableOp>();
    return varOp && varOp.getCaptured().value_or(false) && !varOp->hasAttr(CAPTURE_BOX_ATTR_NAME);
}

// The capture box a closure was built over, if `value` is a capture box's own variable.
inline mlir_ts::CreateBoundFunctionOp closureOfBox(mlir::Value box)
{
    auto varOp = box.getDefiningOp<mlir_ts::VariableOp>();
    if (!varOp || !varOp->hasAttr(CAPTURE_BOX_ATTR_NAME))
    {
        return {};
    }

    for (auto *user : box.getUsers())
    {
        if (auto boundOp = mlir::dyn_cast<mlir_ts::CreateBoundFunctionOp>(user);
            boundOp && boundOp.getThisVal() == box && boundOp->hasAttr(OWNS_CAPTURE_ATTR_NAME))
        {
            return boundOp;
        }
    }

    return {};
}

// The function's own parameter a value is: the argument itself, or a read of the parameter's slot,
// seen through views; null for anything else
inline mlir::BlockArgument parameterRead(mlir::Value value)
{
    value = rootOf(value);
    // the parameter's slot: `ts.Param` in MLIRGen, `ts.Variable` initialized from it by the time the
    // own passes run
    if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
    {
        auto *slot = loadOp.getReference().getDefiningOp();
        if (auto varOp = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(slot); varOp && varOp.getInitializer())
        {
            value = varOp.getInitializer();
        }
        else if (auto paramOp = mlir::dyn_cast_or_null<mlir_ts::ParamOp>(slot))
        {
            value = paramOp->getOperand(0);
        }
        else
        {
            return {};
        }
    }

    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    if (!argument || !argument.getOwner()->isEntryBlock() || !mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()))
    {
        return {};
    }

    return argument;
}

// `this` of the class member a function is: its first parameter, of a class type, or a read of the
// parameter's slot, seen through views (spec 70)
inline bool isMemberThis(mlir::Value value)
{
    auto argument = parameterRead(value);
    if (!argument || !mlir::isa<mlir_ts::ClassType>(argument.getType()))
    {
        return false;
    }

    // a closure's body takes its box first (a reference to the tuple of what it captures): its first
    // parameter is the one after it, so an arrow that captures something and fills a field of the
    // object it is given is the same back-reference as one that captures nothing (spec 75)
    auto *block = argument.getOwner();
    auto first = 0u;
    if (argument.getArgNumber() > 0 && block->getNumArguments() > 1)
    {
        auto boxType = mlir::dyn_cast<mlir_ts::RefType>(block->getArgument(0).getType());
        first = boxType && mlir::isa<mlir_ts::TupleType>(boxType.getElementType()) ? 1 : 0;
    }

    return argument.getArgNumber() == first;
}

// A copy a closure's own box holds, read out of it (the box is the closure body's first argument): the
// enclosing frame's, which the box keeps for as long as the closure runs
inline bool isOwnCaptureRead(mlir::Value value)
{
    value = rootOf(value);
    auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
    auto propertyRefOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
    auto argument = propertyRefOp ? mlir::dyn_cast<mlir::BlockArgument>(propertyRefOp.getObjectRef()) : mlir::BlockArgument();
    return argument && argument.getArgNumber() == 0 && argument.getOwner()->isEntryBlock() &&
           mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()) &&
           mlir::isa<mlir_ts::RefType>(argument.getType()) && !mlir::isa<mlir_ts::RefType>(value.getType());
}

// A value a closure may capture by copy and borrow while it does not escape: the function's parameter
// (MLIRGen captures one nothing assigns by copy, `this` too - spec 70), or a copy its own box holds
inline bool isBorrowableCapture(mlir::Value value)
{
    return parameterRead(value) || isOwnCaptureRead(value);
}

// A field of the member's `this`: of its object, or of a base class's storage in it (spec 57)
inline bool isFieldOfMemberThis(mlir::Value ref)
{
    auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
    if (!propertyRefOp)
    {
        return false;
    }

    auto object = propertyRefOp->getOperand(0);
    while (auto baseRefOp = object.getDefiningOp<mlir_ts::PropertyRefOp>())
    {
        auto refType = mlir::dyn_cast<mlir_ts::RefType>(baseRefOp.getType());
        if (!refType || !mlir::isa<mlir_ts::ClassStorageType>(refType.getElementType()))
        {
            return false;
        }

        object = baseRefOp->getOperand(0);
    }

    return isMemberThis(object);
}

// A field of the object `object` is: of the object itself, or of a base class's storage in it
inline bool isFieldOfObject(mlir::Value ref, mlir::Value object)
{
    auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
    if (!propertyRefOp || !object)
    {
        return false;
    }

    auto base = propertyRefOp->getOperand(0);
    while (auto baseRefOp = base.getDefiningOp<mlir_ts::PropertyRefOp>())
    {
        auto refType = mlir::dyn_cast<mlir_ts::RefType>(baseRefOp.getType());
        if (!refType || !mlir::isa<mlir_ts::ClassStorageType>(refType.getElementType()))
        {
            return false;
        }

        base = baseRefOp->getOperand(0);
    }

    return rootOf(base) == object;
}

// A back-reference's box (spec 70): it holds the member's `this` and nothing else that owns a block,
// and the closure over it is stored once, into a field of that `this`; anything else done with the
// closure is a call through it, a view of it, or a count of it. The box borrows the object: the
// field owns the closure, and the object bounds it.
// The same of an object a `const` of this function names, made here: `c.onTick = () => { c.seen++ }`.
// Owned by its box, `c` was owned by a closure it owned itself, and clearing the field freed it.
inline bool isBackReferenceBox(mlir::Value box)
{
    auto boundOp = closureOfBox(box);
    if (!boundOp)
    {
        return false;
    }

    auto holdsThis = false;
    // the object made here that the box holds, when it is not the member's `this`
    mlir::Value object;
    for (auto *user : box.getUsers())
    {
        if (user == boundOp.getOperation() || mlir::isa<mlir_ts::RetainCellOp, mlir_ts::ReleaseCellOp>(user))
        {
            continue;
        }

        auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
        if (!propertyRefOp)
        {
            return false;
        }

        for (auto *fieldUser : propertyRefOp->getUsers())
        {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
            if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
            {
                return false;
            }

            if (isMemberThis(storeOp.getValue()))
            {
                holdsThis = true;
            }
            else if (!holdsNoBlock(storeOp.getValue()))
            {
                auto held = rootOf(storeOp.getValue());
                if (!mlir::isa<mlir_ts::ClassType>(held.getType()) || !isFresh(held) || (object && object != held))
                {
                    return false;
                }

                object = held;
            }
        }
    }

    if (holdsThis == static_cast<bool>(object))
    {
        return false; // neither, or both: the box would borrow one and own the other
    }

    auto stores = 0;
    llvm::SmallVector<mlir::Value> pending{boundOp.getResult()};
    while (!pending.empty())
    {
        auto value = pending.pop_back_val();
        for (auto *user : value.getUsers())
        {
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::GetThisOp, mlir_ts::GetMethodOp>(user))
            {
                continue;
            }

            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                storeOp && storeOp.getValue() == value &&
                (holdsThis ? isFieldOfMemberThis(storeOp.getReference()) : isFieldOfObject(storeOp.getReference(), object)))
            {
                ++stores;
                continue;
            }

            if (isView(user))
            {
                pending.push_back(user->getResult(0));
                continue;
            }

            return false;
        }
    }

    return stores == 1;
}

// The class storage a field is in: of a class object, or of a base class's storage in one; null for
// any other field
inline mlir_ts::ClassStorageType fieldOwnerStorage(mlir_ts::PropertyRefOp propertyRefOp)
{
    auto type = propertyRefOp->getOperand(0).getType();
    if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
    {
        type = refType.getElementType();
    }

    if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type))
    {
        return mlir::dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType());
    }

    return mlir::dyn_cast<mlir_ts::ClassStorageType>(type);
}

// Can a value of type `holder`, released, free a value of type `target`: is `target` the holder, or
// under it, by the types its fields, elements and members can hold (TSLANG 84)? A class not known to be
// of that class only (not @final, OWN_FINAL_CLASSES_ATTR_NAME) may be a subclass holding anything, and
// an interface, `any`, a function (its captures) or a type not listed here may too.
inline bool typeMayHold(mlir::ModuleOp module, mlir::Type holder, mlir::Type target, llvm::SmallPtrSetImpl<mlir::Type> &seen)
{
    if (holder == target)
    {
        return true;
    }

    if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(target))
    {
        return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) { return typeMayHold(module, holder, member, seen); });
    }

    if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(target))
    {
        return typeMayHold(module, holder, optionalType.getElementType(), seen);
    }

    // a value that holds no block (a number, a string's text is its own) frees nothing else, whatever the target -
    // not a subclass's object either (TSLANG 237: an `int[]`'s elements)
    if (mlir::isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::StringType, mlir_ts::CharType, mlir_ts::LiteralType,
                  mlir_ts::NullType, mlir_ts::UndefinedType, mlir_ts::EnumType, mlir::IntegerType,
                  mlir::FloatType, mlir::IndexType>(holder))
    {
        return false;
    }

    // the target an object of its type only: an array, or a @final class's (not a base class's, whose
    // object may be a subclass's, held in a field of that type)
    if (auto targetClass = mlir::dyn_cast<mlir_ts::ClassType>(target))
    {
        auto finals = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_FINAL_CLASSES_ATTR_NAME) : mlir::ArrayAttr();
        auto name = targetClass.getName().getValue();
        if (!finals || !llvm::any_of(finals.getAsRange<mlir::StringAttr>(), [&](mlir::StringAttr each) { return each.getValue() == name; }))
        {
            return true;
        }
    }
    else if (!mlir::isa<mlir_ts::ArrayType>(target))
    {
        return true;
    }

    if (mlir::isa<mlir_ts::OpaqueType>(holder))
    {
        return false;
    }

    if (!seen.insert(holder).second)
    {
        return false; // its fields are looked at already
    }

    if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(holder))
    {
        return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) { return typeMayHold(module, member, target, seen); });
    }

    if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(holder))
    {
        return typeMayHold(module, optionalType.getElementType(), target, seen);
    }

    if (auto arrayType = mlir::dyn_cast<mlir_ts::ArrayType>(holder))
    {
        return typeMayHold(module, arrayType.getElementType(), target, seen);
    }

    if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(holder))
    {
        auto finals = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_FINAL_CLASSES_ATTR_NAME) : mlir::ArrayAttr();
        auto name = classType.getName().getValue();
        auto isFinal = finals && llvm::any_of(finals.getAsRange<mlir::StringAttr>(), [&](mlir::StringAttr each) { return each.getValue() == name; });
        auto storageType = mlir::dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType());
        if (!isFinal || !storageType)
        {
            return true;
        }

        return llvm::any_of(storageType.getFields(), [&](mlir_ts::FieldInfo field) { return typeMayHold(module, field.type, target, seen); });
    }

    return true;
}

inline bool typeMayHold(mlir::ModuleOp module, mlir::Type holder, mlir::Type target)
{
    llvm::SmallPtrSet<mlir::Type, 8> seen;
    return typeMayHold(module, holder, target, seen);
}

// Is `ref` a private field nothing writes after its object's constructor (OWN_STABLE_FIELDS_ATTR_NAME, the
// signature pass's, TSLANG 73)?
inline bool isStableField(mlir::Value ref)
{
    auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
    auto storage = propertyRefOp ? fieldOwnerStorage(propertyRefOp) : mlir_ts::ClassStorageType();
    auto module = propertyRefOp ? propertyRefOp->getParentOfType<mlir::ModuleOp>() : mlir::ModuleOp();
    auto entries = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_STABLE_FIELDS_ATTR_NAME) : mlir::ArrayAttr();
    if (!storage)
    {
        return false;
    }

    if (entries && llvm::any_of(entries.getAsRange<mlir::ArrayAttr>(), [&](mlir::ArrayAttr entry) {
            return mlir::cast<mlir::TypeAttr>(entry[0]).getValue() == storage &&
                   mlir::cast<mlir::IntegerAttr>(entry[1]).getInt() == propertyRefOp.getPosition();
        }))
    {
        return true;
    }

    // ...or a readonly field of a base class another module may extend, read through the base part of an object
    // of a class no other module can (OWN_CLOSED_READONLY_FIELDS_ATTR_NAME, TSLANG 249)
    auto closed = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_CLOSED_READONLY_FIELDS_ATTR_NAME) : mlir::ArrayAttr();
    if (!closed)
    {
        return false;
    }

    // the object the base part is of: up through the base parts (`this.Base.Mid.field`)
    auto object = propertyRefOp.getObjectRef();
    for (auto depth = 0; depth < 64; ++depth)
    {
        auto basePartOp = object.getDefiningOp<mlir_ts::PropertyRefOp>();
        auto refType = basePartOp ? mlir::dyn_cast<mlir_ts::RefType>(basePartOp.getType()) : mlir_ts::RefType();
        if (!refType || !mlir::isa<mlir_ts::ClassStorageType>(refType.getElementType()))
        {
            break;
        }

        object = basePartOp.getObjectRef();
    }

    auto objectType = object.getType();
    if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(objectType))
    {
        objectType = refType.getElementType();
    }

    auto classType = mlir::dyn_cast<mlir_ts::ClassType>(objectType);
    auto objectStorage = classType ? classType.getStorageType() : mlir::Type();
    if (!objectStorage || objectStorage == storage)
    {
        return false;
    }

    return llvm::any_of(closed.getAsRange<mlir::ArrayAttr>(), [&](mlir::ArrayAttr entry) {
        return mlir::cast<mlir::TypeAttr>(entry[0]).getValue() == objectStorage &&
               mlir::cast<mlir::TypeAttr>(entry[1]).getValue() == storage &&
               mlir::cast<mlir::IntegerAttr>(entry[2]).getInt() == propertyRefOp.getPosition();
    });
}

// Is `ref` a field some back-reference is stored into (OWN_BACK_REFERENCE_FIELDS_ATTR_NAME, the
// signature pass's)? What it holds may borrow the object it is in, so it is never taken out of it
inline bool isBackReferenceField(mlir::Value ref)
{
    auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
    auto storage = propertyRefOp ? fieldOwnerStorage(propertyRefOp) : mlir_ts::ClassStorageType();
    auto module = propertyRefOp ? propertyRefOp->getParentOfType<mlir::ModuleOp>() : mlir::ModuleOp();
    auto entries = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_BACK_REFERENCE_FIELDS_ATTR_NAME) : mlir::ArrayAttr();
    if (!storage || !entries)
    {
        return false;
    }

    return llvm::any_of(entries.getAsRange<mlir::ArrayAttr>(), [&](mlir::ArrayAttr entry) {
        return mlir::cast<mlir::TypeAttr>(entry[0]).getValue() == storage &&
               mlir::cast<mlir::IntegerAttr>(entry[1]).getInt() == propertyRefOp.getPosition();
    });
}

// A method of the member's `this` bound to it (`this.m`), seen through views (spec 70). Its release
// frees nothing of the object (the closure's tag is null for a bound method): it borrows it
inline bool isBoundMethodOfMemberThis(mlir::Value value)
{
    auto *def = rootOf(value).getDefiningOp();
    return def && mlir::isa<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(def) &&
           isMemberThis(def->getOperand(0));
}

// A store of a back-reference into a field of the member's `this` (spec 70): a closure over a
// back-reference's box, or a bound method of that `this`
inline bool isBackReferenceStore(mlir_ts::StoreOp storeOp)
{
    if (!isFieldOfMemberThis(storeOp.getReference()))
    {
        return false;
    }

    if (isBoundMethodOfMemberThis(storeOp.getValue()))
    {
        return true;
    }

    auto boundOp = rootOf(storeOp.getValue()).getDefiningOp<mlir_ts::CreateBoundFunctionOp>();
    return boundOp && isBackReferenceBox(boundOp.getThisVal());
}

// Is this the slot of parameter `argument` - a local declared from it that owns nothing, is not
// captured, and is never assigned, so every read of it is the argument?
inline bool isParameterSlot(mlir_ts::VariableOp varOp, int &index)
{
    auto init = varOp.getInitializer();
    auto argument = init ? mlir::dyn_cast<mlir::BlockArgument>(init) : mlir::BlockArgument();
    // a parameter with a default (`d: T[] = []`): its slot holds the argument given, or the default
    // made here when none was - fresh, or holding no block - so it is the parameter's as an
    // undefaulted one's is
    if (argument && !argument.getOwner()->isEntryBlock())
    {
        llvm::SmallVector<mlir::Value> merged;
        mlir::BlockArgument given;
        if (!mergedInto(argument, merged))
        {
            return false;
        }

        // each seen through its views: the argument given is the optional parameter itself
        for (auto incoming : merged)
        {
            auto passed = mlir::dyn_cast<mlir::BlockArgument>(incoming);
            if (passed && passed.getOwner()->isEntryBlock() && (!given || given == passed))
            {
                given = passed;
            }
            else if (!isFresh(incoming) && !holdsNoBlock(incoming))
            {
                return false;
            }
        }

        argument = given;
    }

    if (!argument || !argument.getOwner()->isEntryBlock() ||
        !mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()) || isOwningVariable(varOp) ||
        varOp.getCaptured().value_or(false))
    {
        return false;
    }

    auto assigned = llvm::any_of(varOp.getResult().getUsers(), [&](mlir::Operation *user) {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
        return storeOp && storeOp.getReference() == varOp.getResult();
    });
    if (assigned)
    {
        return false;
    }

    index = argument.getArgNumber();
    return true;
}

// The slots of a function's parameter (isParameterSlot): the local made of it, or, for a parameter
// with a default, the local made of the argument given or the default.
inline llvm::SmallVector<mlir_ts::VariableOp, 1> parameterSlotsOf(mlir::BlockArgument argument)
{
    llvm::SmallVector<mlir_ts::VariableOp, 1> slots;
    auto add = [&](mlir::Operation *user) {
        auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
        auto index = -1;
        if (varOp && isParameterSlot(varOp, index) && index == static_cast<int>(argument.getArgNumber()) &&
            !llvm::is_contained(slots, varOp))
        {
            slots.push_back(varOp);
        }
    };

    for (auto *user : argument.getUsers())
    {
        add(user);
        if (!mlir::isa<mlir_ts::ValueOp>(user))
        {
            continue;
        }

        for (auto &use : user->getResult(0).getUses())
        {
            auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>(use.getOwner());
            auto merged = branchOp ? branchOp.getSuccessorBlockArgument(use.getOperandNumber()) : std::nullopt;
            if (!merged)
            {
                continue;
            }

            for (auto *mergedUser : merged->getUsers())
            {
                add(mergedUser);
            }
        }
    }

    return slots;
}

// The object a method call is made on: `ts.GetThis` of a method bound to it - by its class, or by an
// interface value whose method it is (`i.m`: the object the interface value is a view of, spec 31).
// Null otherwise.
inline mlir::Value boundThis(mlir::Value value)
{
    auto getThisOp = value.getDefiningOp<mlir_ts::GetThisOp>();
    auto *bound = getThisOp ? getThisOp.getOperand().getDefiningOp() : nullptr;
    if (auto refOp = mlir::dyn_cast_or_null<mlir_ts::ThisVirtualSymbolRefOp>(bound))
    {
        return refOp.getThisVal();
    }

    if (auto refOp = mlir::dyn_cast_or_null<mlir_ts::ThisSymbolRefOp>(bound))
    {
        return refOp.getThisVal();
    }

    if (auto refOp = mlir::dyn_cast_or_null<mlir_ts::InterfaceSymbolRefOp>(bound); refOp && !isInterfaceField(refOp.getResult()))
    {
        return refOp.getInterfaceVal();
    }

    return {};
}

// The object a method is called on, as an argument of the call: `this` of the method bound to it (boundThis), or of
// the method an optional chain bound (`G?.m()`: `ts.GetThis` of the `ts.Value` taken out of the chain's optional,
// whose every path that found an object bound the method to that one - a `ts.If` before the affine lowering, a block
// argument after). Anything else is the argument itself (#1252: the global's read lent to the call).
inline mlir::Value methodObjectOf(mlir::Value argument)
{
    if (auto object = boundThis(argument))
    {
        return object;
    }

    auto getThisOp = argument.getDefiningOp<mlir_ts::GetThisOp>();
    auto valueOp = getThisOp ? getThisOp.getOperand().getDefiningOp<mlir_ts::ValueOp>() : mlir_ts::ValueOp();
    if (!valueOp)
    {
        return argument;
    }

    mlir::Value object;
    auto take = [&](mlir::Value incoming) {
        if (!incoming)
        {
            return false;
        }

        if (incoming.getDefiningOp<mlir_ts::OptionalUndefOp>())
        {
            return true;
        }

        auto optionalValueOp = incoming.getDefiningOp<mlir_ts::OptionalValueOp>();
        auto *bound = optionalValueOp ? optionalValueOp->getOperand(0).getDefiningOp() : nullptr;
        mlir::Value found;
        if (auto virtualRefOp = mlir::dyn_cast_or_null<mlir_ts::ThisVirtualSymbolRefOp>(bound))
        {
            found = virtualRefOp.getThisVal();
        }
        else if (auto thisRefOp = mlir::dyn_cast_or_null<mlir_ts::ThisSymbolRefOp>(bound))
        {
            found = thisRefOp.getThisVal();
        }
        else if (auto interfaceRefOp = mlir::dyn_cast_or_null<mlir_ts::InterfaceSymbolRefOp>(bound);
                 interfaceRefOp && !isInterfaceField(interfaceRefOp.getResult()))
        {
            found = interfaceRefOp.getInterfaceVal();
        }

        if (!found || (object && rootOf(object) != rootOf(found)))
        {
            return false;
        }

        object = found;
        return true;
    };

    auto optional = valueOp->getOperand(0);
    if (auto result = mlir::dyn_cast<mlir::OpResult>(optional))
    {
        auto ifOp = mlir::dyn_cast<mlir_ts::IfOp>(result.getOwner());
        if (!ifOp)
        {
            return argument;
        }

        for (auto *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()})
        {
            auto resultOp = region->empty() ? mlir_ts::ResultOp() : mlir::dyn_cast<mlir_ts::ResultOp>(region->front().getTerminator());
            if (!resultOp || !take(resultOp->getOperand(result.getResultNumber())))
            {
                return argument;
            }
        }

        return object ? object : argument;
    }

    auto merged = mlir::dyn_cast<mlir::BlockArgument>(optional);
    if (!merged)
    {
        return argument;
    }

    for (auto *pred : merged.getOwner()->getPredecessors())
    {
        auto branch = mlir::dyn_cast<mlir::BranchOpInterface>(pred->getTerminator());
        if (!branch)
        {
            return argument;
        }

        for (unsigned index = 0; index < branch->getNumSuccessors(); index++)
        {
            if (branch->getSuccessor(index) == merged.getOwner() &&
                !take(branch.getSuccessorOperands(index)[merged.getArgNumber()]))
            {
                return argument;
            }
        }
    }

    return object ? object : argument;
}

// The places a call's result is read through, from the argument it borrows (OWN_RESULT_PLACES_ATTR_NAME); none when
// the call does not say.
inline std::optional<llvm::SmallVector<std::pair<int64_t, mlir::Type>>> resultPlaces(mlir::Operation *op)
{
    auto attr = op ? op->getAttrOfType<mlir::ArrayAttr>(OWN_RESULT_PLACES_ATTR_NAME) : mlir::ArrayAttr();
    if (!attr)
    {
        return std::nullopt;
    }

    llvm::SmallVector<std::pair<int64_t, mlir::Type>> places;
    for (auto entry : attr.getAsRange<mlir::ArrayAttr>())
    {
        places.push_back({mlir::cast<mlir::IntegerAttr>(entry[0]).getInt(), mlir::cast<mlir::TypeAttr>(entry[1]).getValue()});
    }

    return places;
}

// The parameter whose argument `value` is a borrow of, or -1 (spec 2.4, borrowed-from-argument).
// Seen through views, casts out of `!ts.opaque`, `ts.Unbox` (the payload an `any` box holds), the
// object a method is called on,
// reads out of fields and elements (the argument's block holds them), and results that borrow an
// argument, down to a read of a parameter's slot or the parameter itself. Merged values must all
// agree; one that holds no block (`null`) agrees with any. A value the function made, a local, a
// global: -1.
inline int borrowedParam(mlir::Value value, int depth = 0)
{
    if (depth > 32)
    {
        return -1;
    }

    value = rootOf(value);
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value))
    {
        if (argument.getOwner()->isEntryBlock())
        {
            return mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()) ? argument.getArgNumber() : -1;
        }

        llvm::SmallVector<mlir::Value> merged;
        if (!mergedInto(argument, merged))
        {
            return -1;
        }

        auto found = -1;
        for (auto passed : merged)
        {
            if (holdsNoBlock(passed))
            {
                continue;
            }

            auto index = borrowedParam(passed, depth + 1);
            if (index < 0 || (found >= 0 && index != found))
            {
                return -1;
            }

            found = index;
        }

        return found;
    }

    if (auto object = boundThis(value))
    {
        return borrowedParam(object, depth + 1);
    }

    auto *def = value.getDefiningOp();
    // out of an opaque pointer, out of an interface (its `this`), or reading an interface value
    // back out of an `any` box: the same block
    if (auto castOp = mlir::dyn_cast_or_null<mlir_ts::CastOp>(def);
        castOp && (mlir::isa<mlir_ts::OpaqueType, mlir_ts::InterfaceType>(castOp.getIn().getType()) ||
                   (mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getIn().getType()) &&
                    mlir::isa<mlir_ts::InterfaceType>(castOp.getType()))))
    {
        return borrowedParam(castOp.getIn(), depth + 1);
    }

    if (auto extractOp = mlir::dyn_cast_or_null<mlir_ts::ExtractInterfaceThisOp>(def))
    {
        return borrowedParam(extractOp.getOperand(), depth + 1);
    }

    if (auto unboxOp = mlir::dyn_cast_or_null<mlir_ts::UnboxOp>(def))
    {
        return borrowedParam(unboxOp.getIn(), depth + 1);
    }

    // the member a union of object shapes holds, read out of it, and a field of that member: the union's (`s.box` of
    // a `Sq | Ci`, read in a branch for each shape, TSLANG 164)
    if (auto unionValueOp = mlir::dyn_cast_or_null<mlir_ts::GetValueFromUnionOp>(def))
    {
        return borrowedParam(unionValueOp->getOperand(0), depth + 1);
    }

    if (auto extractOp = mlir::dyn_cast_or_null<mlir_ts::ExtractPropertyOp>(def);
        extractOp && extractOp->getOperand(0).getDefiningOp<mlir_ts::GetValueFromUnionOp>())
    {
        return borrowedParam(extractOp->getOperand(0), depth + 1);
    }

    // a field, an element, a field through an interface: the argument's block holds them. A
    // handle's payload is any handle's, no parameter's.
    if (auto place = placeBase(value); place && place.kind != PlaceKind::SharedValue)
    {
        return borrowedParam(place.base, depth + 1);
    }

    if (auto loadOp = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(def))
    {
        auto ref = loadOp.getReference();
        // (a read that took the value out of its place: the function's own, #2873)
        if (loadOp->hasAttr(OWN_FRESH_RESULT_ATTR_NAME))
        {
            return -1;
        }

        if (isPlace(ref))
        {
            return borrowedParam(ref, depth + 1);
        }

        auto index = -1;
        auto varOp = ref.getDefiningOp<mlir_ts::VariableOp>();
        return varOp && isParameterSlot(varOp, index) ? index : -1;
    }

    if (auto varOp = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(def))
    {
        auto index = -1;
        return isParameterSlot(varOp, index) ? index : -1;
    }

    // a plain borrow of its arguments (a declared `@lends` may name several): all of one parameter
    if (def && isCall(def) && resultBorrows(def) >= 0)
    {
        auto args = callArgs(def);
        auto found = -1;
        for (auto index : resultBorrowsAll(def))
        {
            auto param = static_cast<size_t>(index) < args.size() ? borrowedParam(args[index], depth + 1) : -1;
            if (param < 0 || (found >= 0 && param != found))
            {
                return -1;
            }

            found = param;
        }

        return found;
    }

    // a tuple a union-of-tuples cast makes of the member the union holds (OWN_UNION_MEMBER_TUPLE_ATTR_NAME): what it
    // reads of the member, all of one parameter, beside values that hold no block (TSLANG 216)
    if (auto createTupleOp = mlir::dyn_cast_or_null<mlir_ts::CreateTupleOp>(def);
        createTupleOp && createTupleOp->hasAttr(OWN_UNION_MEMBER_TUPLE_ATTR_NAME))
    {
        auto found = -1;
        for (auto operand : createTupleOp->getOperands())
        {
            if (holdsNoBlock(operand))
            {
                continue;
            }

            auto index = borrowedParam(operand, depth + 1);
            if (index < 0 || (found >= 0 && index != found))
            {
                return -1;
            }

            found = index;
        }

        return found;
    }

    return -1;
}

// The places `value`, a borrow of parameter `param` (borrowedParam), is read through from the parameter down: each
// field (its position), field through an interface (OWN_INTERFACE_FIELD_POSITION) and element (-1), with its slot
// type, added to `places`. Merged values add each one's; a value that holds no block adds none. False where the way
// is not one of those: a handle's payload, a call's result that does not say its own places
// (OWN_RESULT_PLACES_ATTR_NAME), a union member's tuple - the result may then be anywhere under the parameter.
inline bool borrowedPlaces(mlir::Value value, int param, llvm::SmallVectorImpl<std::pair<int64_t, mlir::Type>> &places,
                           int depth = 0)
{
    if (depth > 32)
    {
        return false;
    }

    auto add = [&](std::pair<int64_t, mlir::Type> place) {
        if (!llvm::is_contained(places, place))
        {
            places.push_back(place);
        }
    };

    value = rootOf(value);
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value))
    {
        if (argument.getOwner()->isEntryBlock())
        {
            return static_cast<int>(argument.getArgNumber()) == param;
        }

        llvm::SmallVector<mlir::Value> merged;
        if (!mergedInto(argument, merged))
        {
            return false;
        }

        return llvm::all_of(merged, [&](mlir::Value passed) {
            return holdsNoBlock(passed) || borrowedPlaces(passed, param, places, depth + 1);
        });
    }

    if (auto object = boundThis(value))
    {
        return borrowedPlaces(object, param, places, depth + 1);
    }

    auto *def = value.getDefiningOp();
    if (auto castOp = mlir::dyn_cast_or_null<mlir_ts::CastOp>(def);
        castOp && (mlir::isa<mlir_ts::OpaqueType, mlir_ts::InterfaceType>(castOp.getIn().getType()) ||
                   (mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getIn().getType()) &&
                    mlir::isa<mlir_ts::InterfaceType>(castOp.getType()))))
    {
        return borrowedPlaces(castOp.getIn(), param, places, depth + 1);
    }

    if (auto extractOp = mlir::dyn_cast_or_null<mlir_ts::ExtractInterfaceThisOp>(def))
    {
        return borrowedPlaces(extractOp.getOperand(), param, places, depth + 1);
    }

    if (auto unboxOp = mlir::dyn_cast_or_null<mlir_ts::UnboxOp>(def))
    {
        return borrowedPlaces(unboxOp.getIn(), param, places, depth + 1);
    }

    if (auto unionValueOp = mlir::dyn_cast_or_null<mlir_ts::GetValueFromUnionOp>(def))
    {
        return borrowedPlaces(unionValueOp->getOperand(0), param, places, depth + 1);
    }

    if (auto place = placeBase(value))
    {
        switch (place.kind)
        {
        case PlaceKind::Field:
            add({value.getDefiningOp<mlir_ts::PropertyRefOp>().getPosition(), value.getType()});
            break;
        case PlaceKind::Element:
            add({-1, value.getType()});
            break;
        case PlaceKind::InterfaceField:
            add({OWN_INTERFACE_FIELD_POSITION, value.getType()});
            break;
        default:
            return false;
        }

        return borrowedPlaces(place.base, param, places, depth + 1);
    }

    if (auto loadOp = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(def))
    {
        auto ref = loadOp.getReference();
        if (isPlace(ref))
        {
            return borrowedPlaces(ref, param, places, depth + 1);
        }

        auto index = -1;
        auto varOp = ref.getDefiningOp<mlir_ts::VariableOp>();
        return varOp && isParameterSlot(varOp, index) && index == param;
    }

    if (auto varOp = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(def))
    {
        auto index = -1;
        return isParameterSlot(varOp, index) && index == param;
    }

    // a plain borrow of one argument that says its places: those, then the argument's
    if (def && isCall(def) && resultBorrows(def) >= 0 && !isRecordResult(def))
    {
        auto indices = resultBorrowsAll(def);
        auto calleePlaces = resultPlaces(def);
        auto args = callArgs(def);
        if (indices.size() != 1 || !calleePlaces || static_cast<size_t>(indices.front()) >= args.size())
        {
            return false;
        }

        for (auto &calleePlace : *calleePlaces)
        {
            add(calleePlace);
        }

        return borrowedPlaces(args[indices.front()], param, places, depth + 1);
    }

    return false;
}

// ---- Borrowing records (spec 32) ----
//
// An object literal boxed as an interface whose fields hold values it does not own - `this`, a
// parameter, a field read, an owning `let`'s value, a captured variable's - beside fresh values it
// owns. OwnershipSignaturePass classifies each box where it is made and marks it (and every interface
// made of it) with the fields it borrows (OWN_RECORD_BORROWED_FIELDS_ATTR_NAME): the box's release,
// through the interface's tag, frees the fields it owns and leaves the others to their owners.
// OwnershipInferencePass then bounds every use of the record by what each borrowed field is read from.

// Where a field of a record gets a value that holds a block, for the record's release and its bound.
enum class RecordFieldSource
{
    NoBlock,  // a number, null: nothing to own
    Fresh,    // made here (moves into the record, which owns it)
    Immortal, // an immortal global or string literal: nobody frees it
    Param,    // a parameter or `this`, seen through views: the caller's for the whole call
    Place,    // a read out of a field or an element, or a call's result that borrows an argument
    Slot,     // the value of an owning local, which keeps it
    Cell,     // a captured variable's value, read through its cell
    Unknown
};

inline RecordFieldSource recordFieldSource(mlir::Value value)
{
    if (holdsNoBlock(value))
    {
        return RecordFieldSource::NoBlock;
    }

    if (isImmortalGlobalRead(value))
    {
        return RecordFieldSource::Immortal;
    }

    auto root = rootOf(value);
    if (auto castOp = root.getDefiningOp<mlir_ts::CastOp>();
        castOp && mlir::isa<mlir_ts::StringType>(castOp.getType()) && castOp.getIn().getDefiningOp<mlir_ts::ConstantOp>())
    {
        return RecordFieldSource::Immortal;
    }

    // a field taken out of a call's unboxed borrowing record (spec 36, a @value that borrows its arguments): what that
    // record borrows (`{ start: mk(s, d).start }`, a @value given to an object type)
    if (auto extractOp = root.getDefiningOp<mlir_ts::ExtractPropertyOp>())
    {
        auto whole = extractOp.getObject();
        while (auto castOp = whole.getDefiningOp<mlir_ts::CastOp>())
        {
            whole = castOp.getIn();
        }

        if (auto *def = whole.getDefiningOp(); def && isCall(def) && isUnboxedRecordResult(def))
        {
            return RecordFieldSource::Place;
        }
    }

    if (isFresh(root))
    {
        return RecordFieldSource::Fresh;
    }

    if (auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>())
    {
        // (or a global's value, which an assignment of the global frees: `{ v: G }`, bounded by `G = ...` as an
        // unboxed record of it is)
        if (isPlace(loadOp.getReference()) || loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>())
        {
            return RecordFieldSource::Place;
        }

        if (isLoadedCell(loadOp.getReference()))
        {
            return RecordFieldSource::Cell;
        }
    }

    if (auto *def = root.getDefiningOp(); def && isCall(def) && resultBorrows(def) >= 0)
    {
        return RecordFieldSource::Place;
    }

    if (borrowedParam(root) >= 0)
    {
        return RecordFieldSource::Param;
    }

    if (slotLoadOf(value))
    {
        return RecordFieldSource::Slot;
    }

    return RecordFieldSource::Unknown;
}

// A copy an object literal's `.captured` box may borrow (specs 67, 68): a value with an owner of its
// own - a parameter, a local's read, a named value released here; not a cell (a captured `let`)
inline bool hasOwnerOfItsOwn(mlir::Value value)
{
    auto root = rootOf(value);
    if (mlir::isa<mlir::BlockArgument>(root) || root.getDefiningOp<mlir_ts::LoadOp>())
    {
        return true;
    }

    return isFresh(root) &&
           llvm::any_of(root.getUsers(), [](mlir::Operation *rootUser) { return mlir::isa<mlir_ts::ReleaseOp>(rootUser); });
}

// The box of the object literal built in `varOp`: its one read, copied into a block `ts.New` made
// (recordBoxOf). Null for anything else.
inline mlir_ts::NewOp recordBoxOfLocal(mlir_ts::VariableOp varOp)
{
    if (!varOp || !isConstantRecordLocal(varOp))
    {
        return {};
    }

    for (auto *user : varOp->getUsers())
    {
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
        if (!loadOp)
        {
            continue;
        }

        for (auto *readUser : loadOp->getUsers())
        {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(readUser);
            if (storeOp && storeOp.getValue() == loadOp.getResult())
            {
                if (auto boxOp = recordBoxOf(storeOp.getReference()); boxOp && boxOp.getResult() == storeOp.getReference())
                {
                    return boxOp;
                }
            }
        }
    }

    return {};
}

// The fields a borrowing record's box (or an interface made of it) leaves to their owners; empty for
// any other value.
inline llvm::ArrayRef<int32_t> recordBorrowedFields(mlir::Operation *op)
{
    if (auto attr = op ? op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME) : nullptr)
    {
        return attr.asArrayRef();
    }

    return {};
}

// The fields the unboxed borrowing record built in `varOp` borrows (OWN_RECORD_UNBOXED_FIELDS_ATTR_NAME);
// empty for any other local.
inline llvm::ArrayRef<int32_t> unboxedRecordFields(mlir_ts::VariableOp varOp)
{
    if (auto attr = varOp ? varOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_UNBOXED_FIELDS_ATTR_NAME) : nullptr)
    {
        return attr.asArrayRef();
    }

    return {};
}

// A store into a field of a borrowing record that the record borrows: it takes nothing.
inline bool isBorrowedRecordFieldStore(mlir::Operation *op)
{
    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
    auto propertyRefOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
    auto varOp = propertyRefOp ? propertyRefOp.getObjectRef().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    auto position = propertyRefOp ? static_cast<int32_t>(propertyRefOp.getPosition()) : -1;
    if (llvm::is_contained(unboxedRecordFields(varOp), position))
    {
        return true;
    }

    auto boxOp = varOp ? recordBoxOfLocal(varOp) : mlir_ts::NewOp();
    return boxOp && llvm::is_contained(recordBorrowedFields(boxOp), position);
}

// The tuple an object, a reference or a tuple value of this type stores its fields in; null for
// any other type. A method sees its object as `!ts.object<!ts.object_storage<@name>>`, whose
// fields are the tuple's.
inline mlir_ts::TupleType storageTupleOf(mlir::MLIRContext *context, mlir::Type type)
{
    if (auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(type))
    {
        type = objectType.getStorageType();
        if (auto storageType = mlir::dyn_cast<mlir_ts::ObjectStorageType>(type))
        {
            return mlir_ts::TupleType::get(context, storageType.getFields());
        }
    }
    else if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
    {
        type = refType.getElementType();
    }
    else if (auto valueRefType = mlir::dyn_cast<mlir_ts::ValueRefType>(type))
    {
        type = valueRefType.getElementType();
    }

    return mlir::dyn_cast<mlir_ts::TupleType>(asStorageTuple(type));
}

// (tuple type, field) -> the one function an object of that type holds in that field: every
// `ts.Constant` of the type's shape puts it there, nothing stores into the field, and nothing but
// a constant or a read makes a value of the type. A generator's state object holds its `next` so.
// Used by OwnershipSignaturePass (own) and OwnedReturnConsumptionPass (rc).
class FieldFunctions
{
    llvm::DenseMap<std::pair<mlir::Type, int64_t>, mlir::StringAttr> fieldFunctions;
    mlir::MLIRContext *context = nullptr;

  public:
    void collect(mlir::ModuleOp module)
    {
        context = module->getContext();
        fieldFunctions.clear();

        llvm::DenseSet<std::pair<mlir::Type, int64_t>> unknownFields;
        llvm::DenseSet<mlir::Type> unknownTuples;
        module.walk([&](mlir::Operation *op) {
            if (auto constantOp = mlir::dyn_cast<mlir_ts::ConstantOp>(op))
            {
                auto constTupleType = mlir::dyn_cast<mlir_ts::ConstTupleType>(constantOp.getType());
                auto values = mlir::dyn_cast<mlir::ArrayAttr>(constantOp.getValue());
                if (!constTupleType || !values)
                {
                    return;
                }

                mlir::Type tupleType = mlir_ts::TupleType::get(context, constTupleType.getFields());
                for (auto [index, value] : llvm::enumerate(values))
                {
                    auto symbol = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(value);
                    if (!symbol)
                    {
                        continue;
                    }

                    std::pair<mlir::Type, int64_t> key{tupleType, static_cast<int64_t>(index)};
                    auto [found, inserted] = fieldFunctions.try_emplace(key, symbol.getAttr());
                    if (!inserted && found->second != symbol.getAttr())
                    {
                        unknownFields.insert(key);
                    }
                }

                return;
            }

            // a field reference that is not only read: the field may be given anything
            if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(op))
            {
                auto tupleType = storageTupleOf(context, propertyRefOp->getOperand(0).getType());
                auto onlyRead = llvm::all_of(propertyRefOp->getUsers(),
                                             [](mlir::Operation *user) { return mlir::isa<mlir_ts::LoadOp>(user); });
                if (tupleType && !onlyRead)
                {
                    unknownFields.insert({tupleType, propertyRefOp.getPosition()});
                }

                return;
            }

            // a value of the type made any other way may hold anything in any field
            if (mlir::isa<mlir_ts::LoadOp>(op))
            {
                return;
            }

            for (auto result : op->getResults())
            {
                if (auto tupleType = mlir::dyn_cast<mlir_ts::TupleType>(result.getType()))
                {
                    unknownTuples.insert(tupleType);
                }
            }
        });

        for (auto &key : unknownFields)
        {
            fieldFunctions.erase(key);
        }

        llvm::SmallVector<std::pair<mlir::Type, int64_t>> dropped;
        for (auto &entry : fieldFunctions)
        {
            if (unknownTuples.contains(entry.first.first))
            {
                dropped.push_back(entry.first);
            }
        }

        for (auto &key : dropped)
        {
            fieldFunctions.erase(key);
        }
    }

    // `ts.Load(ts.PropertyRef(object, p))` of a field that only ever holds one function.
    mlir::StringAttr of(mlir::Operation *def) const
    {
        auto loadOp = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(def);
        auto propertyRefOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        auto tupleType = propertyRefOp ? storageTupleOf(context, propertyRefOp->getOperand(0).getType()) : mlir_ts::TupleType();
        if (!tupleType)
        {
            return {};
        }

        return fieldFunctions.lookup({tupleType, propertyRefOp.getPosition()});
    }
};

// TSLANG 228, borrowing objects (OwnershipInferencePass::classifyBorrowingObjects, and the signature pass for a
// parameter given to one: OwnershipSignaturePass::keeps).
// the object a field reference is made of, through the slot a method keeps its `this` in: the
// function's argument `index`, or null
inline bool isArgumentObject(mlir::Value object, mlir::BlockArgument argument)
{
    while (auto castOp = object.getDefiningOp<mlir_ts::CastOp>())
    {
        object = castOp.getIn();
    }

    if (object == argument)
    {
        return true;
    }

    auto loadOp = object.getDefiningOp<mlir_ts::LoadOp>();
    auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
    return varOp && varOp.getInitializer() == argument;
}

// The field the constructor `ctor` stores its parameter `index` in, and does nothing else with (rc's retain aside),
// or -1
inline int32_t borrowingConstructorField(mlir_ts::FuncOp ctor, unsigned index)
{
    if (!ctor || ctor.getBody().empty())
    {
        return -1;
    }

    auto &entry = ctor.getBody().front();
    if (index >= entry.getNumArguments() || entry.getNumArguments() == 0)
    {
        return -1;
    }

    auto thisArgument = entry.getArgument(0);
    auto param = entry.getArgument(index);
    int32_t field = -1;
    // each use of the parameter's value: rc's retain, or the store into one field of `this`
    auto storesOnly = [&](mlir::Value value) {
        for (auto *user : value.getUsers())
        {
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::DebugVariableOp>(user))
            {
                continue;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto propertyRefOp =
                storeOp && storeOp.getValue() == value ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                                       : mlir_ts::PropertyRefOp();
            if (!propertyRefOp || !isArgumentObject(propertyRefOp.getObjectRef(), thisArgument) ||
                (field >= 0 && field != static_cast<int32_t>(propertyRefOp.getPosition())))
            {
                return false;
            }

            field = propertyRefOp.getPosition();
        }

        return true;
    };

    for (auto *user : param.getUsers())
    {
        auto slot = mlir::dyn_cast<mlir_ts::VariableOp>(user);
        if (mlir::isa<mlir_ts::DebugVariableOp>(user))
        {
            continue;
        }

        if (!slot || slot.getInitializer() != param)
        {
            if (!storesOnly(param))
            {
                return -1;
            }

            continue;
        }

        for (auto *slotUser : slot->getUsers())
        {
            if (mlir::isa<mlir_ts::DebugVariableOp>(slotUser))
            {
                continue;
            }

            auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser);
            if (!loadOp || !storesOnly(loadOp.getResult()))
            {
                return -1;
            }
        }
    }

    return field;
}

// Is field `position` of a `classType` object written, released or given away (stored, returned, given to a callee
// that keeps it) anywhere in the module but in `ctor`'s store of its parameter?
inline bool fieldGivenAwayElsewhere(mlir::ModuleOp module, mlir_ts::ClassType classType, int32_t position, mlir_ts::FuncOp ctor)
{
    // what a read of the field may be given to that takes it: a store, a return, a callee that keeps it, rc's
    // retain for any of those
    std::function<bool(mlir::Value)> givenAway = [&](mlir::Value value) {
        for (auto &use : value.getUses())
        {
            auto *user = use.getOwner();
            if (mlir::isa<mlir_ts::CastOp>(user))
            {
                if (givenAway(user->getResult(0)))
                {
                    return true;
                }

                continue;
            }

            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReturnInternalOp, mlir_ts::ReturnValOp>(user))
            {
                return true;
            }

            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == value)
            {
                return true;
            }

            if (isCall(user) && llvm::any_of(ownedParams(user), [&](int32_t index) {
                    auto args = callArgs(user);
                    return static_cast<size_t>(index) < args.size() && args[index] == value;
                }))
            {
                return true;
            }
        }

        return false;
    };

    auto found = false;
    module.walk([&](mlir_ts::PropertyRefOp propertyRefOp) {
        if (found || static_cast<int32_t>(propertyRefOp.getPosition()) != position)
        {
            return;
        }

        auto objectType = propertyRefOp.getObjectRef().getType();
        if (objectType != classType)
        {
            return;
        }

        auto inCtor = propertyRefOp->getParentOfType<mlir_ts::FuncOp>() == ctor;
        for (auto *user : propertyRefOp->getUsers())
        {
            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
            {
                found = found || givenAway(loadOp.getResult());
                continue;
            }

            // the constructor's own store of its parameter, and the release of what was there before
            if (inCtor && mlir::isa<mlir_ts::StoreOp, mlir_ts::ReleaseSlotOp>(user))
            {
                continue;
            }

            found = true;
        }
    });

    return found;
}

// Does the object `value` stay in the function that made it - given only to calls that keep none of it and hand back
// nothing that owns a block, its fields read and written, held in locals no closure captures, released? What the
// signature pass can see before the inference decides (walkRecord); anything else is taken to keep it.
inline bool objectStaysHere(mlir::Value value, int depth = 0)
{
    if (depth > 8)
    {
        return false;
    }

    for (auto &use : value.getUses())
    {
        auto *user = use.getOwner();
        if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::ReleaseContentsOp, mlir_ts::DebugVariableOp,
                      mlir_ts::PropertyRefOp>(user))
        {
            continue;
        }

        if (mlir::isa<mlir_ts::CastOp>(user))
        {
            if (!objectStaysHere(user->getResult(0), depth + 1))
            {
                return false;
            }

            continue;
        }

        if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
            varOp && varOp.getInitializer() == value && !varOp.getCaptured().value_or(false))
        {
            for (auto *slotUser : varOp->getUsers())
            {
                if (mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::DebugVariableOp>(slotUser))
                {
                    continue;
                }

                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser);
                if (!loadOp || !objectStaysHere(loadOp.getResult(), depth + 1))
                {
                    return false;
                }
            }

            continue;
        }

        if (isCall(user))
        {
            auto args = callArgs(user);
            auto given = llvm::any_of(ownedParams(user), [&](int32_t index) {
                return static_cast<size_t>(index) < args.size() && args[index] == value;
            });
            auto returnsBlock = llvm::any_of(user->getResults(), [&](mlir::Value result) {
                return ownsHeap(user->getLoc(), result.getType());
            });
            if (given || returnsBlock || !llvm::is_contained(args, value))
            {
                return false;
            }

            continue;
        }

        return false;
    }

    return true;
}

// The field a borrowing object's constructor keeps the call's argument `used` in, when `call` is the constructor call
// of an object made here (`new C(b)`) that stays here (objectStaysHere), and nothing of the module writes or gives that
// field away (borrowingConstructorField, fieldGivenAwayElsewhere): its caller lends the argument, and the object
// borrows it (TSLANG 228). -1 for any other call or argument.
inline int32_t borrowingObjectArgumentField(mlir::Operation *call, mlir::Value used)
{
    auto callee = call->getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
    if (!callee || !callee.getValue().ends_with(".constructor"))
    {
        return -1;
    }

    auto args = callArgs(call);
    auto newOp = args.empty() ? mlir_ts::NewOp() : args.front().getDefiningOp<mlir_ts::NewOp>();
    auto classType = newOp ? mlir::dyn_cast<mlir_ts::ClassType>(newOp.getType()) : mlir_ts::ClassType();
    auto module = call->getParentOfType<mlir::ModuleOp>();
    if (!classType || !module || newOp->hasAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME))
    {
        return -1;
    }

    auto ctor = module.lookupSymbol<mlir_ts::FuncOp>(callee.getValue());
    for (unsigned index = 1; index < args.size(); index++)
    {
        if (args[index] != used)
        {
            continue;
        }

        auto field = borrowingConstructorField(ctor, index);
        if (field < 0 || fieldGivenAwayElsewhere(module, classType, field, ctor) || !objectStaysHere(newOp.getResult()))
        {
            return -1;
        }

        return field;
    }

    return -1;
}

} // namespace own_facts

#endif // MLIR_TYPESCRIPT_OWNERSHIPFACTS_H
