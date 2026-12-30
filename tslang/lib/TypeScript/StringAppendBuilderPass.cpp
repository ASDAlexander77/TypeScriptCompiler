// `s += x` in place for a local string (docs/superpowers/specs/2026-12-10-string-append-builder-design.md).
//
// A string is a bare NUL-terminated char*, so every `s += x` measured s, allocated the whole result, copied both
// parts and freed the old block: building a string a piece at a time was quadratic. Here a non-captured local
// string variable that is appended to gets a builder: two hidden index variables, the text's length and its
// buffer's size (0 while the buffer is not the builder's), and each append becomes one ts.StringAppend, which
// appends into spare room (TypeScript_StringAppendOp, StringAppendOpLowering).
//
// The builder writes only into a buffer it allocated and nothing else has seen: before every other use of the
// variable - a read given to a call, a store elsewhere, a capture, a return, another assignment - the capacity
// is set to 0, so the next append copies into a fresh buffer, and whoever took the old value keeps it. A reset
// goes before the use, not after: a use that throws cannot leave the capacity set on the way to a catch. In a loop
// that appends nothing to the variable one reset before the loop does for all its uses: one before each read, every
// time around, kept LLVM from seeing that the string there is the same one.
//
// It runs after ownership inference, which has settled the Retain/ReleaseSlot around an append, and before stack
// promotion, which could put a concatenation on the stack, where it could not grow. On every function: a
// `ts.Func`, and the `func.func` the async lowering outlines a continuation into.

#include "mlir/Analysis/CFGLoopInfo.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "scanner_enums.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "string-append-builder"

namespace mlir_ts = mlir::typescript;

namespace
{

// One `slot = Load(slot) + parts...` the builder takes over, with what goes with it.
struct AppendSite
{
    mlir_ts::StoreOp store;
    // the ts.ArithmeticBinary `+` or ts.StringConcat the store writes
    mlir::Operation *concat;
    mlir_ts::LoadOp load;
    llvm::SmallVector<mlir::Value> parts;
    // erased with the site: a Retain of the result and the ReleaseSlot of the old value before the store
    llvm::SmallVector<mlir::Operation *> companions;
    // the count that holds what was read while the part is computed, which may give the slot another text
    // (OwnedReturnConsumptionPass): the Retain after the load and the Release after the `+`. The text held once again is
    // what the append grows where it is.
    llvm::SmallVector<mlir::Operation *, 2> holds;
    // reads of the slot that are parts of this very `+` (`s += s`): kept, the append's operands
    llvm::SmallVector<mlir::Operation *> partLoads;
    bool releaseOld = false;
    bool retainNew = false;
};

// an empty string literal (a template's head when it starts with `${s}`): adds nothing
static bool isEmptyLiteral(mlir::Value value)
{
    if (auto cast = value.getDefiningOp<mlir_ts::CastOp>())
    {
        value = cast.getIn();
    }

    auto constant = value.getDefiningOp<mlir_ts::ConstantOp>();
    auto text = constant ? mlir::dyn_cast<mlir::StringAttr>(constant.getValue()) : mlir::StringAttr();
    return text && text.getValue().empty();
}

// a string's use that keeps nothing of it: a length, a comparison, a print, or whether it is empty (`if (s)`, #2708)
static bool keepsNothingOf(mlir::Operation *user)
{
    if (auto logical = mlir::dyn_cast<mlir_ts::LogicalBinaryOp>(user))
    {
        return mlir::isa<mlir_ts::StringType>(logical.getOperand1().getType()) &&
               mlir::isa<mlir_ts::StringType>(logical.getOperand2().getType());
    }

    if (auto cast = mlir::dyn_cast<mlir_ts::CastOp>(user))
    {
        return mlir::isa<mlir_ts::BooleanType>(cast.getType()) && mlir::isa<mlir_ts::StringType>(cast.getIn().getType());
    }

    return mlir::isa<mlir_ts::StringLengthOp, mlir_ts::StringCompareOp, mlir_ts::PrintOp>(user);
}

// The parts after `s` of an append to `slot`, when `value` is one, the load used only there. The shapes MLIRGen
// gives:
//   s += x, s = s + x               ts.ArithmeticBinary `+` (Load(slot), x)
//   s = s + a + b                   ts.StringConcat(Load(slot), a, b) - a chain of `+` is one concatenation
//   s = `${s}<${i}>`                ts.StringConcat("", Load(slot), "<", i, ">") - the template's empty head
// A concatenation on the stack is not one: its result cannot grow.
static bool appendedParts(mlir::Value value, mlir::Value slot, mlir_ts::LoadOp &load, llvm::SmallVector<mlir::Value> &parts,
                          llvm::SmallVector<mlir::Operation *, 2> &holds)
{
    auto *op = value.getDefiningOp();
    if (!op)
    {
        return false;
    }

    mlir::OperandRange operands = op->getOperands();
    if (auto binary = mlir::dyn_cast<mlir_ts::ArithmeticBinaryOp>(op))
    {
        if ((SyntaxKind)binary.getOpCode() != SyntaxKind::PlusToken ||
            !mlir::isa<mlir_ts::StringType>(binary.getOperand1().getType()) ||
            !mlir::isa<mlir_ts::StringType>(binary.getOperand2().getType()))
        {
            return false;
        }
    }
    else if (auto concat = mlir::dyn_cast<mlir_ts::StringConcatOp>(op))
    {
        if (concat.getAllocInStack().value_or(false) || concat.getOps().size() < 2)
        {
            return false;
        }
    }
    else
    {
        return false;
    }

    auto first = operands.begin();
    while (first != operands.end() && isEmptyLiteral(*first))
    {
        ++first;
    }

    if (first == operands.end())
    {
        return false;
    }

    load = (*first).getDefiningOp<mlir_ts::LoadOp>();
    if (!load || load.getReference() != slot)
    {
        return false;
    }

    // (looked at too, before the append: `s += (s ? "," : "") + x` reads it once)
    mlir::Operation *retain = nullptr;
    mlir::Operation *release = nullptr;
    for (auto *user : load->getUsers())
    {
        if (!retain && mlir::isa<mlir_ts::RetainOp>(user) && user == load->getNextNode() && user->getDiscardableAttrs().empty())
        {
            retain = user;
            continue;
        }

        // (after the part's own release, when it has one)
        if (!release && mlir::isa<mlir_ts::ReleaseOp>(user) && user->getDiscardableAttrs().empty())
        {
            auto *before = user->getPrevNode();
            while (before && before != op && mlir::isa<mlir_ts::ReleaseOp>(before))
            {
                before = before->getPrevNode();
            }

            if (before == op)
            {
                release = user;
                continue;
            }
        }

        if (user != op && (!keepsNothingOf(user) || user->getBlock() != load->getBlock() ||
                           (op->getBlock() == load->getBlock() && !user->isBeforeInBlock(op))))
        {
            return false;
        }
    }

    if (!retain != !release)
    {
        return false;
    }

    if (retain)
    {
        holds = {release, retain};
    }

    parts.assign(std::next(first), operands.end());
    if (parts.empty())
    {
        return false;
    }
    return true;
}

// true when no op strictly between `from` and `to` (one block) uses `slot`, nested regions included
static bool slotUntouchedBetween(mlir::Operation *from, mlir::Operation *to, mlir::Value slot)
{
    if (from->getBlock() != to->getBlock() || !from->isBeforeInBlock(to))
    {
        return false;
    }

    for (auto *op = from->getNextNode(); op && op != to; op = op->getNextNode())
    {
        auto usesSlot = op->walk([&](mlir::Operation *inner) {
                              return llvm::is_contained(inner->getOperands(), slot) ? mlir::WalkResult::interrupt()
                                                                                     : mlir::WalkResult::advance();
                          }).wasInterrupted();
        if (usesSlot)
        {
            return false;
        }
    }

    return true;
}

// A read of the slot that keeps nothing: its value goes only to a use as above, in its block
// and before the slot is used again - the buffer it reads is still where it was, and nothing holds it after. It
// needs no reset.
static bool isSafeRead(mlir::Operation *use, mlir::Value slot)
{
    auto load = mlir::dyn_cast<mlir_ts::LoadOp>(use);
    if (!load || load.getReference() != slot)
    {
        return false;
    }

    for (auto *user : load.getResult().getUsers())
    {
        if (!keepsNothingOf(user) || !slotUntouchedBetween(load, user, slot))
        {
            return false;
        }
    }

    return true;
}

// true when `op` or an op nested in it has `slot` as an operand
static bool usesSlot(mlir::Operation *op, mlir::Value slot)
{
    return op->walk([&](mlir::Operation *inner) {
                 return llvm::is_contained(inner->getOperands(), slot) ? mlir::WalkResult::interrupt()
                                                                        : mlir::WalkResult::advance();
             }).wasInterrupted();
}

static bool matchSite(mlir_ts::StoreOp store, mlir::Value slot, AppendSite &site)
{
    if (store.getReference() != slot)
    {
        return false;
    }

    auto value = store.getValue();
    if (!appendedParts(value, slot, site.load, site.parts, site.holds))
    {
        return false;
    }

    // the result goes into the slot and nowhere else (a Retain of it aside)
    for (auto *user : value.getUsers())
    {
        if (user == store.getOperation())
        {
            continue;
        }

        if (auto retain = mlir::dyn_cast<mlir_ts::RetainOp>(user))
        {
            // a retain -mm=own's --own-fallback=count kept counts owners in the header word: not the builder's
            if (retain->hasAttr(OWN_COUNTED_ATTR_NAME) || site.retainNew)
            {
                return false;
            }

            site.retainNew = true;
            site.companions.push_back(retain);
            continue;
        }

        return false;
    }

    if (auto release = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(store->getPrevNode()); release && release.getSlot() == slot)
    {
        site.companions.push_back(release);
        site.releaseOld = true;
    }

    site.store = store;
    site.concat = value.getDefiningOp();

    // The append reads the slot where the `+` was, and must read what the load read: the slot is not used on the
    // way from the load to the store (`s += (s += "a")` writes it), but by the release of the old value and by
    // reads that are parts of this `+` (`s += s`). The `+` and the store are in one block; the load may be in an
    // earlier one (`s += c ? a : b` branches between), the slot untouched on every path from it to the `+`.
    auto *block = store->getBlock();
    if (site.concat->getBlock() != block)
    {
        return false;
    }

    auto clean = [&](mlir::Operation *op) {
        if (llvm::is_contained(site.companions, op))
        {
            return true;
        }

        if (auto partLoad = mlir::dyn_cast<mlir_ts::LoadOp>(op);
            partLoad && partLoad != site.load && partLoad.getReference() == slot && !partLoad->use_empty() &&
            llvm::all_of(partLoad->getUsers(), [&](mlir::Operation *user) { return user == site.concat; }))
        {
            site.partLoads.push_back(op);
            return true;
        }

        // (`s += (s ? "," : "") + x`: a look at it before the append)
        return !usesSlot(op, slot) || isSafeRead(op, slot);
    };

    auto *loadBlock = site.load->getBlock();
    for (auto *op = site.load->getNextNode(); op && op != store.getOperation(); op = op->getNextNode())
    {
        if (!clean(op))
        {
            return false;
        }
    }

    if (loadBlock == block)
    {
        return true;
    }

    for (auto &op : *block)
    {
        if (&op == store.getOperation())
        {
            break;
        }

        if (!clean(&op))
        {
            return false;
        }
    }

    // the blocks on a path from the load's block to the `+`'s: none uses the slot, and none is reached from the
    // `+` again without the load (a loop around the `+` alone would append to what the load read once)
    llvm::SmallPtrSet<mlir::Block *, 8> seen;
    llvm::SmallVector<mlir::Block *> work(block->getPredecessors().begin(), block->getPredecessors().end());
    while (!work.empty())
    {
        auto *pred = work.pop_back_val();
        if (pred == block)
        {
            return false;
        }

        if (pred == loadBlock || !seen.insert(pred).second)
        {
            continue;
        }

        for (auto &op : *pred)
        {
            if (!clean(&op))
            {
                return false;
            }
        }

        if (pred->hasNoPredecessors())
        {
            // the entry block reached without passing the load: the load does not dominate the `+`
            return false;
        }

        work.append(pred->getPredecessors().begin(), pred->getPredecessors().end());
    }

    return true;
}

// ---- a field or a global (#2488) ----
//
// `o.name += x`, `K.log += x`, `out += x` (a global): the slot is not the function's own, so what may read or
// write it is not only its uses. Its builder is kept by the function all the same - the two hidden variables, and
// for a field a third, the slot the buffer is in - and the capacity goes back to 0 before every operation that is
// not known to leave the slot alone: a call, a read or a write through a reference that may be the slot, a store
// to the variable holding the object, anything not listed in `observes`. So the buffer is the builder's only from
// one append to the next with nothing of that kind between them: a loop that appends, or appends in a row. An
// append with a call in between copies, as before - but under rc and own, where the append grows a text that has
// one reference where it is (StringAppendOpLowering). There an append whose value runs a call (`o.text += f(x)`)
// is taken too: the slot is read before the call, so the append is made only when the slot still holds what was
// read, and the `+` as written otherwise.

// What an append site's slot is: a field of the object a local variable holds, or of an object that is a value of
// the function (a parameter, a `const` kept in no variable), or a global, or a variable the function captures
// (`a.forEach(x => { u += x; })`, #2665): its place is read from the closure, which is a value of the function.
struct SlotKey
{
    // a field: the variable or the object, the type the object is read as, the field's position
    mlir::Value variable;
    mlir::Value object;
    mlir::Type objectType;
    int32_t position = -1;
    // the field holds the place of a captured variable, which is the slot
    bool captured = false;
    // a global (a static field is one): its name
    mlir::Attribute global;

    bool isGlobal() const
    {
        return !!global;
    }

    bool operator==(const SlotKey &other) const
    {
        return variable == other.variable && object == other.object && objectType == other.objectType &&
               position == other.position && captured == other.captured && global == other.global;
    }
};

static bool isStringSlot(mlir::Value slot)
{
    auto refType = mlir::dyn_cast<mlir_ts::RefType>(slot.getType());
    return refType && mlir::isa<mlir_ts::StringType>(refType.getElementType());
}

static bool keyOf(mlir::Value slot, SlotKey &key)
{
    if (!isStringSlot(slot))
    {
        return false;
    }

    if (auto addressOf = slot.getDefiningOp<mlir_ts::AddressOfOp>())
    {
        if (addressOf.getOffset())
        {
            return false;
        }

        key.global = addressOf.getGlobalNameAttr();
        return true;
    }

    if (auto propertyRef = slot.getDefiningOp<mlir_ts::PropertyRefOp>())
    {
        auto load = propertyRef.getObjectRef().getDefiningOp<mlir_ts::LoadOp>();
        auto variable = load ? load.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (variable && !variable.getCaptured().value_or(false))
        {
            key.variable = variable.getReference();
        }
        else
        {
            // the value itself: another object each time the operation that gives it runs (`observes`)
            key.object = propertyRef.getObjectRef();
        }

        key.objectType = propertyRef.getObjectRef().getType();
        key.position = propertyRef.getPosition();
        return true;
    }

    // a captured variable's place, read from the closure the function is given
    if (auto load = slot.getDefiningOp<mlir_ts::LoadOp>())
    {
        auto propertyRef = load.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
        auto closure = propertyRef ? mlir::dyn_cast<mlir::BlockArgument>(propertyRef.getObjectRef()) : mlir::BlockArgument();
        if (!closure || !closure.getOwner()->isEntryBlock())
        {
            return false;
        }

        key.object = closure;
        key.objectType = closure.getType();
        key.position = propertyRef.getPosition();
        key.captured = true;
        return true;
    }

    return false;
}

// a number, a boolean, a character or a string: an operation on such values runs no code of the program's
static bool isPlain(mlir::Type type)
{
    if (auto literal = mlir::dyn_cast<mlir_ts::LiteralType>(type))
    {
        type = literal.getElementType();
    }

    // (`c ? "," : ""` is a union of two texts)
    if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
    {
        return llvm::all_of(unionType.getTypes(), [](mlir::Type member) { return isPlain(member); });
    }

    return type.isIntOrIndexOrFloat() ||
           mlir::isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::CharType, mlir_ts::StringType>(type);
}

enum class WhichSlot
{
    Other,
    Same,
    Maybe
};

// whether the slot `ref` names is `key`'s
static WhichSlot whichSlot(mlir::Value ref, const SlotKey &key)
{
    auto *def = ref.getDefiningOp();
    if (!def)
    {
        return WhichSlot::Maybe;
    }

    // a local variable, an element of an array
    if (mlir::isa<mlir_ts::VariableOp, mlir_ts::ParamOp, mlir_ts::ParamOptionalOp, mlir_ts::ElementRefOp>(def))
    {
        return WhichSlot::Other;
    }

    if (auto addressOf = mlir::dyn_cast<mlir_ts::AddressOfOp>(def))
    {
        if (!key.isGlobal() || addressOf.getGlobalNameAttr() != key.global)
        {
            return WhichSlot::Other;
        }

        return addressOf.getOffset() ? WhichSlot::Maybe : WhichSlot::Same;
    }

    // (a place read from memory: this very capture, or it may be any)
    if (mlir::isa<mlir_ts::LoadOp>(def))
    {
        SlotKey other;
        if (!key.captured || !keyOf(ref, other) || !other.captured || other.object != key.object)
        {
            return WhichSlot::Maybe;
        }

        // (a closure holds each variable once)
        return other == key ? WhichSlot::Same : WhichSlot::Other;
    }

    // a variable a closure holds the place of is in no object's field, but a generator's, whose locals are fields
    if (auto propertyRef = mlir::dyn_cast<mlir_ts::PropertyRefOp>(def))
    {
        // a field that holds no string is not a string's slot; a global is not a field
        if (!isStringSlot(ref) || key.isGlobal())
        {
            return WhichSlot::Other;
        }

        SlotKey other;
        if (keyOf(ref, other) && other == key)
        {
            return WhichSlot::Same;
        }

        // another field of an object read as the same type; a field at this position, or of an object read as
        // another type (a base class), may be this very one in an object another variable holds
        if (propertyRef.getObjectRef().getType() == key.objectType && propertyRef.getPosition() != key.position)
        {
            return WhichSlot::Other;
        }

        return WhichSlot::Maybe;
    }

    return WhichSlot::Maybe;
}

// `g = g + x`, `this.log = this.log + x`: the place is worked out twice, for the write and for the read, by two
// operations that were taken for two places (#2708). The read is made from the write's, which comes first.
static void readFromPlaceWritten(mlir_ts::StoreOp store, const SlotKey &key)
{
    auto slot = store.getReference();
    auto *concat = store.getValue().getDefiningOp();
    auto *place = slot.getDefiningOp();
    if (!place || !mlir::isa_and_nonnull<mlir_ts::ArithmeticBinaryOp, mlir_ts::StringConcatOp>(concat))
    {
        return;
    }

    auto operands = concat->getOperands();
    auto first = llvm::find_if_not(operands, isEmptyLiteral);
    auto load = first != operands.end() ? (*first).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
    SlotKey read;
    if (!load || load.getReference() == slot || !keyOf(load.getReference(), read) || !(read == key) ||
        load->getBlock() != place->getBlock() || !place->isBeforeInBlock(load))
    {
        return;
    }

    // the object is read from its variable twice: the variable is not given another one between
    if (key.variable)
    {
        auto *objectLoad = slot.getDefiningOp<mlir_ts::PropertyRefOp>().getObjectRef().getDefiningOp();
        if (objectLoad->getBlock() != load->getBlock())
        {
            return;
        }

        for (auto *between = objectLoad; between != load.getOperation(); between = between->getNextNode())
        {
            if (!mlir::isa<mlir_ts::LoadOp>(between) && usesSlot(between, key.variable))
            {
                return;
            }
        }
    }

    load.getReferenceMutable().assign(slot);
}

// ---- a module's variable between calls (#2722) ----
//
// `function add(x) { log += x; }` called in a loop: the builder of a function ends with it, and under gc nothing says
// that a text has one reference, so each call copied. A private string variable of the module that is only read and
// written by name has a mark (TextMarksPass): a hidden variable that holds the text itself while its buffer has been
// given to nobody. An append takes the mark (so of two threads only one has it), writes into the buffer when it is the
// variable's text, and gives the mark back where the function lets go of the builder (ts.StringAppendReset with a
// mark). A read that may keep the text clears it. The room of a marked buffer is a function of its text's length
// (StringAppendOpLowering), so nothing else is kept beside it.

//
// A text field of a class (#2732) has marks as well, where this module sees every use of the field: one table for the
// field, an object's mark in it by where the object is. Two objects may share one: each loses the other's, and copies.

// a class's field as FIELD_TEXT_MARKS_ATTR_NAME names it, empty for a place that is no such field
static std::string classFieldName(mlir::Type objectType, int32_t position)
{
    if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(objectType))
    {
        objectType = refType.getElementType();
    }

    if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(objectType))
    {
        objectType = classType.getStorageType();
    }

    auto storageType = mlir::dyn_cast<mlir_ts::ClassStorageType>(objectType);
    return storageType ? (storageType.getName().getValue() + "." + llvm::Twine(position)).str() : std::string();
}

static const auto FIELD_TEXT_MARKS = 16;

// the mark of the variable or the field `key` is, null for none
static mlir::FlatSymbolRefAttr markOf(mlir::Operation *function, const SlotKey &key)
{
    if (key.captured)
    {
        return {};
    }

    if (!key.isGlobal())
    {
        auto marks = function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::DictionaryAttr>(FIELD_TEXT_MARKS_ATTR_NAME);
        return marks ? marks.getAs<mlir::FlatSymbolRefAttr>(classFieldName(key.objectType, key.position)) : mlir::FlatSymbolRefAttr();
    }

    auto global = mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::GlobalOp>(function,
                                                                                mlir::cast<mlir::FlatSymbolRefAttr>(key.global));
    return global ? global->getAttrOfType<mlir::FlatSymbolRefAttr>(TEXT_MARK_ATTR_NAME) : mlir::FlatSymbolRefAttr();
}

// where the mark of `slot` is; null when it has none
static mlir::Value markAddress(mlir::OpBuilder &builder, mlir::Location loc, mlir::FlatSymbolRefAttr mark, const SlotKey &key, mlir::Value slot)
{
    if (!mark)
    {
        return {};
    }

    auto ptrType = mlir::LLVM::LLVMPointerType::get(builder.getContext());
    mlir::Value address = builder.create<mlir::LLVM::AddressOfOp>(loc, ptrType, mark);
    if (key.isGlobal())
    {
        return address;
    }

    auto intType = builder.getI64Type();
    auto constant = [&](int64_t value) -> mlir::Value {
        return builder.create<mlir::LLVM::ConstantOp>(loc, intType, builder.getI64IntegerAttr(value));
    };
    mlir::Value place = builder.create<mlir::LLVM::PtrToIntOp>(loc, intType, builder.create<mlir_ts::DialectCastOp>(loc, ptrType, slot));
    mlir::Value low = builder.create<mlir::LLVM::LShrOp>(loc, place, constant(4));
    mlir::Value high = builder.create<mlir::LLVM::LShrOp>(loc, place, constant(8));
    mlir::Value index = builder.create<mlir::LLVM::AndOp>(loc, builder.create<mlir::LLVM::XOrOp>(loc, low, high),
                                                          constant(FIELD_TEXT_MARKS - 1));
    return builder.create<mlir::LLVM::GEPOp>(loc, ptrType, ptrType, address, mlir::ValueRange{index});
}

static mlir::Value pointerOf(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value text)
{
    return builder.create<mlir_ts::DialectCastOp>(loc, mlir::LLVM::LLVMPointerType::get(builder.getContext()), text);
}

// the variables that have a mark, found before the builder's passes run on several functions at once
class TextMarksPass : public mlir::PassWrapper<TextMarksPass, mlir::OperationPass<mlir::ModuleOp>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TextMarksPass)

    explicit TextMarksPass(bool isClosed) : isClosed(isClosed)
    {
    }

    TextMarksPass(const TextMarksPass &other) : PassWrapper(other), isClosed(other.isClosed)
    {
    }

    // the module is a program's own: no other reads its variables and its classes
    bool isClosed;

    llvm::StringRef getArgument() const override
    {
        return "text-marks";
    }

    void getDependentDialects(mlir::DialectRegistry &registry) const override
    {
        registry.insert<mlir::LLVM::LLVMDialect>();
    }

    // a static field's place in its class's table, which is read by nothing (readsPlaces)
    static bool isInClassTable(mlir::Operation *op)
    {
        auto global = op->getParentOfType<mlir_ts::GlobalOp>();
        return mlir::isa<mlir_ts::SymbolRefOp>(op) && global && global.getSymName().ends_with("..vtbl");
    }

    // every use of the variable is a read or a write of it by name, in a function
    static bool isOnlyReadAndWritten(mlir_ts::GlobalOp global, mlir::ArrayRef<mlir_ts::AddressOfOp> places, bool &isAppended)
    {
        for (auto place : places)
        {
            auto function = place->getParentOfType<mlir::FunctionOpInterface>();
            if (place.getOffset() || !function || !isStringSlot(place.getReference()) ||
                !mlir::isa<mlir_ts::FuncOp, mlir::func::FuncOp>(function.getOperation()))
            {
                return false;
            }

            if (!isPlaceReadAndWritten(place.getReference(), isAppended))
            {
                return false;
            }
        }

        return true;
    }

    static bool isPlaceReadAndWritten(mlir::Value place, bool &isAppended)
    {
        for (auto *user : place.getUsers())
        {
            if (auto store = mlir::dyn_cast<mlir_ts::StoreOp>(user))
            {
                if (store.getValue() == place)
                {
                    return false;
                }

                auto *joined = store.getValue().getDefiningOp();
                isAppended |= mlir::isa_and_nonnull<mlir_ts::ArithmeticBinaryOp, mlir_ts::StringConcatOp>(joined);
            }
            else if (!mlir::isa<mlir_ts::LoadOp, mlir_ts::ReleaseSlotOp, mlir_ts::RetainSlotOp>(user))
            {
                return false;
            }
        }

        return true;
    }

    // a mark, or a field's table of them, null at the start
    static mlir::FlatSymbolRefAttr makeMark(mlir::OpBuilder &builder, mlir::Location loc, llvm::StringRef name, mlir::Type type)
    {
        auto mark = builder.create<mlir::LLVM::GlobalOp>(loc, type, /*isConstant=*/false, mlir::LLVM::Linkage::Internal,
                                                         (name + ".text_mark").str(), mlir::Attribute());
        mlir::OpBuilder::InsertionGuard guard(builder);
        builder.createBlock(&mark.getInitializerRegion());
        mlir::Value none = builder.create<mlir::LLVM::ZeroOp>(loc, type);
        builder.create<mlir::LLVM::ReturnOp>(loc, none);
        return mlir::FlatSymbolRefAttr::get(mark.getSymNameAttr());
    }

    // The text fields of the module's own classes that are appended to, each of whose uses is a read or a write by name: a
    // field an interface holds the place of, or `any` finds by its name, has another.
    void markFields(mlir::ModuleOp module)
    {
        struct Field
        {
            bool isAppended = false;
            bool isSeen = true;
        };
        llvm::MapVector<std::string, Field, llvm::StringMap<unsigned>> fields;
        // an object copied whole, or read as something else
        auto isCopied = false;
        auto isStorage = [](mlir::Type type) { return mlir::isa<mlir_ts::ClassStorageType>(type); };
        auto isObject = [&](mlir::Type type) {
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(type);
            return mlir::isa<mlir_ts::ClassType>(type) || (refType && isStorage(refType.getElementType()));
        };
        module.walk([&](mlir::Operation *op) {
            if (auto place = mlir::dyn_cast<mlir_ts::PropertyRefOp>(op))
            {
                auto name = isStringSlot(place) ? classFieldName(place.getObjectRef().getType(), place.getPosition()) : std::string();
                if (!name.empty())
                {
                    auto &field = fields[name];
                    auto function = place->getParentOfType<mlir::FunctionOpInterface>();
                    field.isSeen &= function && mlir::isa<mlir_ts::FuncOp, mlir::func::FuncOp>(function.getOperation()) &&
                                    isPlaceReadAndWritten(place, field.isAppended);
                }

                return;
            }

            isCopied |= llvm::any_of(op->getResultTypes(), isStorage) || llvm::any_of(op->getOperandTypes(), isStorage);
            if (mlir::isa<mlir_ts::LoadSaveOp, mlir_ts::CopyStructOp, mlir_ts::MemoryCopyOp, mlir_ts::MemoryMoveOp>(op))
            {
                isCopied |= llvm::any_of(op->getOperandTypes(), isObject);
            }

            if (mlir::isa<mlir_ts::CastOp, mlir_ts::DialectCastOp>(op) && isObject(op->getOperand(0).getType()))
            {
                auto refType = mlir::dyn_cast<mlir_ts::RefType>(op->getResult(0).getType());
                isCopied |= mlir::isa<mlir::LLVM::LLVMPointerType>(op->getResult(0).getType()) || (refType && !isObject(refType));
            }
        });
        if (isCopied)
        {
            return;
        }

        mlir::OpBuilder builder(module.getContext());
        builder.setInsertionPointToStart(module.getBody());
        auto type = mlir::LLVM::LLVMArrayType::get(mlir::LLVM::LLVMPointerType::get(module.getContext()), FIELD_TEXT_MARKS);
        llvm::SmallVector<mlir::NamedAttribute> marks;
        mlir::SymbolTable symbols(module);
        for (auto &[name, field] : fields)
        {
            if (!field.isAppended || !field.isSeen)
            {
                continue;
            }

            // (one of this module: another's is read there, and a generic's in each module that makes it)
            auto table = symbols.lookup<mlir_ts::GlobalOp>((llvm::StringRef(name).rsplit('.').first + "..vtbl").str());
            if (table && !table.getInitializerRegion().empty() && isOwnLinkage(table.getLinkage()))
            {
                marks.push_back(builder.getNamedAttr(name, makeMark(builder, table.getLoc(), name, type)));
            }
        }

        if (!marks.empty())
        {
            module->setAttr(FIELD_TEXT_MARKS_ATTR_NAME, builder.getDictionaryAttr(marks));
        }
    }

    static bool isOwnLinkage(mlir::LLVM::Linkage linkage)
    {
        return linkage == mlir::LLVM::Linkage::Private || linkage == mlir::LLVM::Linkage::Internal ||
               linkage == mlir::LLVM::Linkage::External;
    }

    // A place of a string that is neither a variable, a field nor an element by name: a static field of a class value
    // (`K.all`), read from the class's table, is one.
    static bool readsPlaces(mlir::ModuleOp module)
    {
        return module
            .walk([](mlir::Operation *op) {
                SlotKey key;
                auto isRead = mlir::isa<mlir_ts::LoadOp, mlir_ts::CastOp, mlir_ts::DialectCastOp, mlir_ts::ExtractPropertyOp>(op) &&
                              isStringSlot(op->getResult(0)) && !keyOf(op->getResult(0), key);
                return isRead ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
            })
            .wasInterrupted();
    }

    void runOnOperation() override
    {
        auto module = getOperation();
        auto isTableSeen = isClosed && !readsPlaces(module);
        if (isClosed)
        {
            markFields(module);
        }

        llvm::MapVector<mlir::Operation *, llvm::SmallVector<mlir_ts::AddressOfOp>> placesOf;
        for (auto global : module.getOps<mlir_ts::GlobalOp>())
        {
            auto linkage = global.getLinkage();
            if (mlir::isa<mlir_ts::StringType>(global.getType()) && !global.getConstant() &&
                (linkage == mlir::LLVM::Linkage::Private || linkage == mlir::LLVM::Linkage::Internal ||
                 // (exported: a program's own module is read by no other)
                 (isClosed && linkage == mlir::LLVM::Linkage::External && !global.getInitializerRegion().empty())))
            {
                placesOf[global];
            }
        }

        if (placesOf.empty())
        {
            return;
        }

        auto uses = mlir::SymbolTable::getSymbolUses(&module.getBodyRegion());
        if (!uses)
        {
            return;
        }

        mlir::SymbolTable symbols(module);
        for (auto &use : *uses)
        {
            auto *global = symbols.lookup(use.getSymbolRef().getRootReference());
            auto found = placesOf.find(global);
            if (found == placesOf.end())
            {
                continue;
            }

            if (auto place = mlir::dyn_cast<mlir_ts::AddressOfOp>(use.getUser()))
            {
                found->second.push_back(place);
            }
            else if (!isTableSeen || !isInClassTable(use.getUser()))
            {
                placesOf.erase(global);
            }
        }

        mlir::OpBuilder builder(module.getContext());
        for (auto &[op, places] : placesOf)
        {
            auto global = mlir::cast<mlir_ts::GlobalOp>(op);
            auto isAppended = false;
            if (!isOnlyReadAndWritten(global, places, isAppended) || !isAppended)
            {
                continue;
            }

            builder.setInsertionPointAfter(global);
            global->setAttr(TEXT_MARK_ATTR_NAME, makeMark(builder, global.getLoc(), global.getSymName(),
                                                          mlir::LLVM::LLVMPointerType::get(module.getContext())));
        }
    }
};

// A field's or a global's append site, with its key.
struct SlotSite
{
    SlotKey key;
    mlir::Value slot;
    AppendSite site;
    // something between the read and the `+` may see the slot
    bool checked = false;
};

class StringAppendBuilderPass
    : public mlir::PassWrapper<StringAppendBuilderPass, mlir::InterfacePass<mlir::FunctionOpInterface>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StringAppendBuilderPass)

    StringAppendBuilderPass(bool growsUnique = false) : growsUnique(growsUnique)
    {
    }

    StringAppendBuilderPass(const StringAppendBuilderPass &other) : PassWrapper(other), growsUnique(other.growsUnique)
    {
    }

    bool growsUnique;

    llvm::StringRef getArgument() const override
    {
        return "string-append-builder";
    }

    void runOnOperation() override
    {
        auto function = getOperation();
        if (function.isExternal())
        {
            return;
        }

        llvm::SmallVector<mlir_ts::VariableOp> variables;
        function->walk([&](mlir_ts::VariableOp variable) {
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(variable.getReference().getType());
            if (refType && mlir::isa<mlir_ts::StringType>(refType.getElementType()) && !variable.getCaptured().value_or(false))
            {
                variables.push_back(variable);
            }
        });

        for (auto variable : variables)
        {
            build(variable);
        }

        buildSlots(function);
    }

    // Whether `op` may read `key`'s slot and keep what it read, write the slot, or run code that does. Everything
    // does, but what is listed here.
    static bool observes(mlir::Operation *op, const SlotKey &key, const llvm::SmallPtrSetImpl<mlir::Operation *> &appends)
    {
        // the object made or read again: another one from here on
        if (key.object && key.object.getDefiningOp() == op)
        {
            return true;
        }

        if (auto load = mlir::dyn_cast<mlir_ts::LoadOp>(op))
        {
            switch (whichSlot(load.getReference(), key))
            {
            case WhichSlot::Other:
                return false;
            case WhichSlot::Maybe:
                return true;
            case WhichSlot::Same:
                break;
            }

            // a read that keeps nothing: its value goes to a length, a comparison or a print, in its block and
            // before the next append
            for (auto *user : load.getResult().getUsers())
            {
                if (!keepsNothingOf(user) || user->getBlock() != op->getBlock() || !op->isBeforeInBlock(user))
                {
                    return true;
                }

                for (auto *between = op->getNextNode(); between != user; between = between->getNextNode())
                {
                    if (appends.contains(between))
                    {
                        return true;
                    }
                }
            }

            return false;
        }

        mlir::Value written;
        if (auto store = mlir::dyn_cast<mlir_ts::StoreOp>(op))
        {
            written = store.getReference();
        }
        else if (auto releaseSlot = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
        {
            written = releaseSlot.getSlot();
        }
        else if (auto retainSlot = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
        {
            written = retainSlot.getSlot();
        }

        if (written)
        {
            // the variable given another object: its field is another slot from there on
            return written == key.variable || whichSlot(written, key) != WhichSlot::Other;
        }

        // a count of a string; of an object it may be the last one, and let go of what the object holds
        if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(op))
        {
            return !mlir::isa<mlir_ts::StringType>(op->getOperand(0).getType());
        }

        // (a mark cleared: clearMarks)
        if (mlir::isa<mlir::LLVM::ZeroOp, mlir::LLVM::AddressOfOp, mlir::LLVM::StoreOp>(op))
        {
            return false;
        }

        if (mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::AddressOfOp, mlir_ts::VariableOp,
                      mlir_ts::StringConcatOp, mlir_ts::StringLengthOp, mlir_ts::StringCompareOp, mlir_ts::CharToStringOp,
                      mlir_ts::LengthOfOp, mlir_ts::StringAppendOp, mlir_ts::StringAppendResetOp>(op) ||
            op->hasTrait<mlir::OpTrait::ConstantLike>())
        {
            return false;
        }

        if (mlir::isa<mlir_ts::CastOp, mlir_ts::DialectCastOp, mlir_ts::ArithmeticBinaryOp, mlir_ts::ArithmeticUnaryOp,
                      mlir_ts::LogicalBinaryOp, mlir_ts::IncDecOp, mlir_ts::PrintOp>(op))
        {
            auto plain = [](mlir::Type type) { return isPlain(type); };
            return !llvm::all_of(op->getOperandTypes(), plain) || !llvm::all_of(op->getResultTypes(), plain);
        }

        // the checks of a store into an array, and of a narrowed field: they read no string, and what they throw leaves the function
        if (auto call = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(op))
        {
            auto callee = call.getCallee();
            return !(callee == ".array_index_check" || callee == ARRAY_READ_CHECK_FUNC_NAME || callee == ".narrowed_check" ||
                     callee.starts_with(".array_grow"));
        }

        // a branch; a return is where the buffer is left to others
        if (op->hasTrait<mlir::OpTrait::IsTerminator>() && op->getNumSuccessors() > 0)
        {
            auto name = op->getName().getStringRef();
            return !(name == "cf.br" || name == "cf.cond_br");
        }

        return true;
    }

    // Before each read of a marked variable that may keep the text: its mark cleared, so no append writes into what
    // was read. The append sites' own reads keep nothing. Found before the builder changes anything, and cleared after:
    // the builder may give a mark back right before the read.
    struct MarkedRead
    {
        mlir_ts::LoadOp load;
        SlotKey key;
        mlir::FlatSymbolRefAttr mark;
    };

    void findMarkedReads(mlir::FunctionOpInterface function, llvm::ArrayRef<SlotSite> sites, llvm::SmallVectorImpl<MarkedRead> &reads)
    {
        if (growsUnique)
        {
            return;
        }

        llvm::SmallPtrSet<mlir::Operation *, 1> none;
        function->walk([&](mlir_ts::LoadOp load) {
            SlotKey key;
            if (!keyOf(load.getReference(), key))
            {
                return;
            }

            auto mark = markOf(function, key);
            if (!mark || (load->hasOneUse() && llvm::any_of(sites, [&](const SlotSite &found) { return found.site.load == load; })))
            {
                return;
            }

            // looked at, with nothing on the way that may append to it
            auto isLookedAt = llvm::all_of(load->getUsers(), [&](mlir::Operation *user) {
                if (!keepsNothingOf(user) || user->getBlock() != load->getBlock() || !load->isBeforeInBlock(user))
                {
                    return false;
                }

                for (auto *between = load->getNextNode(); between != user; between = between->getNextNode())
                {
                    if (observes(between, key, none))
                    {
                        return false;
                    }
                }

                return true;
            });
            if (!isLookedAt)
            {
                reads.push_back({load, key, mark});
            }
        });
    }

    static void clearMarks(mlir::OpBuilder &builder, llvm::ArrayRef<MarkedRead> reads)
    {
        for (auto &read : reads)
        {
            auto load = read.load;
            auto loc = load.getLoc();
            builder.setInsertionPoint(load);
            mlir::Value no = builder.create<mlir::LLVM::ZeroOp>(loc, mlir::LLVM::LLVMPointerType::get(builder.getContext()));
            builder.create<mlir::LLVM::StoreOp>(loc, no, markAddress(builder, loc, read.mark, read.key, load.getReference()));
        }
    }

    // What runs between an append's read and its store, where the read may be in an earlier block (`log += f(i)` in a
    // `try`: the call ends its block): the blocks on the way as well. matchSite has found that each way leads here.
    static llvm::SmallVector<mlir::Operation *> onTheWay(AppendSite &site)
    {
        llvm::SmallVector<mlir::Operation *> ops;
        auto *from = site.load->getBlock();
        auto *to = site.store->getBlock();
        for (auto *op = site.load->getNextNode(); op && op != site.store.getOperation(); op = op->getNextNode())
        {
            ops.push_back(op);
        }

        if (from == to)
        {
            return ops;
        }

        llvm::SmallPtrSet<mlir::Block *, 8> seen;
        llvm::SmallVector<mlir::Block *> work(to->getPredecessors().begin(), to->getPredecessors().end());
        while (!work.empty())
        {
            auto *block = work.pop_back_val();
            if (block == from || !seen.insert(block).second)
            {
                continue;
            }

            for (auto &op : *block)
            {
                ops.push_back(&op);
            }

            work.append(block->getPredecessors().begin(), block->getPredecessors().end());
        }

        for (auto &op : *to)
        {
            if (&op == site.store.getOperation())
            {
                break;
            }

            ops.push_back(&op);
        }

        return ops;
    }

    void buildSlots(mlir::FunctionOpInterface function)
    {
        auto &body = function.getFunctionBody();
        if (body.empty())
        {
            return;
        }

        // the sites, by slot: an append whose `+` and store are in one block of the function's own, with nothing between
        // the read and the store that may see the slot (`o.name += f()` appends to what was read before the call)
        llvm::SmallVector<SlotSite, 2> all;
        for (auto &block : body)
        {
            for (auto &op : block)
            {
                auto store = mlir::dyn_cast<mlir_ts::StoreOp>(&op);
                SlotSite found;
                if (!store || !keyOf(store.getReference(), found.key))
                {
                    continue;
                }

                found.slot = store.getReference();
                readFromPlaceWritten(store, found.key);
                if (!matchSite(store, found.slot, found.site) || !found.site.partLoads.empty())
                {
                    continue;
                }

                llvm::SmallPtrSet<mlir::Operation *, 1> none;
                auto seen = false;
                // the variable's object, read for this append: the variable is not given another one before the
                // append reads the field
                if (found.key.variable)
                {
                    auto *objectLoad = found.slot.getDefiningOp<mlir_ts::PropertyRefOp>().getObjectRef().getDefiningOp();
                    if (objectLoad->getBlock() != found.site.load->getBlock())
                    {
                        continue;
                    }

                    for (auto *between = objectLoad->getNextNode(); between != found.site.load.getOperation();
                         between = between->getNextNode())
                    {
                        seen |= llvm::is_contained(between->getOperands(), found.key.variable) &&
                                !mlir::isa<mlir_ts::LoadOp>(between);
                    }
                }

                auto afterConcat = false;
                for (auto *between : onTheWay(found.site))
                {
                    if (seen)
                    {
                        break;
                    }

                    if (between == found.site.concat)
                    {
                        afterConcat = true;
                        continue;
                    }

                    if (llvm::is_contained(found.site.companions, between) || !observes(between, found.key, none))
                    {
                        continue;
                    }

                    // Before the `+`, under rc and own: the append is made if the slot still holds what was read.
                    // Not where the variable is given another object, nor between the `+` and the store, which
                    // the append makes one.
                    auto writesVariable = found.key.variable && llvm::is_contained(between->getOperands(), found.key.variable);
                    if ((!growsUnique && !markOf(function, found.key)) || afterConcat || writesVariable)
                    {
                        seen = true;
                    }
                    else
                    {
                        found.checked = true;
                    }
                }

                if (!seen)
                {
                    all.push_back(std::move(found));
                }
            }
        }

        llvm::SmallVector<MarkedRead> reads;
        findMarkedReads(function, all, reads);
        buildSites(function, all);
        mlir::OpBuilder builder(function->getContext());
        clearMarks(builder, reads);
    }

    void buildSites(mlir::FunctionOpInterface function, llvm::SmallVectorImpl<SlotSite> &all)
    {
        if (all.empty())
        {
            return;
        }

        auto &body = function.getFunctionBody();

        llvm::SmallVector<SlotKey> keys;
        for (auto &found : all)
        {
            if (!llvm::is_contained(keys, found.key))
            {
                keys.push_back(found.key);
            }
        }

        auto *context = function->getContext();
        mlir::OpBuilder builder(context);
        auto indexType = builder.getIndexType();
        auto refIndexType = mlir_ts::RefType::get(indexType);

        struct Builder
        {
            mlir::Value lengthSlot;
            mlir::Value capacitySlot;
            // a field: where the buffer is, set at each append
            mlir::Value slotSlot;
            // the place whose address is the mark while a call of an append runs
            mlir::Value turn;
        };
        llvm::SmallVector<Builder> builders;

        // where the capacity goes back to 0, for every slot, found before anything is changed
        llvm::SmallVector<std::pair<size_t, mlir::Operation *>> resets;
        llvm::SmallVector<SlotKey> unused;
        for (auto [index, key] : llvm::enumerate(keys))
        {
            llvm::SmallPtrSet<mlir::Operation *, 8> appends;
            llvm::SmallPtrSet<mlir::Operation *, 32> taken;
            // the reads whose append comes after a call: the builder gives a mark back before them, and they take it away
            // from the call; and it shrinks its buffer before them, for that moves the text
            llvm::SmallPtrSet<mlir::Operation *, 4> held;
            auto mark = markOf(function, key);
            for (auto &found : all)
            {
                if (!(found.key == key))
                {
                    continue;
                }

                appends.insert(found.site.concat);
                taken.insert(found.site.store);
                taken.insert(found.site.load);
                for (auto *companion : found.site.companions)
                {
                    taken.insert(companion);
                }

                if (found.checked)
                {
                    held.insert(found.site.load);
                }
            }

            // whether an append may follow another with the buffer still the builder's
            auto isReused = false;
            // whether the buffer may be the builder's at the end of `block`, given whether it may be at its start;
            // with `places`, the operations before which it must stop being
            auto scan = [&](mlir::Block &block, bool active, llvm::SmallVectorImpl<mlir::Operation *> *places) {
                for (auto &op : block)
                {
                    if (appends.contains(&op))
                    {
                        isReused |= active;
                        active = true;
                    }
                    else if (active && (held.contains(&op) || (!taken.contains(&op) && observes(&op, key, appends))))
                    {
                        active = false;
                        if (places)
                        {
                            places->push_back(&op);
                        }
                    }
                }

                return active;
            };

            llvm::DenseMap<mlir::Block *, bool> activeAtEnd;
            auto activeAtStart = [&](mlir::Block &block) {
                return llvm::any_of(block.getPredecessors(), [&](mlir::Block *pred) { return activeAtEnd.lookup(pred); });
            };

            for (auto changed = true; changed;)
            {
                changed = false;
                for (auto &block : body)
                {
                    auto active = scan(block, activeAtStart(block), nullptr);
                    if (active && !activeAtEnd.lookup(&block))
                    {
                        activeAtEnd[&block] = true;
                        changed = true;
                    }
                }
            }

            llvm::SmallVector<mlir::Operation *> places;
            for (auto &block : body)
            {
                scan(block, activeAtStart(block), &places);
            }

            // An append that no other follows makes a text of the size it needs, as the `+` does: a builder gains nothing,
            // and what lets go of its spare room hides the text from the pass that sees it round the caller's loop
            // (CarriedTextPass, #2708). Under rc and own the append itself grows a text with one reference.
            if (!isReused && !growsUnique && !mark)
            {
                unused.push_back(key);
                continue;
            }

            for (auto *place : places)
            {
                resets.push_back({index, place});
            }
        }

        llvm::erase_if(all, [&](const SlotSite &found) { return llvm::is_contained(unused, found.key); });
        if (all.empty())
        {
            return;
        }

        // the hidden variables, at the function's start. With the place of the first append: its location is in the
        // function's own scope, where the function's is not for a generator's `next` (its scope is the generator's,
        // which LLVM's verifier refuses on an instruction of `next`: "!dbg attachment points at wrong subprogram").
        auto loc = all.front().slot.getLoc();
        builder.setInsertionPointToStart(&body.front());
        auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
        for (auto &key : keys)
        {
            Builder made;
            if (llvm::is_contained(unused, key))
            {
                builders.push_back(made);
                continue;
            }

            auto lengthSlot = builder.create<mlir_ts::VariableOp>(loc, refIndexType, zero, builder.getBoolAttr(false), builder.getIndexAttr(0));
            lengthSlot->setAttr("__string_append_length", builder.getUnitAttr());
            auto capacitySlot = builder.create<mlir_ts::VariableOp>(loc, refIndexType, zero, builder.getBoolAttr(false), builder.getIndexAttr(0));
            capacitySlot->setAttr("__string_append_capacity", builder.getUnitAttr());
            if (markOf(function, key) &&
                llvm::any_of(all, [&](const SlotSite &found) { return found.checked && found.key == key; }))
            {
                made.turn = builder.create<mlir_ts::VariableOp>(loc, refIndexType, zero, builder.getBoolAttr(false), builder.getIndexAttr(0));
            }

            made.lengthSlot = lengthSlot;
            made.capacitySlot = capacitySlot;
            if (!key.isGlobal())
            {
                auto slotType = mlir_ts::RefType::get(mlir_ts::StringType::get(context));
                made.slotSlot = builder.create<mlir_ts::VariableOp>(loc, mlir_ts::RefType::get(slotType), mlir::Value(),
                                                                    builder.getBoolAttr(false), builder.getIndexAttr(0));
            }

            builders.push_back(made);
        }

        // the resets: the buffer shrunk when it is mostly spare (ts.StringAppendReset reads the slot only then,
        // and then an append has set where it is)
        mlir::Operation *anyGlobalSlot = nullptr;
        for (auto &[index, place] : resets)
        {
            auto &key = keys[index];
            auto &made = builders[index];
            builder.setInsertionPoint(place);
            mlir::Value slot;
            if (key.isGlobal())
            {
                for (auto &found : all)
                {
                    if (found.key == key)
                    {
                        anyGlobalSlot = found.slot.getDefiningOp();
                        break;
                    }
                }

                slot = builder.clone(*anyGlobalSlot)->getResult(0);
            }
            else
            {
                slot = builder.create<mlir_ts::LoadOp>(place->getLoc(), mlir_ts::RefType::get(mlir_ts::StringType::get(context)),
                                                       made.slotSlot);
            }

            auto reset = builder.create<mlir_ts::StringAppendResetOp>(place->getLoc(), slot, made.lengthSlot, made.capacitySlot, mlir::Value());
            // (a read that keeps the text clears the mark, and a write lets go of the buffer)
            auto isHeld = llvm::any_of(all, [&](const SlotSite &found) { return found.checked && found.site.load == place; });
            if (auto mark = markOf(function, key); mark && (isHeld || !mlir::isa<mlir_ts::LoadOp, mlir_ts::StoreOp>(place) ||
                                                            whichSlot(place->getOperand(mlir::isa<mlir_ts::StoreOp>(place) ? 1 : 0), key) !=
                                                                WhichSlot::Same))
            {
                builder.setInsertionPoint(reset);
                reset.getMarkMutable().assign(markAddress(builder, place->getLoc(), mark, key, slot));
            }
        }

        for (auto &found : all)
        {
            auto mark = markOf(function, found.key);
            auto &made = builders[std::distance(keys.begin(), llvm::find(keys, found.key))];
            auto &site = found.site;
            if (found.checked)
            {
                // if (slot is what was read) append, else the `+` and the store as written; what was between
                // them (a part let go) after both
                auto siteLoc = site.concat->getLoc();
                auto *before = site.concat->getBlock();
                auto ptrType = mlir::LLVM::LLVMPointerType::get(context);
                // The mark, while the call runs, is the address of a place of this very activation: the call cannot append
                // into what was read, and a read of the call that keeps the text, or an append of its own, leaves another
                // one - also one that throws.
                mlir::Value wasMarked;
                if (mark)
                {
                    builder.setInsertionPointAfter(site.load);
                    auto address = markAddress(builder, siteLoc, mark, found.key, found.slot);
                    mlir::Value was = builder.create<mlir::LLVM::AtomicRMWOp>(siteLoc, mlir::LLVM::AtomicBinOp::xchg, address,
                                                                              pointerOf(builder, siteLoc, made.turn),
                                                                              mlir::LLVM::AtomicOrdering::acq_rel);
                    wasMarked = builder.create<mlir::LLVM::ICmpOp>(siteLoc, mlir::LLVM::ICmpPredicate::eq, was,
                                                                   pointerOf(builder, siteLoc, site.load.getResult()));
                }

                builder.setInsertionPoint(site.concat);
                builder.create<mlir_ts::StoreOp>(siteLoc, zero, made.capacitySlot);
                auto opaqueType = mlir_ts::OpaqueType::get(context);
                auto now = builder.create<mlir_ts::LoadOp>(siteLoc, site.load.getResult().getType(), found.slot);
                auto nowPtr = builder.create<mlir_ts::CastOp>(siteLoc, opaqueType, now);
                auto readPtr = builder.create<mlir_ts::CastOp>(siteLoc, opaqueType, site.load.getResult());
                auto same = builder.create<mlir_ts::LogicalBinaryOp>(
                    siteLoc, mlir_ts::BooleanType::get(context),
                    builder.getI32IntegerAttr((int)SyntaxKind::EqualsEqualsEqualsToken), nowPtr, readPtr);
                auto sameI1 = builder.create<mlir_ts::DialectCastOp>(siteLoc, builder.getI1Type(), same);

                auto *written = before->splitBlock(site.concat);
                auto *after = written->splitBlock(site.store->getNextNode());
                llvm::SmallVector<mlir::Operation *> between;
                for (auto *op = site.concat->getNextNode(); op != site.store.getOperation(); op = op->getNextNode())
                {
                    if (!llvm::is_contained(site.companions, op) && !llvm::is_contained(site.holds, op))
                    {
                        between.push_back(op);
                    }
                }

                for (auto *op : llvm::reverse(between))
                {
                    op->moveBefore(after, after->begin());
                }

                auto *appended = new mlir::Block();
                written->getParent()->getBlocks().insert(written->getIterator(), appended);
                builder.setInsertionPointToEnd(before);
                builder.create<mlir::cf::CondBranchOp>(siteLoc, sameI1, appended, written);
                builder.setInsertionPointToEnd(written);
                builder.create<mlir::cf::BranchOp>(siteLoc, after);

                builder.setInsertionPointToStart(appended);
                if (mark)
                {
                    auto address = markAddress(builder, siteLoc, mark, found.key, found.slot);
                    mlir::Value isNow = builder.create<mlir::LLVM::LoadOp>(siteLoc, ptrType, address);
                    mlir::Value isLeft = builder.create<mlir::LLVM::ICmpOp>(siteLoc, mlir::LLVM::ICmpPredicate::eq, isNow,
                                                                              pointerOf(builder, siteLoc, made.turn));
                    mlir::Value isMarked = builder.create<mlir::LLVM::AndOp>(siteLoc, isLeft, wasMarked);
                    mlir::Value no = builder.create<mlir::LLVM::ZeroOp>(siteLoc, ptrType);
                    builder.create<mlir::LLVM::StoreOp>(
                        siteLoc,
                        builder.create<mlir::LLVM::SelectOp>(siteLoc, isMarked, pointerOf(builder, siteLoc, site.load.getResult()), no),
                        address);
                }

                if (!site.holds.empty())
                {
                    builder.create<mlir_ts::ReleaseOp>(siteLoc, site.load.getResult());
                }

                if (made.slotSlot)
                {
                    builder.create<mlir_ts::StoreOp>(siteLoc, found.slot, made.slotSlot);
                }

                builder.create<mlir_ts::StringAppendOp>(siteLoc, found.slot, made.lengthSlot, made.capacitySlot, site.parts, markAddress(builder, siteLoc, mark, found.key, found.slot),
                                                                      site.releaseOld, site.retainNew);
                builder.create<mlir::cf::BranchOp>(siteLoc, after);
                continue;
            }

            builder.setInsertionPoint(site.concat);
            if (made.slotSlot)
            {
                builder.create<mlir_ts::StoreOp>(site.concat->getLoc(), found.slot, made.slotSlot);
            }

            auto append = builder.create<mlir_ts::StringAppendOp>(site.concat->getLoc(), found.slot, made.lengthSlot,
                                                                  made.capacitySlot, site.parts,
                                                                  markAddress(builder, site.concat->getLoc(), mark, found.key, found.slot),
                                                                  /*releaseOld=*/false, /*retainNew=*/false);
            if (site.releaseOld)
            {
                append.setReleaseOld(true);
            }

            if (site.retainNew)
            {
                append.setRetainNew(true);
            }

            site.store->erase();
            for (auto *companion : site.companions)
            {
                companion->erase();
            }

            for (auto *hold : site.holds)
            {
                hold->erase();
            }

            site.concat->erase();
            if (site.load->use_empty())
            {
                site.load->erase();
            }
        }
    }

    // The end of the block before the outermost loop around `use` that has no append in it, when there is one: the
    // capacity a reset there leaves at 0 stays 0 all through the loop. Null when the use is in no such loop, or the
    // loop is entered from more than one block.
    static mlir::Operation *beforeLoop(mlir::Operation *use, mlir_ts::VariableOp variable, llvm::ArrayRef<AppendSite> sites,
                                       mlir::DominanceInfo &dominance,
                                       llvm::DenseMap<mlir::Region *, std::unique_ptr<mlir::CFGLoopInfo>> &loopsOf)
    {
        mlir::Operation *place = nullptr;
        auto *variableRegion = variable->getParentRegion();
        for (auto *op = use; op; op = op->getParentOp())
        {
            auto *region = op->getParentRegion();
            if (!region || !variableRegion->isAncestor(region))
            {
                break;
            }

            if (region->hasOneBlock())
            {
                continue;
            }

            auto &loops = loopsOf[region];
            if (!loops)
            {
                loops = std::make_unique<mlir::CFGLoopInfo>(dominance.getDomTree(region));
            }

            for (auto *loop = loops->getLoopFor(op->getBlock()); loop; loop = loop->getParentLoop())
            {
                auto inLoop = [&](mlir::Operation *other) {
                    auto *block = region->findAncestorBlockInRegion(*other->getBlock());
                    return block && loop->contains(block);
                };
                if (inLoop(variable) || llvm::any_of(sites, [&](const AppendSite &site) { return inLoop(site.store); }))
                {
                    return place;
                }

                if (auto *before = loop->getLoopPredecessor())
                {
                    place = before->getTerminator();
                }
            }
        }

        return place;
    }

    // The capacity of `slot`'s builder back to 0, before `use`: the buffer may be seen by others from there on.
    // Before a read, which may keep it, the buffer is also shrunk when it is mostly spare (ts.StringAppendReset);
    // before a store or a release of the slot the old buffer is let go, and a plain 0 does.
    static void insertReset(mlir::OpBuilder &builder, mlir::Location loc, bool isRead, mlir::Value slot, mlir::Value lengthSlot,
                            mlir::Value capacitySlot)
    {
        if (isRead)
        {
            builder.create<mlir_ts::StringAppendResetOp>(loc, slot, lengthSlot, capacitySlot, mlir::Value());
            return;
        }

        auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
        builder.create<mlir_ts::StoreOp>(loc, zero, capacitySlot);
    }

    void build(mlir_ts::VariableOp variable)
    {
        auto slot = variable.getReference();

        llvm::SmallVector<AppendSite, 2> sites;
        for (auto *user : slot.getUsers())
        {
            if (auto store = mlir::dyn_cast<mlir_ts::StoreOp>(user))
            {
                AppendSite site;
                if (matchSite(store, slot, site))
                {
                    sites.push_back(std::move(site));
                }
            }
        }

        if (sites.empty())
        {
            return;
        }

        // what the sites are made of: every other use of the slot is a place where the buffer may be seen
        llvm::SmallPtrSet<mlir::Operation *, 16> taken;
        for (auto &site : sites)
        {
            taken.insert(site.store);
            taken.insert(site.load);
            for (auto *companion : site.companions)
            {
                taken.insert(companion);
            }

            for (auto *partLoad : site.partLoads)
            {
                taken.insert(partLoad);
            }
        }

        // a use other than a read, a store or a count of the slot (its reference given away) could write the
        // slot or read the buffer later than any reset: no builder for such a variable
        llvm::SmallVector<mlir::Operation *> resetBefore;
        for (auto *user : slot.getUsers())
        {
            if (taken.contains(user))
            {
                continue;
            }

            auto plain = mlir::isa<mlir_ts::LoadOp, mlir_ts::ReleaseSlotOp, mlir_ts::RetainSlotOp>(user) ||
                         (mlir::isa<mlir_ts::StoreOp>(user) && mlir::cast<mlir_ts::StoreOp>(user).getReference() == slot &&
                          mlir::cast<mlir_ts::StoreOp>(user).getValue() != slot);
            if (!plain)
            {
                return;
            }

            // the count the slot takes of its initial value, right after the variable: the capacity is 0 there
            auto initialCount = mlir::isa<mlir_ts::RetainSlotOp>(user) && user->getPrevNode() == variable.getOperation();
            if (!initialCount && !isSafeRead(user, slot))
            {
                resetBefore.push_back(user);
            }
        }

        // the variable's location without its debug local: the hidden variables are not debug locals named `s`
        auto loc = variable.getLoc();
        // (the debug info step makes a local of a variable whose location is a name in a scope)
        if (auto scoped = mlir::dyn_cast<mlir::FusedLocWith<mlir::LLVM::DIScopeAttr>>(loc))
        {
            if (auto named = mlir::dyn_cast<mlir::NameLoc>(scoped.getLocations().front()))
            {
                loc = named.getChildLoc();
            }
        }
        else if (auto named = mlir::dyn_cast<mlir::NameLoc>(loc))
        {
            loc = named.getChildLoc();
        }

        mlir::OpBuilder builder(variable->getContext());
        builder.setInsertionPointAfter(variable);
        auto indexType = builder.getIndexType();
        auto refIndexType = mlir_ts::RefType::get(indexType);
        auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
        auto lengthSlot = builder.create<mlir_ts::VariableOp>(loc, refIndexType, zero, builder.getBoolAttr(false), builder.getIndexAttr(0));
        lengthSlot->setAttr("__string_append_length", builder.getUnitAttr());
        auto capacitySlot = builder.create<mlir_ts::VariableOp>(loc, refIndexType, zero, builder.getBoolAttr(false), builder.getIndexAttr(0));
        capacitySlot->setAttr("__string_append_capacity", builder.getUnitAttr());

        // where each reset goes, and whether a read is among the uses it is for
        llvm::MapVector<mlir::Operation *, std::pair<mlir::Location, bool>> resets;
        mlir::DominanceInfo dominance;
        llvm::DenseMap<mlir::Region *, std::unique_ptr<mlir::CFGLoopInfo>> loopsOf;
        for (auto *use : resetBefore)
        {
            auto *place = beforeLoop(use, variable, sites, dominance, loopsOf);
            auto &reset = resets.insert({place ? place : use, {use->getLoc(), false}}).first->second;
            reset.second |= mlir::isa<mlir_ts::LoadOp>(use);
        }

        for (auto &[place, reset] : resets)
        {
            builder.setInsertionPoint(place);
            insertReset(builder, reset.first, reset.second, slot, lengthSlot, capacitySlot);
        }

        for (auto &site : sites)
        {
            // where the `+` read its parts: a part made for it may be let go before the store (rc's ts.Release
            // of a fresh `s[i]`)
            builder.setInsertionPoint(site.concat);
            auto append = builder.create<mlir_ts::StringAppendOp>(site.concat->getLoc(), slot, lengthSlot, capacitySlot, site.parts, mlir::Value(), /*releaseOld=*/false,
                                                                  /*retainNew=*/false);
            if (site.releaseOld)
            {
                append.setReleaseOld(true);
            }

            if (site.retainNew)
            {
                append.setRetainNew(true);
            }

            site.store->erase();
            for (auto *companion : site.companions)
            {
                companion->erase();
            }

            for (auto *hold : site.holds)
            {
                hold->erase();
            }

            site.concat->erase();
            if (site.load->use_empty())
            {
                site.load->erase();
            }
        }
    }
};

} // namespace

std::unique_ptr<mlir::Pass> mlir_ts::createTextMarksPass(bool isClosed)
{
    return std::make_unique<TextMarksPass>(isClosed);
}

std::unique_ptr<mlir::Pass> mlir_ts::createStringAppendBuilderPass(bool growsUnique)
{
    return std::make_unique<StringAppendBuilderPass>(growsUnique);
}
