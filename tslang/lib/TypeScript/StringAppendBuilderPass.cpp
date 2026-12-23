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
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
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

// The parts after `s` of an append to `slot`, when `value` is one, the load used only there. The shapes MLIRGen
// gives:
//   s += x, s = s + x               ts.ArithmeticBinary `+` (Load(slot), x)
//   s = s + a + b                   ts.StringConcat(Load(slot), a, b) - a chain of `+` is one concatenation
//   s = `${s}<${i}>`                ts.StringConcat("", Load(slot), "<", i, ">") - the template's empty head
// A concatenation on the stack is not one: its result cannot grow.
static bool appendedParts(mlir::Value value, mlir::Value slot, mlir_ts::LoadOp &load, llvm::SmallVector<mlir::Value> &parts)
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
    if (!load || load.getReference() != slot || !load->hasOneUse())
    {
        return false;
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

// A read of the slot that keeps nothing: its value goes only to a length, a comparison or a print, in its block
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
        auto keepsNothing = false;
        if (mlir::isa<mlir_ts::StringLengthOp, mlir_ts::StringCompareOp>(user))
        {
            keepsNothing = true;
        }
        else if (auto logical = mlir::dyn_cast<mlir_ts::LogicalBinaryOp>(user))
        {
            keepsNothing = mlir::isa<mlir_ts::StringType>(logical.getOperand1().getType()) &&
                           mlir::isa<mlir_ts::StringType>(logical.getOperand2().getType());
        }
        else if (mlir::isa<mlir_ts::PrintOp>(user))
        {
            keepsNothing = true;
        }

        if (!keepsNothing || !slotUntouchedBetween(load, user, slot))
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
    if (!appendedParts(value, slot, site.load, site.parts))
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

        return !usesSlot(op, slot);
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

class StringAppendBuilderPass
    : public mlir::PassWrapper<StringAppendBuilderPass, mlir::InterfacePass<mlir::FunctionOpInterface>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StringAppendBuilderPass)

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
            builder.create<mlir_ts::StringAppendResetOp>(loc, slot, lengthSlot, capacitySlot);
            return;
        }

        auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
        builder.create<mlir_ts::StoreOp>(loc, zero, capacitySlot);
    }

    void build(mlir_ts::VariableOp variable)
    {
        auto slot = variable.getReference();

        llvm::SmallVector<AppendSite> sites;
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
            auto append = builder.create<mlir_ts::StringAppendOp>(site.concat->getLoc(), slot, lengthSlot, capacitySlot, site.parts);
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

            site.concat->erase();
            site.load->erase();
        }
    }
};

} // namespace

std::unique_ptr<mlir::Pass> mlir_ts::createStringAppendBuilderPass()
{
    return std::make_unique<StringAppendBuilderPass>();
}
