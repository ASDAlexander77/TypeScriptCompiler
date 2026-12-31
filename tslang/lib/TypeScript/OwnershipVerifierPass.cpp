#include "mlir/Pass/Pass.h"

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/TypeScriptFunctionPass.h"
#include "TypeScript/Passes.h"
#include "TypeScript/Defines.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "pass"

namespace mlir_ts = mlir::typescript;

namespace
{

// Checks the invariant ownership insertion is built on: a slot that takes a reference gives it
// back on every path out of the function, unwind paths included.
//
// This runs at the affine level, after TryOpLowering has turned scopes into blocks, because
// that is the first point where the unwind paths are ordinary CFG edges and can be walked like
// any other. It runs in every memory model, not just `-mm=rc`: ts.RetainSlot and ts.ReleaseSlot
// survive to here regardless and are only erased on the way to LLVM, so a collected build
// checks the same invariant a counted one does. That matters - most of the suite, and most of
// CI, is collected.
//
// It deliberately checks the direction that leaks rather than the direction that frees live
// memory. Step 5a's insertion is balanced by construction (retain at the declaration, release
// at every scope exit), so an unmatched release cannot currently be generated; what an
// extension to fields, elements, arguments or returns will get wrong first is a path out that
// nobody released on. The cheap structural half of the other direction is here too: a release
// naming a slot that is never retained.
class OwnershipVerifierPass : public mlir::PassWrapper<OwnershipVerifierPass, TypeScriptFunctionPass>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnershipVerifierPass)

    void runOnFunction() override
    {
        auto f = getFunction();

        // Every point at which a slot acquires a reference, paired with the operation to blame
        // if it is not given back. Two shapes reach this list, and keeping both in one list is
        // the point: a `ts.RetainSlot`, and a declaration that took ownership by consuming its
        // initializer's already-owned reference instead of retaining (§9.25). The second has no
        // retain operation at all, so treating "acquisition" as a synonym for `ts.RetainSlot`
        // would quietly stop checking exactly the locals whose release now matters most.
        llvm::SmallVector<std::pair<mlir::Value, mlir::Operation *>> acquisitions;
        llvm::DenseSet<mlir::Value> acquiredSlots;
        llvm::SmallVector<mlir_ts::ReleaseSlotOp> releases;
        f.walk([&](mlir::Operation *op) {
            if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
            {
                acquisitions.emplace_back(retainOp.getSlot(), retainOp.getOperation());
                acquiredSlots.insert(retainOp.getSlot());
            }
            else if (auto releaseOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                releases.push_back(releaseOp);
            }
            else if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(op))
            {
                if (varOp->hasAttr(OWNED_LOCAL_CONSUMED_ATTR_NAME))
                {
                    acquiredSlots.insert(varOp.getResult());
                    if (varOp.getInitializer())
                    {
                        acquisitions.emplace_back(varOp.getResult(), varOp.getOperation());
                    }
                    else
                    {
                        // Storage hoisted out in front of a TryOp or a SwitchOp: the declaration
                        // is the store that stayed behind, and the slot is null until it runs
                        // (VariableOpLowering) - a release has nothing to give back on a path
                        // that never reaches it. Blaming the hoisted slot itself reported a
                        // `break` written ahead of the declaration, in a case or a try body.
                        for (auto *user : varOp.getResult().getUsers())
                        {
                            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                            // (not the store that empties a caught value's slot after its release,
                            // CAUGHT_VALUE_ATTR_NAME: it acquires nothing)
                            if (storeOp && storeOp.getReference() == varOp.getResult() &&
                                !storeOp.getValue().getDefiningOp<mlir_ts::DefaultOp>())
                            {
                                acquisitions.emplace_back(varOp.getResult(), storeOp.getOperation());
                            }
                        }
                    }
                }
            }
        });

        if (acquisitions.empty() && releases.empty())
        {
            return;
        }

        for (auto releaseOp : releases)
        {
            if (!acquiredSlots.contains(releaseOp.getSlot()) && !isHandOver(releaseOp) && !isNeverStored(releaseOp.getSlot()))
            {
                releaseOp.emitError() << TSLANG_CODE(20865) << "ownership: this slot is released but never retained";
                signalPassFailure();
            }
        }

        for (auto [slot, acquireOp] : acquisitions)
        {
            verifyReleasedOnEveryPath(f, slot, acquireOp);
        }
    }

  private:
    // A slot hoisted out in front of a TryOp is null until its declaration stores into it, and one written after a `return`
    // never does (`return; using f = make();`): the release at the block's end has nothing to give back.
    static bool isNeverStored(mlir::Value slot)
    {
        auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>();
        return varOp && !varOp.getInitializer() && llvm::none_of(slot.getUsers(), [&](mlir::Operation *user) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            return storeOp && storeOp.getReference() == slot;
        });
    }

    // Is this release the giving-up half of an overwrite, rather than an unmatched release?
    //
    // An assignment into owning storage hands the count over: `ts.Retain` on the value coming
    // in, `ts.ReleaseSlot` on what the slot still holds, then the store. The two halves are not
    // expressed on the same thing - the retain names a value, the release names a slot - so the
    // slot never appears in a `ts.RetainSlot` and the plain "released but never retained" test
    // reports every field store in the suite. Recognising the store that follows is what tells
    // the two apart: a release about to be overwritten is a hand-over, and the reference it
    // gives up was taken by whoever stored the old value.
    static bool isHandOver(mlir_ts::ReleaseSlotOp releaseOp)
    {
        auto slot = releaseOp.getSlot();
        for (auto it = std::next(releaseOp->getIterator()); it != releaseOp->getBlock()->end(); ++it)
        {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(*it))
            {
                if (storeOp.getReference() == slot)
                {
                    return true;
                }
            }

            // another release of the same slot first means this one was not the overwrite's
            if (auto otherRelease = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(*it))
            {
                if (otherRelease.getSlot() == slot)
                {
                    return false;
                }
            }
        }

        return false;
    }

    // Does this operation give back what `slot` took? Either release does. A `ts.ReleaseCell`
    // gives up a captured variable's whole cell, and the value in the cell goes with it when
    // the last owner lets go - so a captured local's scope exit discharges its declaration
    // exactly as a `ts.ReleaseSlot` does, and reading only the latter would report every
    // captured local in the suite as a leak.
    static bool releasesSlot(mlir::Operation *op, mlir::Value slot)
    {
        if (auto releaseOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
        {
            return releaseOp.getSlot() == slot;
        }

        if (auto releaseCellOp = mlir::dyn_cast<mlir_ts::ReleaseCellOp>(op))
        {
            return releaseCellOp.getSlot() == slot;
        }

        return false;
    }

    // Whether this block gives the slot back - directly, or inside a region of one of its own
    // operations. Nested regions count as releasing rather than as opaque: reporting a leak
    // that the IR does pay, somewhere this walk does not follow, would be the one kind of
    // failure that makes a verifier get switched off.
    static bool blockReleases(mlir::Block *block, mlir::Value slot)
    {
        auto found = false;
        for (auto &op : *block)
        {
            op.walk([&](mlir::Operation *inner) {
                if (releasesSlot(inner, slot))
                {
                    found = true;
                }
            });

            if (found)
            {
                return true;
            }
        }

        return false;
    }

    // A terminator that leaves the function: ts.ReturnInternal, and the abrupt exits that carry
    // no successor of their own, such as a throw with nothing in this function to catch it.
    static bool blockExitsFunction(mlir::Block *block)
    {
        auto *terminator = block->getTerminator();
        return terminator != nullptr && terminator->getNumSuccessors() == 0;
    }

    void verifyReleasedOnEveryPath(mlir_ts::FuncOp f, mlir::Value slot, mlir::Operation *acquireOp)
    {
        auto *retainBlock = acquireOp->getBlock();
        auto *region = retainBlock->getParent();
        if (region == nullptr)
        {
            return;
        }

        // releasedFromStart[B]: every path from the start of B to a function exit passes a
        // release of this slot. A backward must-analysis, so it starts optimistic and is driven
        // down to a fixed point - which leaves a loop with no exit at all reading as satisfied,
        // correctly: it has no path to an exit to leak on.
        llvm::DenseMap<mlir::Block *, bool> releasedFromStart;
        llvm::DenseMap<mlir::Block *, bool> hasRelease;
        for (auto &block : *region)
        {
            hasRelease[&block] = blockReleases(&block, slot);
            releasedFromStart[&block] = true;
        }

        auto changed = true;
        while (changed)
        {
            changed = false;
            for (auto &block : *region)
            {
                auto released = true;
                if (hasRelease[&block])
                {
                    released = true;
                }
                else if (blockExitsFunction(&block))
                {
                    released = false;
                }
                else
                {
                    for (auto *successor : block.getSuccessors())
                    {
                        auto it = releasedFromStart.find(successor);
                        if (it != releasedFromStart.end() && !it->second)
                        {
                            released = false;
                            break;
                        }
                    }
                }

                if (releasedFromStart[&block] != released)
                {
                    releasedFromStart[&block] = released;
                    changed = true;
                }
            }
        }

        // The acquiring block is special: only what follows the acquisition in it counts, since
        // a release ahead of it belongs to some earlier trip round a loop.
        auto releasedAfterRetain = false;
        for (auto it = std::next(acquireOp->getIterator()); it != retainBlock->end(); ++it)
        {
            it->walk([&](mlir::Operation *inner) {
                if (releasesSlot(inner, slot))
                {
                    releasedAfterRetain = true;
                }
            });
        }

        if (releasedAfterRetain)
        {
            return;
        }

        if (blockExitsFunction(retainBlock))
        {
            reportLeak(acquireOp);
            return;
        }

        for (auto *successor : retainBlock->getSuccessors())
        {
            auto it = releasedFromStart.find(successor);
            if (it != releasedFromStart.end() && !it->second)
            {
                reportLeak(acquireOp);
                return;
            }
        }
    }

    void reportLeak(mlir::Operation *acquireOp)
    {
        acquireOp->emitError() << TSLANG_CODE(20866) << "ownership: this slot takes a reference that some path out of the "
                             "function never gives back";
        signalPassFailure();
    }
};

} // end anonymous namespace

#undef DEBUG_TYPE

/// Create pass.
std::unique_ptr<mlir::Pass> mlir_ts::createOwnershipVerifierPass()
{
    return std::make_unique<OwnershipVerifierPass>();
}
