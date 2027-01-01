// OwnershipInferencePass (see OwnershipInferencePass.h): a read of a mortal global, ended at the
// global's assignment, and the locals that hold it (spec 25).

#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

namespace own_inference
{

    std::optional<OwnershipInferencePass::BorrowHolder> OwnershipInferencePass::borrowHolderOf(mlir::Operation *user)
    {
        BorrowHolder holder;
        mlir::Value ref;
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
        {
            ref = storeOp.getReference();
            while (auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>())
            {
                holder.path.insert(holder.path.begin(), propertyRefOp.getPosition());
                ref = propertyRefOp.getObjectRef();
            }
        }
        else if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
        {
            ref = varOp.getResult();
        }

        auto varOp = ref ? ref.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!varOp || varOp.getCaptured().value_or(false) || isCellVariable(varOp.getResult()))
        {
            return std::nullopt;
        }

        holder.local = varOp;
        return holder;
    }

    llvm::SmallVector<mlir::Operation *, 4> OwnershipInferencePass::holderRenewals(BorrowHolder holder)
    {
        llvm::SmallVector<mlir::Operation *, 4> renewals;
        if (holder.local.getInitializer())
        {
            renewals.push_back(holder.local);
        }

        llvm::SmallVector<std::pair<mlir::Value, size_t>> refs{{holder.local.getResult(), 0}};
        while (!refs.empty())
        {
            auto [ref, depth] = refs.pop_back_val();
            for (auto *refUser : ref.getUsers())
            {
                if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(refUser))
                {
                    if (depth < holder.path.size() && propertyRefOp.getPosition() == holder.path[depth])
                    {
                        refs.push_back({propertyRefOp.getResult(), depth + 1});
                    }
                }
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(refUser); storeOp && storeOp.getReference() == ref)
                {
                    renewals.push_back(storeOp);
                }
            }
        }

        return renewals;
    }

    bool OwnershipInferencePass::pathsMeet(llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b)
    {
        auto common = std::min(a.size(), b.size());
        return a.take_front(common) == b.take_front(common);
    }

    bool OwnershipInferencePass::isGlobalRead(mlir_ts::LoadOp loadOp)
    {
        auto addressOfOp = loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>();
        auto result = loadOp.getResult();
        // a keeper is never given another array, only appended to (OWN_KEEPER_GLOBAL_ATTR_NAME)
        return addressOfOp && !addressOfOp->hasAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME) &&
               !addressOfOp->hasAttr(OWN_KEEPER_GLOBAL_ATTR_NAME) && ownsHeap(result) && !isHandle(result);
    }

    void OwnershipInferencePass::checkGlobalRead(mlir_ts::LoadOp read)
    {
        // each access of a global is a `ts.AddressOf` of its own
        auto global = read.getReference().getDefiningOp<mlir_ts::AddressOfOp>().getGlobalName();
        llvm::SmallVector<BorrowUse> uses;
        llvm::StringSet<> followed;
        // the locals that hold the read itself (`const n = G`), for a reference of their own
        llvm::SmallVector<mlir_ts::VariableOp> holderLets;
        mlir::Operation *keptAt = nullptr;
        // rc's temporary release of a call's result that borrows an argument goes with that result
        // (walkBorrowed's `keeping`); the owner checks decide it
        llvm::SmallVector<mlir::Operation *> bookkeeping;
        Keeping keeping{&bookkeeping, false};
        std::function<bool(mlir::Operation *, llvm::ArrayRef<mlir::Operation *>)> intoLocal;

        // the uses of what `holder` holds, made again at its renewals: those depend on the holder
        // alone, not on the way the walk reached it, so a holder is followed once. A value loaded
        // out of it is made again only by a path back through that load (the load itself is a use,
        // bounded by the renewals): a store into the path after the load gives the loaded value
        // nothing new.
        auto followHolder = [&](BorrowHolder holder) {
            std::string key;
            llvm::raw_string_ostream keyOut(key);
            keyOut << holder.local.getOperation();
            for (auto position : holder.path)
            {
                keyOut << "." << position;
            }

            if (!followed.insert(keyOut.str()).second)
            {
                return true;
            }

            if (holder.path.empty())
            {
                holderLets.push_back(holder.local);
            }

            auto localKills = holderRenewals(holder);
            llvm::SmallVector<std::pair<mlir::Value, llvm::SmallVector<int64_t, 2>>> refs{{holder.local.getResult(), {}}};
            while (!refs.empty())
            {
                auto [ref, path] = refs.pop_back_val();
                for (auto *refUser : ref.getUsers())
                {
                    if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(refUser))
                    {
                        auto fieldPath = path;
                        fieldPath.push_back(propertyRefOp.getPosition());
                        if (pathsMeet(fieldPath, holder.path))
                        {
                            refs.push_back({propertyRefOp.getResult(), fieldPath});
                        }

                        continue;
                    }

                    if (ref == holder.local.getResult() &&
                        mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp, mlir_ts::DebugVariableOp>(refUser))
                    {
                        continue;
                    }

                    uses.push_back({refUser, {localKills.begin(), localKills.end()}});
                    if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(refUser))
                    {
                        if (auto *kept = walkBorrowed(loadOp.getResult(), loadOp.getOperation(), uses, intoLocal, keeping))
                        {
                            keptAt = keptAt ? keptAt : kept;
                            return false;
                        }
                    }
                }
            }

            return true;
        };

        intoLocal = [&](mlir::Operation *user, llvm::ArrayRef<mlir::Operation *> kills) {
            // a tuple taken apart (`{ ...b }`, a destructuring): each field is the borrow again
            if (mlir::isa<mlir_ts::DeconstructTupleOp>(user))
            {
                for (auto result : user->getResults())
                {
                    if (!mayPointInto(result))
                    {
                        continue;
                    }

                    if (auto *kept = walkBorrowed(result, kills, uses, intoLocal, keeping))
                    {
                        keptAt = keptAt ? keptAt : kept;
                        return false;
                    }
                }

                return true;
            }

            auto holder = borrowHolderOf(user);
            // (a local counted by the repair holds a reference of its own, not the global's: countLetsUsedAfterCalls)
            if (holder && holder->path.empty() && fn.countedValues.contains(holder->local.getResult()))
            {
                return true;
            }

            return holder && followHolder(*holder);
        };

        auto *kept = walkBorrowed(read.getResult(), read.getOperation(), uses, intoLocal, keeping);

        // a value made from the borrow (a field of a tuple read out of a holder, `{ ...b }`) stored
        // into another local, or declaring one: that local holds the borrow too
        for (size_t index = 0; !kept && !keptAt && index < uses.size(); index++)
        {
            auto *op = uses[index].op;
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
            auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(op);
            auto value = storeOp ? storeOp.getValue() : varOp ? varOp.getInitializer() : mlir::Value();
            // (a store of a share of its own into a counted slot holds no borrow: noteMergedBorrow)
            if (!value || !mayPointInto(value) || isMergeShareUse(op, value))
            {
                continue;
            }

            if (auto holder = borrowHolderOf(op))
            {
                followHolder(*holder);
            }
        }

        if (kept || keptAt)
        {
            if (mlir::isa<mlir_ts::StringType>(read.getType()))
            {
                return;
            }

            // (a share of it for a merge or a `let` declared without a value, where the dry run fails: noteMergedBorrow)
            noteMergedBorrow(keptAt ? keptAt : kept);
            // a `let` given the read again (`let m = G; reset(); m = G`): counted with each value it is given, where the
            // dry run fails (countedGroup - USER RULING 11-27, TSLANG 221)
            if (dryRun)
            {
                auto *at = keptAt ? keptAt : kept;
                // (rc's retain for the store: the store's slot)
                if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(at))
                {
                    auto storeOp = storeAfterRetain(retainOp);
                    at = storeOp ? storeOp.getOperation() : at;
                }

                if (auto holder = borrowHolderOf(at); holder && holder->path.empty() && isOwningVariable(holder->local))
                {
                    fn.letsUsedAfterCalls.insert(holder->local.getOperation());
                }
            }

            // --own-fallback=count: the read given straight to a call that keeps it is the report's subject - the call is
            // given a count of its own, as rc's callee takes one (retainKeptCountedArguments), and the global keeps its own
            std::optional<SubjectScope> subject;
            if (!keptAt && kept && isCall(kept))
            {
                auto args = callArgs(kept);
                auto keeps = llvm::any_of(ownedParams(kept), [&](int index) {
                    return index >= 0 && static_cast<size_t>(index) < args.size() && rootOf(args[index]) == read.getResult();
                });
                if (keeps)
                {
                    subject.emplace(*this, read.getResult());
                }
            }

            if (reporting())
            {
                auto *at = keptAt ? keptAt : kept;
                at->emitError() << TSLANG_CODE(20821) << "the value read from '"
                    << global << "' is kept where its end at an assignment of '" << global
                    << "' cannot be checked; -mm=own cannot prove it outlives the global's value";
                signalPassFailure();
            }

            return;
        }

        auto assignedByCalls = !read.getReference().getDefiningOp()->hasAttr(OWN_NOT_ASSIGNED_BY_CALLS_ATTR_NAME);
        llvm::SmallVector<mlir::Operation *> ends;
        getFunction().walk([&](mlir::Operation *op) {
            mlir::Value slot;
            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                slot = releaseSlotOp.getSlot();
            }
            else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
            {
                slot = storeOp.getReference();
            }

            auto other = slot ? slot.getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp();
            if (other && other.getGlobalName() == global)
            {
                ends.push_back(op);
            }

            // a call that may give the global a new value (OwnershipSignaturePass, pinAssignedGlobals):
            // `const c = G; reset(); print(c.x)`
            // (not one no function gives another value, #2944, #2947)
            if (isCall(op) && assignedByCalls)
            {
                auto assigned = op->getAttrOfType<mlir::ArrayAttr>(OWN_ASSIGNS_GLOBALS_ATTR_NAME);
                if (op->hasAttr(OWN_ASSIGNS_ANY_GLOBAL_ATTR_NAME) ||
                    (assigned && llvm::any_of(assigned.getAsRange<mlir::StringAttr>(),
                                              [&](mlir::StringAttr name) { return name.getValue() == global; })))
                {
                    ends.push_back(op);
                }
            }
        });

        // --own-fallback=count: the read given straight to a call that may give the global a new value
        // (OWN_GLOBAL_ARGUMENT_LENT_ATTR_NAME, the signature pass's refusal): the dry run fails with that refusal, and
        // the repair counts the read across the call (countLetsUsedAfterCalls, countFoldedConstRead). The real run
        // skips a counted read; one left uncounted is refused at the end of the analysis (refuseGlobalArgumentsLent).
        if (dryRun)
        {
            for (auto *end : ends)
            {
                // (a method's object: `this` of the method bound to it, as the signature pass reads it - a virtual call's too)
                auto lent = [&](mlir::Value argument) { return rootOf(methodObjectOf(argument)) == read.getResult(); };
                if (!end->hasAttr(OWN_GLOBAL_ARGUMENT_LENT_ATTR_NAME) || !llvm::any_of(callArgs(end), lent))
                {
                    continue;
                }

                fn.letsUsedAfterCalls.insert(read.getOperation());
                // (an interface, or an object that may be missing, is counted too here: countFoldedConstRead, #1252)
                fn.globalMethodReads.insert(read.getOperation());
                if (reporting())
                {
                    end->emitError() << TSLANG_CODE(20822) << "a value read out of the global '"
                        << global << "' is lent to a call that may release or overwrite it; -mm=own cannot prove it outlives the call";
                    signalPassFailure();
                }

                return;
            }
        }

        for (auto *end : ends)
        {
            for (auto &use : uses)
            {
                if (use.op != end && reachableAfter(end, use.op, use.kills))
                {
                    // a `let` declared without a value given the borrow (`l = c`): a share of its own, where the dry run
                    // fails (noteMergedBorrow) - then the slot's uses are its own, not the global's
                    for (auto &other : uses)
                    {
                        if (mlir::isa<mlir_ts::StoreOp>(other.op))
                        {
                            noteMergedBorrow(other.op);
                        }
                    }

                    // a local holding the read, used after the global is given another value (`const n = G; G = mk();
                    // print(n.x)`): the local takes a reference of its own where the dry run fails (USER RULING 11-27,
                    // TSLANG 219/221, as PlaceReads' `outlives` asks for a place's read)
                    if (dryRun)
                    {
                        for (auto holderLet : holderLets)
                        {
                            fn.letsUsedAfterCalls.insert(holderLet.getOperation());
                            noteSilentCountEvent(holderLet.getOperation(), use.op, end);
                        }

                        if (holderLets.empty() && read->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME))
                        {
                            fn.letsUsedAfterCalls.insert(read.getOperation());
                            noteSilentCountEvent(read.getOperation(), use.op, end);
                        }
                    }

                    reportBorrowOutlives(use.op, end, ownerName(read.getResult()), global);
                    return;
                }
            }
        }
    }

} // namespace own_inference
