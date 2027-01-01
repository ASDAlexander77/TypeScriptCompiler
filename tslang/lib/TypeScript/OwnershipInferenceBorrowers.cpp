// OwnershipInferencePass (see OwnershipInferencePass.h): locals that borrow - the borrower of a
// value, and every use of the borrow up to where the owner ends; a local lent to a call and
// given a new value before the call takes it.

#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

namespace own_inference
{
    // Does a path from `start` reach `target` (an op; null for a way out of the function) without running `avoid`?
    // Over the blocks of start's region: a path that runs into `avoid` stops there.
    static bool reachesWithout(mlir::Operation *start, mlir::Operation *target, mlir::Operation *avoid)
    {
        llvm::SmallPtrSet<mlir::Block *, 16> visited;
        llvm::SmallVector<mlir::Operation *> worklist;
        // (a call in a `try` is an invoke, its block's end: on from where it returns)
        if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(start))
        {
            visited.insert(invokeOp.getNormalDest());
            worklist.push_back(&invokeOp.getNormalDest()->front());
        }
        else
        {
            worklist.push_back(start->getNextNode());
        }
        while (!worklist.empty())
        {
            for (auto *op = worklist.pop_back_val(); op; op = op->getNextNode())
            {
                if (op == avoid)
                {
                    break;
                }

                if (op == target)
                {
                    return true;
                }

                if (mlir::isa<mlir_ts::ReturnOp, mlir_ts::ReturnValOp, mlir_ts::ReturnInternalOp>(op) || op->hasTrait<mlir::OpTrait::ReturnLike>())
                {
                    if (!target)
                    {
                        return true;
                    }

                    break;
                }

                if (!op->hasTrait<mlir::OpTrait::IsTerminator>())
                {
                    continue;
                }

                // (the normal ways only)
                auto successors = op->getSuccessors();
                if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op))
                {
                    successors = invokeOp->getSuccessors().take_front(1);
                    assert(successors.front() == invokeOp.getNormalDest());
                }

                for (auto *successor : successors)
                {
                    if (visited.insert(successor).second)
                    {
                        worklist.push_back(&successor->front());
                    }
                }
            }
        }

        return false;
    }

    // `read` and `call` run as a pair: each run of the read is followed by one run of the call, before the read runs
    // again or the function returns, and the call runs only so. A count taken right after the read and given back after
    // the call is balanced only then: a call in a loop the read is outside of gave it back on every turn (mm_fuzz 2230,
    // #1303), and a read the call does not always follow kept it.
    static bool runsAsPair(mlir::Operation *read, mlir::Operation *call)
    {
        if (read->getParentRegion() != call->getParentRegion())
        {
            return false;
        }

        return !reachesWithout(read, read, call) && !reachesWithout(read, nullptr, call) && !reachesWithout(call, call, read);
    }

    void OwnershipInferencePass::checkArgumentsAssigned()
    {
        getFunction().walk([&](mlir::Operation *call) {
            if (!isCall(call))
            {
                return mlir::WalkResult::advance();
            }

            for (auto argument : callArgs(call))
            {
                // a method's object: `this` of the method bound to it
                if (auto getThisOp = argument.getDefiningOp<mlir_ts::GetThisOp>())
                {
                    auto *boundOp = getThisOp->getOperand(0).getDefiningOp();
                    if (mlir::isa_and_nonnull<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(boundOp))
                    {
                        argument = boundOp->getOperand(0);
                    }
                }

                // (a number taken out of a `number | string` is a copy)
                if (!ownsHeap(argument))
                {
                    continue;
                }

                // what a view of it shows (`f(n, ...)` with `n` given as an interface): the value read
                for (auto depth = 0; depth < 8 && isView(argument.getDefiningOp()) && !argument.getDefiningOp<mlir_ts::CastOp>();
                     depth++)
                {
                    argument = argument.getDefiningOp()->getOperand(0);
                }

                auto *read = argument.getDefiningOp();
                auto local = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(slotOf(argument));
                if (!read || !local || !ownsHeap(argument) || isHandle(argument))
                {
                    continue;
                }

                auto assignedByClosure = closureAssigns(local);
                auto *write = findBetween(read, call, [&](mlir::Operation *op) {
                    // (the check of what was read runs no closure)
                    if (assignedByClosure && isCall(op) && calleeName(op) != ".narrowed_check")
                    {
                        return true;
                    }

                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
                    auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op);
                    return (storeOp && storeOp.getReference() == local.getResult()) ||
                           (releaseSlotOp && releaseSlotOp.getSlot() == local.getResult());
                });
                // ...or the call itself, when it may run a closure that gives a captured object a new value
                // (OWN_CAPTURED_CELL_POSITION): its callee's borrow of the argument would not see that
                auto places = callDropFields(call);
                if (!write && assignedByClosure && places && llvm::any_of(*places, [](auto &place) {
                        return place.first == OWN_CAPTURED_CELL_POSITION;
                    }))
                {
                    write = call;
                }

                if (!write)
                {
                    continue;
                }

                // --own-fallback=count: given its count right after the read (makeStringCopies), the value outlives the
                // new one: no report in the real run
                if (write != call && !dryRun && fn.countedReassignedArguments.contains({call, argument}))
                {
                    continue;
                }

                // (not a constructor's - its object keeps it, and the new value was lost - nor a call whose result may
                // hold it, a generator's state object: it is read after the call's release - nor a call that does not
                // run once for each run of the read, `const v = n.v` read before a loop that gives `n` new values and
                // calls `v.get()` (runsAsPair) - those stay errors)
                auto args = callArgs(call);
                auto constructs = !args.empty() && args.front().getDefiningOp<mlir_ts::NewOp>() && call->getNumResults() == 0;
                auto resultHolds = llvm::any_of(call->getResults(), [&](mlir::Value result) {
                    return ownsHeap(result);
                });
                auto counts = write != call && countsFallback && !resultHolds && !constructs && runsAsPair(read, call);
                if (counts && dryRun)
                {
                    fn.reassignedArguments.push_back({read, call, argument});
                }

                if (reporting() && write == call)
                {
                    auto name = varName(local);
                    auto callee = calleeName(call);
                    call->emitError() << TSLANG_CODE(20768) << "'" << name << "' is lent to '" << (callee.empty() ? "a function" : callee)
                                         << "', which may run a closure that gives '" << name
                                         << "' a new value; -mm=own cannot prove it outlives the call";
                    signalPassFailure();
                }
                else if (SubjectScope subject(*this, counts ? local.getResult() : mlir::Value()); reporting())
                {
                    // (--own-fallback=count: the `let` is the report's subject - counted, USER RULING 2026-12-09)
                    auto name = varName(local);
                    auto callee = calleeName(call);
                    auto diag = call->emitError() << TSLANG_CODE(20769) << "'"
                                << name << "' is lent to '" << (callee.empty() ? "a function" : callee)
                                << "', but is given a new value before the call takes it; -mm=own cannot prove "
                                   "it outlives the call";
                    diag.attachNote(write->getLoc()) << "'" << name << "' is given a new value here";
                    signalPassFailure();
                }

                // (the counting dry run goes on: each such call is recorded)
                if (write != call && dryRun && countsFallback)
                {
                    continue;
                }

                return mlir::WalkResult::interrupt();
            }

            return mlir::WalkResult::advance();
        });
    }

    bool OwnershipInferencePass::closureAssigns(mlir_ts::VariableOp local)
    {
        if (!local.getCaptured().value_or(false))
        {
            return false;
        }

        for (auto *user : local->getUsers())
        {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            // (the declaration's count of its value, and the function's own changes of the array it holds,
            // `bs.push(b)`, in place through the slot: no closure's assignment - before, any of them made every call
            // between a read of the local's element and the call it is lent to a closure's new value for it)
            if (mlir::isa<mlir_ts::LoadOp, mlir_ts::ReleaseSlotOp, mlir_ts::RetainSlotOp, mlir_ts::RetainCellOp,
                          mlir_ts::ReleaseCellOp, mlir_ts::DebugVariableOp, mlir_ts::ArrayPushOp, mlir_ts::ArrayPopOp, mlir_ts::ArrayUnshiftOp,
                          mlir_ts::ArrayShiftOp, mlir_ts::ArraySpliceOp, mlir_ts::SetLengthOfOp>(user) ||
                (storeOp && storeOp.getReference() == local.getResult()))
            {
                continue;
            }

            // the cell put into a closure's capture box
            auto propertyRefOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                         : mlir_ts::PropertyRefOp();
            auto boundOp = propertyRefOp ? closureOfBox(propertyRefOp.getObjectRef()) : mlir_ts::CreateBoundFunctionOp();
            if (!boundOp)
            {
                return true;
            }

            auto assigned = boundOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_ASSIGNS_CAPTURES_ATTR_NAME);
            if (assigned && llvm::is_contained(assigned.asArrayRef(), static_cast<int32_t>(propertyRefOp.getPosition())))
            {
                return true;
            }
        }

        return false;
    }

    mlir_ts::VariableOp OwnershipInferencePass::borrowerOf(mlir::Operation *acquisition, bool consumed)
    {
        mlir_ts::VariableOp varOp;
        // a local declared in a `try` is declared without a value (the cleanup releases it) and given
        // its value by a store right before rc's `ts.RetainSlot` (slotDeclarationStore): that store,
        // or that retain, declares it
        auto declaredByStore = false;
        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(acquisition))
        {
            varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
            declaredByStore = static_cast<bool>(slotDeclarationStore(acquisition));
        }
        else if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(acquisition))
        {
            // rc's reference for a `let` that takes the value over: `let ri = <I>raw` retains the
            // interface and declares `ri` consuming it
            varOp = consumingLetOf(retainOp.getReference());
            consumed = true;
        }
        else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(acquisition); storeOp && declarationRetainOf(storeOp))
        {
            varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            declaredByStore = true;
        }
        else
        {
            varOp = mlir::dyn_cast<mlir_ts::VariableOp>(acquisition);
        }

        if (!varOp || !(varOp.getInitializer() || declaredByStore) || !isOwningVariable(varOp) ||
            varOp.getCaptured().value_or(false))
        {
            return {};
        }

        if (varOp->hasAttr(OWNED_LOCAL_CONSUMED_ATTR_NAME))
        {
            return consumed ? varOp : mlir_ts::VariableOp();
        }

        auto retains = llvm::any_of(varOp.getResult().getUsers(),
                                    [](mlir::Operation *user) { return mlir::isa<mlir_ts::RetainSlotOp>(user); });
        return retains ? varOp : mlir_ts::VariableOp();
    }

    bool OwnershipInferencePass::borrowWith(mlir_ts::VariableOp borrower, mlir::Operation *acquisition, llvm::ArrayRef<mlir::Operation *> ends,
                    llvm::StringRef owner, llvm::SetVector<mlir::Operation *> &toErase, mlir::Operation *from)
    {
        if (!tryBorrow(borrower, ends, owner, toErase, from))
        {
            return false;
        }

        if (mlir::isa<mlir_ts::RetainOp>(acquisition))
        {
            toErase.insert(acquisition);
        }

        return true;
    }

    mlir_ts::VariableOp OwnershipInferencePass::consumingLetOf(mlir::Value value)
    {
        for (auto *user : value.getUsers())
        {
            auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
            if (varOp && varOp.getInitializer() == value && varOp->hasAttr(OWNED_LOCAL_CONSUMED_ATTR_NAME))
            {
                return varOp;
            }
        }

        return {};
    }

    llvm::SmallVector<mlir::Operation *> OwnershipInferencePass::slotEnds(mlir::Value slot)
    {
        llvm::SmallVector<mlir::Operation *> ends;
        // a slot that only borrows (a walking `let`) frees nothing where it is assigned or given back: what its
        // borrowers read lasts as long as what it borrows, which its own borrow checks with their uses
        // (collectBorrowerUses follows a borrowing local declared from it)
        if (auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>(); varOp && (run.localBorrowingLets.contains(varOp) || borrowsOnly(varOp)))
        {
            return ends;
        }

        for (auto *user : slot.getUsers())
        {
            if (mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::StoreOp>(user))
            {
                ends.push_back(user);
            }
        }

        return ends;
    }

    std::optional<llvm::SmallVector<mlir::Operation *>> OwnershipInferencePass::capturedCellEnds(mlir_ts::VariableOp cell)
    {
        if (!isCellVariable(cell.getResult()) || !isOwningVariable(cell) || closureAssigns(cell))
        {
            return std::nullopt;
        }

        llvm::SmallVector<mlir::Operation *> ends;
        for (auto *user : cell->getUsers())
        {
            if (mlir::isa<mlir_ts::LoadOp, mlir_ts::RetainSlotOp, mlir_ts::RetainCellOp, mlir_ts::DebugVariableOp,
                          mlir_ts::ArrayPushOp, mlir_ts::ArrayPopOp, mlir_ts::ArrayUnshiftOp, mlir_ts::ArrayShiftOp,
                          mlir_ts::ArraySpliceOp, mlir_ts::SetLengthOfOp>(user))
            {
                continue;
            }

            // the cell put into the box of a closure that does not escape: the box borrows it (classifyClosures)
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto propertyRefOp = storeOp && storeOp.getValue() == cell.getResult()
                                     ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                     : mlir_ts::PropertyRefOp();
            auto boundOp = propertyRefOp ? closureOfBox(propertyRefOp.getObjectRef()) : mlir_ts::CreateBoundFunctionOp();
            if (boundOp && boundOp->hasAttr(OWN_BORROWS_CAPTURES_ATTR_NAME))
            {
                continue;
            }

            ends.push_back(user);
        }

        return ends;
    }

    bool OwnershipInferencePass::movesOutOfCell(mlir::Operation *retain, mlir::Value value)
    {
        auto read = value.getDefiningOp<mlir_ts::LoadOp>();
        auto cell = read ? read.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!mlir::isa<mlir_ts::RetainOp>(retain) || !cell || !isCellVariable(cell.getResult()) || !isOwningVariable(cell) ||
            cell->hasAttr(OWN_LOOP_SHARED_BINDING_ATTR_NAME) || isHandle(value))
        {
            return false;
        }

        // the read goes into the function's result, and nowhere else
        auto returned = 0;
        for (auto *user : read->getUsers())
        {
            if (user == retain || mlir::isa<mlir_ts::DebugVariableOp>(user))
            {
                continue;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto slot = storeOp && storeOp.getValue() == value ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                              : mlir_ts::VariableOp();
            if (!slot || !isResultSlot(slot))
            {
                return false;
            }

            ++returned;
        }

        if (returned != 1)
        {
            return false;
        }

        // after the read, the cell is only given back - on paths through the read alone - and never read again (nor is
        // the read run again, in a loop)
        if (takerLoops(read, cell))
        {
            return false;
        }

        llvm::SmallVector<mlir::Operation *> releases;
        for (auto *user : cell->getUsers())
        {
            if (user == read.getOperation())
            {
                continue;
            }

            if (!reachableAfter(read, user, cell.getOperation()))
            {
                // before it, the cell is read, assigned, counted, changed in place as an array, or put in a closure's box
                // (below) - nothing else, which could keep it
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if (!storeOp && !mlir::isa<mlir_ts::LoadOp, mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp, mlir_ts::RetainCellOp,
                                           mlir_ts::ReleaseCellOp, mlir_ts::DebugVariableOp, mlir_ts::ArrayPushOp,
                                           mlir_ts::ArrayPopOp, mlir_ts::ArrayUnshiftOp, mlir_ts::ArrayShiftOp,
                                           mlir_ts::ArraySpliceOp, mlir_ts::SetLengthOfOp>(user))
                {
                    return false;
                }

                continue;
            }

            if (!mlir::isa<mlir_ts::ReleaseCellOp>(user) || !dominance->properlyDominates(read.getOperation(), user))
            {
                return false;
            }

            releases.push_back(user);
        }

        // the cell put in a box: only that of a closure that does not escape, which nothing may run after the read
        for (auto *user : cell->getUsers())
        {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (!storeOp || storeOp.getValue() != cell.getResult())
            {
                continue;
            }

            auto closure = llvm::find_if(run.closures, [&](auto &candidate) {
                return llvm::any_of(candidate->fills, [&](auto &fill) { return fill.second == storeOp; });
            });
            if (closure == run.closures.end() || (*closure)->escape)
            {
                return false;
            }

            auto runsAfter = [&](mlir::Operation *use) { return reachableAfter(read, use, cell.getOperation()); };
            if (llvm::any_of((*closure)->uses, runsAfter) || llvm::any_of((*closure)->boxUses, runsAfter))
            {
                return false;
            }
        }

        for (auto *release : releases)
        {
            setAttrTracked(release, OWN_CELL_BORROWS_ATTR_NAME);
        }

        return true;
    }

    bool OwnershipInferencePass::tryBorrow(mlir_ts::VariableOp borrower, llvm::ArrayRef<mlir::Operation *> ends, llvm::StringRef owner,
                   llvm::SetVector<mlir::Operation *> &toErase, mlir::Operation *from)
    {
        auto name = varName(borrower);
        llvm::SmallVector<BorrowUse> uses;
        llvm::SmallVector<mlir::Operation *> bookkeeping;
        mlir::Operation *declaration = declarationOf(borrower);
        if (auto *kept = collectBorrowerUses(borrower, declaration, uses, bookkeeping, from))
        {
            if (isAssignmentOf(kept, borrower))
            {
                reportBorrowerAssigned(kept, name, owner);
            }
            else
            {
                reportBorrowEscapes(kept, name, owner);
            }

            return false;
        }

        for (auto *end : ends)
        {
            for (auto &use : uses)
            {
                if (reachableAfter(end, use.op, use.kills))
                {
                    // --own-fallback=count: the borrower is the report's subject - not a borrow, it keeps rc's ops (its
                    // retain and its releases), counted (USER RULING 2026-12-09)
                    SubjectScope subject(*this, borrower.getResult());
                    reportBorrowOutlives(use.op, end, name, owner);
                    return false;
                }
            }
        }

        toErase.insert(bookkeeping.begin(), bookkeeping.end());
        return true;
    }

    bool OwnershipInferencePass::letBorrows(mlir::Value value)
    {
        // a read of a place or of a parameter - or of a split `let`'s holder (TSLANG 66)
        auto root = rootOf(value);

        // ...or a pattern's default over one (`let { p = mk(1) } = r`), lowered to the merge of its two arms: the
        // optional's value (a place read) and the read of the pattern-default slot (MLIRGenImpl::optionalValueOrDefault)
        // (any other merge is decided below, as before)
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(root); argument && mergeOfPatternDefault(argument, 0))
        {
            return true;
        }

        auto rootLoad = root.getDefiningOp<mlir_ts::LoadOp>();
        auto slot = rootLoad ? rootLoad.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        int index = -1;
        return placeReadOf(root) || (slot && (isParameterSlot(slot, index) || slot->hasAttr(OWN_LET_HOLDER_ATTR_NAME)));
    }

    // A merge (a block argument) of a pattern's default and what it defaults (`let { p = mk(1) } = r`): each
    // incoming value a borrow (letBorrows, through `ts.Value` of an optional) or the read of a pattern-default slot,
    // and at least one such read.
    bool OwnershipInferencePass::mergeOfPatternDefault(mlir::BlockArgument argument, unsigned depth)
    {
        auto *block = argument.getOwner();
        if (block->isEntryBlock() || block->hasNoPredecessors() || depth > 4)
        {
            return false;
        }

        auto slotRead = false;
        for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
        {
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

            auto value = rootOf(incoming);
            if (auto valueOp = value.getDefiningOp<mlir_ts::ValueOp>())
            {
                value = rootOf(valueOp->getOperand(0));
            }

            auto load = value.getDefiningOp<mlir_ts::LoadOp>();
            auto slot = load ? load.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (slot && slot->hasAttr(PATTERN_DEFAULT_SLOT_ATTR_NAME))
            {
                slotRead = true;
                continue;
            }

            if (auto nested = mlir::dyn_cast<mlir::BlockArgument>(value))
            {
                if (!mergeOfPatternDefault(nested, depth + 1))
                {
                    return false;
                }

                slotRead = true;
                continue;
            }

            if (!letBorrows(value))
            {
                return false;
            }
        }

        return slotRead;
    }

    bool OwnershipInferencePass::borrowsOnly(mlir_ts::VariableOp varOp)
    {
        // `let layout = this.computeLayout; if (fp16) layout = this.computeLayoutFP16;` (TSLANG 56):
        // an owning `let` given only reads of places and parameters, each a borrow of its own
        // ...or reads of other owning locals (`let b = q; ... b = r`): classifyLocalBorrowingLets
        auto localReads = run.localBorrowingLets.contains(varOp);
        auto borrowed = [&](mlir::Value value) { return letBorrows(value) || (localReads && readsOwningLocals(value, varOp)); };

        auto declared = declaredValueOf(varOp);
        if (!declared || !isOwningVariable(varOp) || varOp.getCaptured().value_or(false) || !borrowed(declared))
        {
            return false;
        }

        auto assigned = false;
        for (auto *user : varOp.getResult().getUsers())
        {
            if (isAssignmentOf(user, varOp))
            {
                if (!borrowed(mlir::cast<mlir_ts::StoreOp>(user).getValue()))
                {
                    return false;
                }

                assigned = true;
            }
        }

        return assigned;
    }

    mlir_ts::VariableOp OwnershipInferencePass::borrowingAssignmentOf(mlir::Operation *user, mlir::Value value)
    {
        // the assignment itself
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == value)
        {
            auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            return varOp && borrowsOnly(varOp) ? varOp : mlir_ts::VariableOp();
        }

        // rc's reference for it, right before it
        if (mlir::isa<mlir_ts::RetainOp>(user) && user->getOperand(0) == value)
        {
            for (auto *next = user->getNextNode(); next; next = next->getNextNode())
            {
                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(next); storeOp && storeOp.getValue() == value)
                {
                    auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                    return varOp && borrowsOnly(varOp) ? varOp : mlir_ts::VariableOp();
                }

                if (!mlir::isa<mlir_ts::ReleaseSlotOp>(next))
                {
                    break;
                }
            }
        }

        return {};
    }

    mlir_ts::VariableOp OwnershipInferencePass::owningLocalReadOf(mlir::Value value)
    {
        auto root = rootOf(value);
        auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
        auto slot = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto index = -1;
        if (!slot || !isOwningVariable(slot) || slot.getCaptured().value_or(false) || isParameterSlot(slot, index) ||
            slot->hasAttr(OWN_LET_HOLDER_ATTR_NAME))
        {
            return {};
        }

        return slot;
    }

    mlir::Value OwnershipInferencePass::namedConstValueOf(mlir::Value value)
    {
        // the mark is on the value, or on the view the declaration made (`const a: L | null = new L(0)`: the cast)
        auto named = false;
        auto root = value;
        while (auto *def = root.getDefiningOp())
        {
            named = named || def->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) || def->hasAttr(OWNED_RESULT_NAMED_CALL_ATTR_NAME);
            if (!isView(def))
            {
                break;
            }

            root = def->getOperand(0);
        }

        // (a lending call's result, a narrowed read - `nn(q)`, SafeCast - carry the mark too: not fresh)
        auto *def = root.getDefiningOp();
        if (!named || !def || !isFresh(root) || isRecordResult(def) || isHandle(root) ||
            fn.countedValues.contains(countedUnitOf(root)))
        {
            return {};
        }

        // ...and never moved away (`h.t = q`: a store into a place, a push, a call keeping it): a `let` borrowing a value
        // that moves is decided as before, a borrow of the moved local (own_err_let_borrows_local_moved)
        auto released = false;
        auto moved = false;
        forEachUse(root, [&](mlir::Operation *user, mlir::Value used) {
            released = released || mlir::isa<mlir_ts::ReleaseOp>(user);
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            moved = moved ||
                    (storeOp && storeOp.getValue() == used && !storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()) ||
                    mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(user) ||
                    (isCall(user) && isKeptArgument(user, used));
        });
        return released && !moved ? root : mlir::Value();
    }

    mlir_ts::VariableOp OwnershipInferencePass::localBorrowerGiven(mlir::Operation *user, mlir::Value used, mlir::Operation *&from)
    {
        mlir_ts::VariableOp varOp;
        if (auto declared = mlir::dyn_cast<mlir_ts::VariableOp>(user); declared && declared.getInitializer() == used)
        {
            varOp = declared;
        }
        else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == used)
        {
            varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
        }

        // (only a named `const`'s value: a read of a local's slot given to such a `let` is the slot's borrow,
        // decided by its receivers - decideSlotReceivers, own_err_let_borrows_local_moved)
        if (!varOp || !run.localBorrowingLets.contains(varOp) || !namedConstValueOf(used))
        {
            return {};
        }

        from = user;
        return varOp;
    }

    bool OwnershipInferencePass::declaresParameterBorrower(mlir::Operation *user, mlir::Value used)
    {
        // (`const p = head` names the parameter's read, `while (p) { let q = p; q = q.next; p = p.next }` reads a `let` that
        // only borrows too: the `let` declared from it borrows what that one borrows, and the value is still read after
        // the `let` is given another value - no move of it)
        auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && declarationRetainOf(user))
        {
            varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
        }

        if (!varOp || declaredValueOf(varOp) != used || !borrowsOnly(varOp))
        {
            return false;
        }

        auto loadOp = rootOf(used).getDefiningOp<mlir_ts::LoadOp>();
        auto slot = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto index = -1;
        return slot && slot != varOp && (isParameterSlot(slot, index) || borrowsOnly(slot));
    }

    bool OwnershipInferencePass::readsOwningLocals(mlir::Value value, mlir_ts::VariableOp self)
    {
        if (auto owner = owningLocalReadOf(value))
        {
            return owner != self;
        }

        // ...or the value a named `const` owns (`const a = new L(0); for (let q: L | null = a; q; q = q.next)`,
        // TSLANG 235): folded, the name is the value and there is no slot; the const keeps it and releases it where
        // its scope ends (checkValueMoves bounds the borrow: borrowedByLocalLets)
        if (namedConstValueOf(value))
        {
            return true;
        }

        // `qq = r && q`: a merge of reads of owning locals (and of null)
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(rootOf(value));
        llvm::SmallVector<mlir_ts::LoadOp> loads;
        if (!argument || !slotLoadsOfMerge(argument, loads) || loads.empty())
        {
            return false;
        }

        return llvm::all_of(loads, [&](mlir_ts::LoadOp load) {
            auto owner = owningLocalReadOf(load.getResult());
            return owner && owner != self;
        });
    }

    void OwnershipInferencePass::noteLocalLetCandidate(mlir::Operation *op, llvm::StringRef name)
    {
        if (!dryRun || !op)
        {
            return;
        }

        // the `let` the error is about: assigned (the store, or rc's retain right before it), declared,
        // or the one named
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
        if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(op))
        {
            for (auto *next = op->getNextNode(); next && !storeOp; next = next->getNextNode())
            {
                storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(next);
                if (!storeOp && !mlir::isa<mlir_ts::ReleaseSlotOp>(next))
                {
                    break;
                }
            }

            if (storeOp && storeOp.getValue() != retainOp->getOperand(0))
            {
                storeOp = {};
            }
        }

        if (auto varOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp())
        {
            fn.localLetCandidates.insert(varOp);
        }

        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
        {
            if (auto varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>())
            {
                fn.localLetCandidates.insert(varOp);
            }
        }

        if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(op))
        {
            fn.localLetCandidates.insert(varOp);
        }

        // (no name to look for: no walk of the function)
        if (name.empty() || name == "this value")
        {
            return;
        }

        getFunction()->walk([&](mlir_ts::VariableOp varOp) {
            if (varName(varOp) == name)
            {
                fn.localLetCandidates.insert(varOp);
            }
        });
    }

    // `const f = c ? e : new B(1)` of a borrow `e`: the dry run refuses rc's retain of it on its way into the merge (the
    // branch that ends its block passes it on). USER RULING 2026-11-28: the borrow takes a reference of its own there -
    // the real run keeps that retain as the merge's share (markMergeShares, isFreshMerge)
    void OwnershipInferencePass::noteMergedBorrow(mlir::Operation *op)
    {
        if (!dryRun || !op)
        {
            return;
        }

        noteMergedCalls(op);

        // ...and a borrow given to a `let` declared without a value (`let x: C; ... x = t` of `const t = h.c`): rc's
        // retain right before the store is the slot's share, the slot counted (countUninitializedLets)
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
        auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(op);
        if (retainOp)
        {
            storeOp = storeAfterRetain(retainOp);
        }
        else if (storeOp)
        {
            retainOp = retainBeforeStore(storeOp);
        }

        auto slot = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (retainOp && slot && isUninitializedLet(slot) &&
            isOwningVariable(slot))
        {
            fn.mergeShareRetains.insert(retainOp);
            fn.uninitializedLets.insert(slot);
            return;
        }

        if (!retainOp)
        {
            return;
        }

        auto value = retainOp.getReference();
        auto *terminator = retainOp->getBlock()->getTerminator();
        auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>(terminator);
        if (!branchOp || !mlir::isa<mlir::cf::BranchOp, mlir::cf::CondBranchOp>(terminator) ||
            !llvm::is_contained(terminator->getOperands(), value))
        {
            return;
        }

        // only what is passed on to a block's argument, not a condition
        for (auto &operand : terminator->getOpOperands())
        {
            if (operand.get() == value && !branchOp.getSuccessorBlockArgument(operand.getOperandNumber()))
            {
                return;
            }
        }

        fn.mergeShareRetains.insert(op);
    }

    // `const y = c ? t.l : t.get()` of a `get` that lends what it returns: rc takes the call's result for a value of its own
    // on that way, retains the others' (their shares, above) and releases the merge, which own refused. The lent result
    // takes a reference of its own there too, as the borrow in `c ? e : new B(1)` does. Not where each way is such a call:
    // that merge only borrows (mergeOfBorrowingCalls)
    void OwnershipInferencePass::noteMergedCalls(mlir::Operation *op)
    {
        // (returned: what the function's result slot is given)
        llvm::SmallVector<mlir::Value> taken;
        for (auto operand : op->getOperands())
        {
            auto root = rootOf(operand);
            taken.push_back(root);
            auto loadOp = root ? root.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
            auto slot = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!slot || !isResultSlot(slot))
            {
                continue;
            }

            for (auto *user : slot->getUsers())
            {
                if (isAssignmentOf(user, slot))
                {
                    taken.push_back(rootOf(mlir::cast<mlir_ts::StoreOp>(user).getValue()));
                }
            }
        }

        for (auto value : taken)
        {
            auto merge = mlir::dyn_cast_or_null<mlir::BlockArgument>(value);
            if (!merge)
            {
                continue;
            }

            auto otherWays = false;
            llvm::SmallVector<mlir::Value> lent;
            llvm::SmallVector<mlir::BlockArgument> merges{merge};
            llvm::DenseSet<mlir::Value> seen{merge};
            while (!merges.empty())
            {
                auto argument = merges.pop_back_val();
                auto *block = argument.getOwner();
                if (block->isEntryBlock())
                {
                    lent.clear();
                    break;
                }

                auto known = true;
                for (auto predecessor = block->pred_begin(); known && predecessor != block->pred_end(); ++predecessor)
                {
                    // (a loop's value is no such merge: isFreshMerge)
                    auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
                    auto incoming = branchOp && !dominance->dominates(block, *predecessor)
                                        ? branchOp.getSuccessorOperands(predecessor.getSuccessorIndex())[argument.getArgNumber()]
                                        : mlir::Value();
                    if (!incoming)
                    {
                        known = false;
                        break;
                    }

                    auto root = rootOf(incoming);
                    if (auto nested = mlir::dyn_cast<mlir::BlockArgument>(root); nested && !nested.getOwner()->isEntryBlock())
                    {
                        if (seen.insert(nested).second)
                        {
                            merges.push_back(nested);
                        }
                    }
                    else if (!borrowingCall(root))
                    {
                        otherWays = true;
                    }
                    else if (mlir::isa<mlir::cf::BranchOp>(branchOp) && shareStart(incoming, *predecessor))
                    {
                        lent.push_back(incoming);
                    }
                    else
                    {
                        known = false;
                    }
                }

                if (!known)
                {
                    lent.clear();
                    break;
                }
            }

            if (otherWays && !lent.empty())
            {
                fn.mergeShareCalls.insert(lent.begin(), lent.end());
                fn.sharedMerges.insert(seen.begin(), seen.end());
            }
        }
    }

    // Where a call's lent result, `value` (it or a view of it), can be given a reference of its own on its way out of
    // `block`: what follows it, when nothing between the call and that may free it (`new T().get()`, whose `T` goes right
    // after the call) - else null
    mlir::Operation *OwnershipInferencePass::shareStart(mlir::Value value, mlir::Block *block)
    {
        auto *call = rootOf(value).getDefiningOp();
        auto *start = call->getNextNode();
        if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(call))
        {
            auto *normal = invokeOp.getNormalDest();
            start = normal->getSinglePredecessor() ? &normal->front() : nullptr;
        }

        if (!start || start->getBlock() != block)
        {
            return nullptr;
        }

        auto *def = value.getDefiningOp();
        for (auto *next = start; def != call; next = next->getNextNode())
        {
            if (!next || isCall(next) || mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp, mlir_ts::StoreOp>(next))
            {
                return nullptr;
            }

            if (next == def)
            {
                return next->getNextNode();
            }
        }

        return start;
    }

    void OwnershipInferencePass::markMergeShares()
    {
        for (auto value : fn.mergeShareCalls)
        {
            auto *block = rootOf(value).getDefiningOp()->getBlock();
            if (auto invokeOp = rootOf(value).getDefiningOp<mlir_ts::InvokeOp>())
            {
                block = invokeOp.getNormalDest();
            }

            mlir::OpBuilder builder(shareStart(value, block));
            auto retain = builder.create<mlir_ts::RetainOp>(value.getLoc(), value);
            // (the count own's callee does not take: addLentResultCounts gives the result no second one)
            retain->setAttr(OWN_LENT_COUNT_ATTR_NAME, builder.getUnitAttr());
            fn.mergeShareRetains.insert(retain);
        }

        // (counted for the lowering: one more owner in the header word, which the merge's release takes away)
        auto unit = mlir::UnitAttr::get(&getContext());
        for (auto *retain : fn.mergeShareRetains)
        {
            retain->setAttr(OWN_MERGE_SHARE_ATTR_NAME, unit);
            retain->setAttr(OWN_COUNTED_ATTR_NAME, unit);
        }
    }

    // rc's store of a retained value: `ts.Retain(v)`, the old value's `ts.ReleaseSlot`, then `ts.Store(v, slot)`
    mlir_ts::StoreOp OwnershipInferencePass::storeAfterRetain(mlir_ts::RetainOp retainOp)
    {
        for (auto *next = retainOp->getNextNode(); next; next = next->getNextNode())
        {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(next))
            {
                return storeOp.getValue() == retainOp.getReference() ? storeOp : mlir_ts::StoreOp();
            }

            if (!mlir::isa<mlir_ts::ReleaseSlotOp>(next))
            {
                break;
            }
        }

        return {};
    }

    mlir_ts::RetainOp OwnershipInferencePass::retainBeforeStore(mlir_ts::StoreOp storeOp)
    {
        for (auto *prev = storeOp->getPrevNode(); prev; prev = prev->getPrevNode())
        {
            if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(prev))
            {
                return retainOp.getReference() == storeOp.getValue() ? retainOp : mlir_ts::RetainOp();
            }

            if (!mlir::isa<mlir_ts::ReleaseSlotOp>(prev))
            {
                break;
            }
        }

        return {};
    }

    bool OwnershipInferencePass::isMergeShareUse(mlir::Operation *user, mlir::Value value)
    {
        if (mlir::isa<mlir_ts::RetainOp>(user))
        {
            return user->hasAttr(OWN_MERGE_SHARE_ATTR_NAME);
        }

        // the store of a share into its counted slot
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == value)
        {
            auto retainOp = retainBeforeStore(storeOp);
            return retainOp && retainOp->hasAttr(OWN_MERGE_SHARE_ATTR_NAME);
        }

        return mlir::isa<mlir::cf::BranchOp, mlir::cf::CondBranchOp>(user) &&
               llvm::any_of(value.getUsers(), [&](mlir::Operation *other) {
                   return mlir::isa<mlir_ts::RetainOp>(other) && other->hasAttr(OWN_MERGE_SHARE_ATTR_NAME) &&
                          other->getBlock() == user->getBlock();
               });
    }

    // `let x: C;` assigned later: MLIRGen gives it rc's default value under -mm=own too; where the dry run cannot prove
    // what it holds, it is a counted slot as under rc (USER RULING 2026-11-28)
    void OwnershipInferencePass::noteUninitializedLet(mlir::Operation *op)
    {
        if (!dryRun || !op)
        {
            return;
        }

        auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(op);
        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
        {
            varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
        }
        else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
        {
            varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
        }

        if (varOp && isUninitializedLet(varOp))
        {
            fn.uninitializedLets.insert(varOp);
        }
    }

    void OwnershipInferencePass::countUninitializedLets()
    {
        for (auto *candidate : fn.uninitializedLets)
        {
            auto varOp = mlir::cast<mlir_ts::VariableOp>(candidate);
            auto slot = varOp.getResult();
            if (varOp.getCaptured().value_or(false) || isCellVariable(slot) || isHandle(slot) || fn.countedValues.contains(slot))
            {
                continue;
            }

            llvm::SetVector<mlir::Value> group;
            if (countedGroup(slot, group))
            {
                fn.countedValues.insert(group.begin(), group.end());
                continue;
            }

            // not counted: no share is kept for it, nothing would give it back (it stays the error it was)
            for (auto *user : slot.getUsers())
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto retainOp = storeOp && storeOp.getReference() == slot ? retainBeforeStore(storeOp) : mlir_ts::RetainOp();
                if (retainOp && retainOp->hasAttr(OWN_MERGE_SHARE_ATTR_NAME))
                {
                    retainOp->removeAttr(OWN_MERGE_SHARE_ATTR_NAME);
                    retainOp->removeAttr(OWN_COUNTED_ATTR_NAME);
                }
            }
        }
    }

    void OwnershipInferencePass::classifyLocalBorrowingLets()
    {
        run.localBorrowingLets.clear();
        // only in the real run (and the trial of it, holdRefusedBorrows), and only a `let` the dry run refused
        // (noteLocalLetCandidate)
        if ((dryRun && !trialRun) || fn.localLetCandidates.empty())
        {
            return;
        }

        llvm::SmallVector<mlir_ts::VariableOp> candidates;
        llvm::DenseSet<mlir::Operation *> candidateSet;
        auto eligible = [&](mlir_ts::VariableOp varOp) {
            // (--own-fallback=count: a counted `let` keeps all of rc's ops, never a borrower's)
            return declaredValueOf(varOp) && isOwningVariable(varOp) && !varOp.getCaptured().value_or(false) &&
                   !fn.countedValues.contains(varOp.getResult());
        };

        getFunction()->walk([&](mlir_ts::VariableOp varOp) {
            if (!fn.localLetCandidates.contains(varOp) || !eligible(varOp))
            {
                return;
            }

            // (a parameter's local given a local's value takes it over: `x = n`)
            // (the owning local an assigned parameter is given, declared from the parameter's slot)
            auto initial = rootOf(declaredValueOf(varOp));
            if (auto initialRead = initial.getDefiningOp<mlir_ts::LoadOp>())
            {
                if (auto paramSlot = initialRead.getReference().getDefiningOp<mlir_ts::VariableOp>(); paramSlot && paramSlot.getInitializer())
                {
                    initial = paramSlot.getInitializer();
                }
            }

            if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(initial); argument && argument.getOwner()->isEntryBlock())
            {
                return;
            }

            auto local = false;
            auto borrowed = [&](mlir::Value value) {
                if (letBorrows(value))
                {
                    return true;
                }

                if (!readsOwningLocals(value, varOp) && !readsBorrowingLocal(value, varOp, candidateSet))
                {
                    return false;
                }

                local = true;
                return true;
            };

            if (!borrowed(declaredValueOf(varOp)))
            {
                return;
            }

            auto assigned = false;
            for (auto *user : varOp.getResult().getUsers())
            {
                if (isAssignmentOf(user, varOp))
                {
                    if (!borrowed(mlir::cast<mlir_ts::StoreOp>(user).getValue()))
                    {
                        return;
                    }

                    assigned = true;
                }
            }

            if (local && assigned && candidateSet.insert(varOp).second)
            {
                candidates.push_back(varOp);
            }
        });

        // A local given what a borrowing local reads (`while (p) { const e = p; p = e.next; }`, where `p` is no
        // narrowed const but a slot; `let z = nn(c); z = z!.next` of a walking `c`), and, if assigned, only borrows
        // after: it borrows what that one borrows, as a copy of a borrower owns nothing. Only of a `let` that is a
        // candidate or only borrows: a copy of an owning local still moves it (`let b = q`)
        auto onlyBorrowsAfter = [&](mlir_ts::VariableOp varOp) {
            return llvm::all_of(varOp.getResult().getUsers(), [&](mlir::Operation *user) {
                if (!isAssignmentOf(user, varOp))
                {
                    return true;
                }

                auto value = mlir::cast<mlir_ts::StoreOp>(user).getValue();
                return letBorrows(value) || readsOwningLocals(value, varOp) || readsBorrowingLocal(value, varOp, candidateSet);
            });
        };
        for (auto grew = true; grew;)
        {
            grew = false;
            getFunction()->walk([&](mlir_ts::VariableOp varOp) {
                if (candidateSet.contains(varOp) || !eligible(varOp) ||
                    !readsBorrowingLocal(declaredValueOf(varOp), varOp, candidateSet) || !onlyBorrowsAfter(varOp))
                {
                    return;
                }

                candidateSet.insert(varOp);
                candidates.push_back(varOp);
                grew = true;
            });
        }

        // ...and nothing read out of it is kept: stored, returned, captured (else it stays an owner,
        // and its values move into it as before). Decided together: a borrower's copy is one only if it
        // is kept nowhere, and the borrower only if its copy is one - so all start as borrowers, and any
        // that keeps is taken out until none does
        for (auto varOp : candidates)
        {
            run.localBorrowingLets.insert(varOp);
        }

        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto varOp : candidates)
            {
                if (!run.localBorrowingLets.contains(varOp))
                {
                    continue;
                }

                auto keeps = quietly([&] {
                    llvm::SmallVector<BorrowUse> uses;
                    llvm::SmallVector<mlir::Operation *> bookkeeping;
                    mlir::Operation *declaration = declarationOf(varOp);
                    return collectBorrowerUses(varOp, declaration, uses, bookkeeping) != nullptr;
                });
                // (a copy of a local that turned out no borrower is no borrower either)
                auto copyLost = !fn.localLetCandidates.contains(varOp) &&
                                !readsBorrowingLocal(declaredValueOf(varOp), varOp, candidateSet);
                if (keeps || copyLost)
                {
                    run.localBorrowingLets.erase(varOp);
                    candidateSet.erase(varOp);
                    changed = true;
                }
            }
        }
    }

    mlir_ts::VariableOp OwnershipInferencePass::localReadBy(mlir::Value value)
    {
        // through views, and through a call whose result borrows its one argument (`nn(c)`)
        auto root = rootOf(value);
        for (auto depth = 0; depth < 8; ++depth)
        {
            auto *call = borrowingCall(root);
            if (!call)
            {
                break;
            }

            auto indices = resultBorrowsAll(call);
            if (indices.size() != 1)
            {
                break;
            }

            root = rootOf(callArgs(call)[indices.front()]);
        }

        auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
        auto slot = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        return slot && isOwningVariable(slot) && !slot.getCaptured().value_or(false) ? slot : mlir_ts::VariableOp();
    }

    bool OwnershipInferencePass::readsBorrowingLocal(mlir::Value value, mlir_ts::VariableOp self,
                                                     const llvm::DenseSet<mlir::Operation *> &candidateSet)
    {
        auto slot = localReadBy(value);
        if (!slot || slot == self)
        {
            return false;
        }

        return run.localBorrowingLets.contains(slot) || candidateSet.contains(slot) || borrowsOnly(slot) || borrowsOnce(slot);
    }

    bool OwnershipInferencePass::copiesBorrow()
    {
        return !fn.localLetCandidates.empty() && getFunction()->walk([&](mlir_ts::VariableOp varOp) {
            auto declared = declaredValueOf(varOp);
            auto slot = declared ? localReadBy(declared) : mlir_ts::VariableOp();
            return slot && slot != varOp && borrowsOnce(slot) ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
        }).wasInterrupted();
    }

    bool OwnershipInferencePass::borrowsOnce(mlir_ts::VariableOp varOp)
    {
        // (a counted one holds a reference of its own: an owner, which a copy moves from or counts as before)
        auto initializer = declaredValueOf(varOp);
        if (copiesCounted || !initializer || !isOwningVariable(varOp) || varOp.getCaptured().value_or(false) ||
            fn.countedValues.contains(varOp.getResult()) ||
            llvm::any_of(varOp.getResult().getUsers(), [&](mlir::Operation *user) { return isAssignmentOf(user, varOp); }))
        {
            return false;
        }

        // (each way into a merge, `const y = c ? h.a : h.b`)
        llvm::SmallVector<mlir::Value> values{rootOf(initializer)};
        llvm::DenseSet<mlir::Value> seen;
        while (!values.empty())
        {
            auto value = values.pop_back_val();
            if (!seen.insert(value).second)
            {
                continue;
            }

            if (fn.countedValues.contains(countedUnitOf(value)))
            {
                return false;
            }

            // (`p ? p.next : null`)
            if (letBorrows(value) || borrowingCall(value) || (value != rootOf(initializer) && isConstantData(value)))
            {
                continue;
            }

            auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
            llvm::SmallVector<mlir::Value> merged;
            if (!argument || !mergedInto(argument, merged) || merged.empty())
            {
                return false;
            }

            llvm::transform(merged, std::back_inserter(values), [](mlir::Value incoming) { return rootOf(incoming); });
        }

        return true;
    }

    mlir_ts::VariableOp OwnershipInferencePass::localBorrowerOf(mlir::Operation *acquisition, mlir::Operation *&from)
    {
        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(acquisition))
        {
            auto varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
            if (varOp && run.localBorrowingLets.contains(varOp))
            {
                from = declarationOf(varOp);
                return varOp;
            }

            return {};
        }

        auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(acquisition);
        if (!retainOp)
        {
            return {};
        }

        // rc's reference for an assignment: right before the store, past the release of the old value
        for (auto *next = retainOp->getNextNode(); next; next = next->getNextNode())
        {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(next); storeOp && storeOp.getValue() == retainOp->getOperand(0))
            {
                auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                if (varOp && run.localBorrowingLets.contains(varOp))
                {
                    from = storeOp;
                    return varOp;
                }

                return {};
            }

            if (!mlir::isa<mlir_ts::ReleaseSlotOp>(next))
            {
                break;
            }
        }

        return {};
    }

    mlir::Operation *OwnershipInferencePass::collectBorrowerUses(mlir_ts::VariableOp borrower, llvm::ArrayRef<mlir::Operation *> givenKills,
                                         llvm::SmallVectorImpl<BorrowUse> &uses,
                                         llvm::SmallVectorImpl<mlir::Operation *> &bookkeeping, mlir::Operation *from)
    {
        // a `let` given only borrows (TSLANG 56): each borrow lasts until the next assignment, and its
        // reads are those its own store (`from`: the declaration or an assignment) reaches before one
        llvm::SmallVector<mlir::Operation *, 4> kills(givenKills.begin(), givenKills.end());
        llvm::SmallVector<mlir::Operation *, 4> assignments;
        auto onlyBorrows = borrowsOnly(borrower);
        auto neverAssigned = llvm::none_of(borrower.getResult().getUsers(), [&](mlir::Operation *user) { return isAssignmentOf(user, borrower); });
        // (a copy of a walking local, never assigned: its declaration in a loop gives it the value again, as an
        // assignment does)
        auto copyOfWalking = neverAssigned && run.localBorrowingLets.contains(borrower) && !onlyBorrows;
        if (copyOfWalking)
        {
            kills.push_back(declarationOf(borrower));
        }

        if (onlyBorrows)
        {
            // its declaration gives it its initializer again, as an assignment gives it a value: what
            // it held before, in an earlier round of a loop around the declaration, it holds no more
            kills.push_back(declarationOf(borrower));
            for (auto *user : borrower.getResult().getUsers())
            {
                if (isAssignmentOf(user, borrower))
                {
                    kills.push_back(user);
                    if (user != from)
                    {
                        assignments.push_back(user);
                    }
                }
            }
        }

        // the uses found here hold the borrow from `from` on (BorrowUse::start); a nested borrower's
        // (an assignment of what is read here to another `let`) are its own assignment's
        auto firstUse = uses.size();
        // ...and a copy of a walking local's (`let inner = p` after `p = p.next`), killed at its declaration above, holds it
        // from its declaration: with the walking local's assignment for its start, a drop after the copy's declaration
        // was taken as one its borrow could not reach - the kill lies on every way from that assignment - and a read
        // through the copy after a call freeing what it borrows was compiled (#1292)
        auto startAt = [&]() {
            if (!from || !(onlyBorrows || copyOfWalking))
            {
                return;
            }

            for (auto index = firstUse; index < uses.size(); ++index)
            {
                if (!uses[index].start)
                {
                    uses[index].start = from;
                }
            }
        };

        for (auto *user : borrower.getResult().getUsers())
        {
            if (onlyBorrows && isAssignmentOf(user, borrower))
            {
                continue;
            }

            if (onlyBorrows && from && mlir::isa<mlir_ts::LoadOp>(user) && !reachableAfter(from, user, assignments))
            {
                continue;
            }

            if (mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp>(user))
            {
                bookkeeping.push_back(user);
                continue;
            }

            // the store that declares a local declared in a `try` (borrowerOf): its value, not an assignment
            if (declarationRetainOf(user))
            {
                continue;
            }

            // `--di`'s record of the local for the debugger names it and keeps nothing
            if (mlir::isa<mlir_ts::DebugVariableOp>(user))
            {
                continue;
            }

            // `const model = this.model; model.push(0.0)` (TSLANG 62): the array changed in place,
            // through the slot that holds its header - the borrowed array, which the field sees. A
            // null header (an unset field) gets one in the local's slot only, which nothing frees:
            // that is `undefined` in TypeScript terms, where `.push` throws (array spec, ruling T4-D).
            // `xs.length = 0` too, which removes elements in place as `pop` does (TSLANG 237)
            if (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayPopOp, mlir_ts::ArrayUnshiftOp, mlir_ts::ArrayShiftOp,
                          mlir_ts::ArraySpliceOp, mlir_ts::SetLengthOfOp>(user) &&
                user->getOperand(0) == borrower.getResult())
            {
                uses.push_back({user, {kills.begin(), kills.end()}});
                continue;
            }

            auto readOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
            if (!readOp)
            {
                return user;
            }

            auto firstOfRead = uses.size();
            uses.push_back({user, {kills.begin(), kills.end()}});
            // rc's release of the temporary a call returns that lends the read back (`const e = nn(c)`, `nn(c).next`)
            // keeps nothing of it: the call's own check walks it and erases it with the call's bookkeeping
            // (checkPlaceRead) - here it is no keep of what the `let` holds (TSLANG 235). For a `let` given only
            // borrows and assigned (a walk: borrowsOnly), and for one never assigned, which is a `const` that has a
            // slot (`let c = this.head; while (..) { const e = nn(c); .. }`): its uses through the call's result
            // are its uses, and a use after what it borrows may be freed takes a reference of its own
            // (own_counted_result_borrows_argument, TSLANG 219)
            llvm::SmallVector<mlir::Operation *> lentBack;
            auto keeping = onlyBorrows || neverAssigned ? Keeping{&lentBack, false} : Keeping{nullptr, false};
            // (a local that borrows what this one does, declared from the read: its uses are this one's -
            // readsBorrowingLocal)
            auto nested = [&](mlir::Operation *nestedUser, llvm::ArrayRef<mlir::Operation *> nestedKills) {
                auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(nestedUser);
                if (declarationRetainOf(nestedUser))
                {
                    varOp = mlir::cast<mlir_ts::StoreOp>(nestedUser).getReference().getDefiningOp<mlir_ts::VariableOp>();
                }

                if (!varOp || varOp == borrower || collectDepth > 8)
                {
                    return false;
                }

                // a local declared from the result of a call that lends back what is read here (`for (const o of this.objects)
                // { const x = o.animation.matrixOf(t); ... }`, #2411): it borrows the call's result, which the call's own check
                // decides (checkPlaceRead), and through it what this one borrows - from its declaration on
                if (!run.localBorrowingLets.contains(varOp))
                {
                    if (borrowerOf(nestedUser, /*consumed=*/true) != varOp || !declaredValueOf(varOp) ||
                        !borrowingCall(rootOf(declaredValueOf(varOp))) || fn.countedValues.contains(varOp.getResult()))
                    {
                        return false;
                    }

                    auto firstOfLocal = uses.size();
                    mlir::Operation *lentDeclaration = nestedUser;
                    ++collectDepth;
                    auto *lentKept = collectBorrowerUses(varOp, lentDeclaration, uses, bookkeeping, lentDeclaration);
                    --collectDepth;
                    for (auto index = firstOfLocal; index < uses.size(); ++index)
                    {
                        if (!uses[index].start)
                        {
                            uses[index].start = lentDeclaration;
                        }
                    }

                    return lentKept == nullptr;
                }

                // (not this one's kills: the copy reads what it was given after this one is assigned again, and
                // that still lasts only as long as its owner)
                ++collectDepth;
                mlir::Operation *declaration = declarationOf(varOp);
                auto *nestedKept = collectBorrowerUses(varOp, llvm::ArrayRef<mlir::Operation *>(), uses, bookkeeping, declaration);
                --collectDepth;
                return nestedKept == nullptr;
            };
            if (auto *kept = walkBorrowed(readOp.getResult(), kills, uses, nested, keeping))
            {
                return kept;
            }

            for (auto index = firstOfRead; index < uses.size(); ++index)
            {
                if (!uses[index].via)
                {
                    uses[index].via = readOp;
                }
            }
        }

        startAt();
        return nullptr;
    }

    bool OwnershipInferencePass::splitsLet(mlir_ts::VariableOp varOp, llvm::SmallVectorImpl<mlir_ts::StoreOp> &fresh,
                                           llvm::SmallVectorImpl<mlir::Operation *> &exits)
    {
        auto slot = varOp.getResult();
        if (!declaredValueOf(varOp) || !letBorrows(declaredValueOf(varOp)) || varOp.getCaptured().value_or(false))
        {
            return false;
        }

        for (auto *user : slot.getUsers())
        {
            if (mlir::isa<mlir_ts::LoadOp, mlir_ts::RetainSlotOp, mlir_ts::DebugVariableOp>(user))
            {
                continue;
            }

            // the release of its old value before an assignment, or of its last at a way out
            if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
            {
                auto next = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(user->getNextNode());
                if (!next || next.getReference() != slot)
                {
                    exits.push_back(user);
                }

                continue;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (!storeOp || storeOp.getReference() != slot)
            {
                return false;
            }

            if (letBorrows(storeOp.getValue()))
            {
                continue;
            }

            auto release = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(storeOp->getPrevNode());
            if (!release || release->getOperand(0) != slot)
            {
                return false;
            }

            fresh.push_back(storeOp);
        }

        return !fresh.empty();
    }

    void OwnershipInferencePass::splitBorrowingLets()
    {
        // `let dir = this.dir; if (turn) dir = rotate(dir); this.dir = normalize(dir);` (TSLANG 66): each
        // fresh value the `let` is given goes into a holder, an owning slot of its own released where the
        // `let` is, and the `let` borrows it from the holder - as it borrows the field
        for (auto *candidate : splitLetCandidates)
        {
            auto varOp = mlir::cast<mlir_ts::VariableOp>(candidate);
            auto slot = varOp.getResult();
            // (--own-fallback=count: a counted `let` keeps all of rc's ops - the releases of its
            // assignments too - so it is not split; countRefusedValues counts none the split resolves)
            if (fn.countedValues.contains(slot))
            {
                continue;
            }

            llvm::SmallVector<mlir_ts::StoreOp> fresh;
            llvm::SmallVector<mlir::Operation *> exits;
            if (!splitsLet(varOp, fresh, exits))
            {
                continue;
            }

            auto type = mlir::cast<mlir_ts::RefType>(slot.getType()).getElementType();
            mlir::OpBuilder builder(varOp);
            builder.setInsertionPointAfter(varOp);
            auto empty = builder.create<mlir_ts::DefaultOp>(varOp.getLoc(), type);
            auto holder = builder.create<mlir_ts::VariableOp>(varOp.getLoc(), slot.getType(), empty, varOp.getCapturedAttr(),
                                                              mlir::IntegerAttr());
            holder->setAttr(OWNED_LOCAL_ATTR_NAME, builder.getUnitAttr());
            holder->setAttr(OWN_LET_HOLDER_ATTR_NAME, builder.getUnitAttr());
            for (auto storeOp : fresh)
            {
                storeOp->getPrevNode()->setOperand(0, holder.getResult());
                storeOp.getReferenceMutable().assign(holder.getResult());
                builder.setInsertionPointAfter(storeOp);
                auto read = builder.create<mlir_ts::LoadOp>(storeOp.getLoc(), type, holder.getResult());
                builder.create<mlir_ts::StoreOp>(storeOp.getLoc(), read, slot);
            }

            for (auto *exit : exits)
            {
                builder.setInsertionPointAfter(exit);
                builder.create<mlir_ts::ReleaseSlotOp>(exit->getLoc(), holder.getResult());
            }
        }
    }

    void OwnershipInferencePass::checkLetHolders(llvm::SetVector<mlir::Operation *> &toErase)
    {
        getFunction()->walk([&](mlir_ts::VariableOp holder) {
            if (!holder->hasAttr(OWN_LET_HOLDER_ATTR_NAME))
            {
                return;
            }

            auto ends = slotEnds(holder.getResult());
            for (auto *user : holder.getResult().getUsers())
            {
                auto readOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                if (!readOp || !readOp->hasOneUse())
                {
                    continue;
                }

                // the `let` given the holder's value: its reads up to its next assignment borrow it
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(*readOp->getUsers().begin());
                auto borrower = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                if (!borrower || storeOp.getValue() != readOp.getResult())
                {
                    continue;
                }

                auto name = varName(borrower);
                llvm::SmallVector<BorrowUse> uses;
                llvm::SmallVector<mlir::Operation *> bookkeeping;
                // (a `let` declared in a loop: its declaration starts it afresh)
                mlir::Operation *declaration = declarationOf(borrower);
                if (auto *kept = collectBorrowerUses(borrower, declaration, uses, bookkeeping, storeOp))
                {
                    if (isAssignmentOf(kept, borrower))
                    {
                        reportBorrowerAssigned(kept, name, name);
                    }
                    else
                    {
                        reportBorrowEscapes(kept, name, name);
                    }

                    return;
                }

                for (auto *end : ends)
                {
                    for (auto &use : uses)
                    {
                        if (reachableAfter(end, use.op, use.kills))
                        {
                            reportBorrowOutlives(use.op, end, name, name);
                            return;
                        }
                    }
                }

                toErase.insert(bookkeeping.begin(), bookkeeping.end());
            }
        });
    }

    bool OwnershipInferencePass::isAssignmentOf(mlir::Operation *op, mlir_ts::VariableOp varOp)
    {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
        return storeOp && storeOp.getReference() == varOp.getResult() && !declarationRetainOf(op);
    }

    bool OwnershipInferencePass::passesOn(mlir::OpOperand &use, llvm::SmallVectorImpl<mlir::Value> &values,
                         llvm::SmallVectorImpl<mlir::Operation *> *renewedAt)
    {
        auto *user = use.getOwner();
        if (mlir::isa<mlir_ts::CastOp>(user) || isView(user))
        {
            values.push_back(user->getResult(0));
            return true;
        }

        // a tuple made of it only to be given to calls that keep none of it (isBorrow): the calls have
        // it (an object literal's method, bound to the literal, read into the object type a parameter
        // is - `applyT(p)` of a literal whose arrows capture, spec 66). Any other tuple keeps it.
        if (mlir::isa<mlir_ts::CreateTupleOp>(user) && isBorrow(user, use.get()))
        {
            values.push_back(user->getResult(0));
            return true;
        }

        // one of the values a select chooses between, not its condition
        if (auto selectOp = mlir::dyn_cast<mlir::arith::SelectOp>(user); selectOp && use.get() != selectOp.getCondition())
        {
            values.push_back(selectOp.getResult());
            return true;
        }

        if (auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>(user))
        {
            if (auto argument = branchOp.getSuccessorBlockArgument(use.getOperandNumber()))
            {
                values.push_back(*argument);
                if (renewedAt)
                {
                    renewedAt->push_back(&argument->getOwner()->front());
                }

                return true;
            }

            return false;
        }

        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == use.get())
        {
            if (auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                varOp && !isOwningVariable(varOp) && !varOp.getCaptured().value_or(false))
            {
                if (renewedAt && varOp.getInitializer())
                {
                    renewedAt->push_back(varOp);
                }

                for (auto *varUser : varOp.getResult().getUsers())
                {
                    if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(varUser))
                    {
                        values.push_back(loadOp.getResult());
                    }
                    else if (renewedAt && isAssignmentOf(varUser, varOp))
                    {
                        renewedAt->push_back(varUser);
                    }
                }

                return true;
            }
        }

        return false;
    }

    mlir::Operation *OwnershipInferencePass::walkBorrowed(
        mlir::Value start, llvm::ArrayRef<mlir::Operation *> kills, llvm::SmallVectorImpl<BorrowUse> &uses,
        llvm::function_ref<bool(mlir::Operation *, llvm::ArrayRef<mlir::Operation *>)> isBorrower,
        Keeping keeping, bool countedHandle, bool startBorrowed)
    {
        struct Pending
        {
            mlir::Value value;
            bool borrowed;
            llvm::SmallVector<mlir::Operation *, 2> kills;
        };

        llvm::SmallVector<Pending> values;
        // `startBorrowed` false: `start` is what a read produced (a field's reference), whose uses
        // are uses of the borrow but not the borrowed value itself
        values.push_back({start, startBorrowed, {kills.begin(), kills.end()}});
        llvm::SmallPtrSet<mlir::Value, 16> seen{start};
        while (!values.empty())
        {
            auto pending = values.pop_back_val();
            // a counted read (--own-fallback=count) holds a count of its own from its read on: what
            // uses it no longer borrows what it was read out of (and so does what a call hands back of what it was given)
            if ((!dryRun || trialRun) && pending.value != start &&
                (pending.value.getDefiningOp<mlir_ts::LoadOp>() || borrowingCall(pending.value)) &&
                fn.countedValues.contains(countedUnitOf(pending.value)))
            {
                continue;
            }

            for (auto &use : pending.value.getUses())
            {
                auto *user = use.getOwner();
                if (pending.borrowed && keeping.bookkeeping &&
                    ((mlir::isa<mlir_ts::ReleaseOp>(user) &&
                      (borrowingCall(rootOf(pending.value)) || mergeOfBorrowingCalls(pending.value))) ||
                     (keeping.returns && mlir::isa<mlir_ts::RetainOp>(user))))
                {
                    keeping.bookkeeping->push_back(user);
                    continue;
                }

                // rc's reference for a borrowing box's copy goes with the closure (decideClosures), and
                // one for a borrowing field's with the field (classifyBorrowingFields)
                if (run.captureRetains.contains(user) || run.fieldBorrowRetains.contains(user))
                {
                    continue;
                }

                // the store of a value taken out of the object its place holds (`this.head =
                // this.head.next`): the value is the place's from then on, which checkPlaceRead decides
                // for the read of it. No use of the object, which the store's release frees.
                if (run.splicedTakers.contains(user))
                {
                    continue;
                }

                uses.push_back({user, pending.kills, isCall(user) && isCalleeOperand(use)});
                // a read that takes the value out of its place (takeFieldsIntoLiterals, a generator's `yield`): what it gives
                // is no borrow
                if (auto takingLoad = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                    takingLoad && takingLoad->hasAttr(OWN_FRESH_RESULT_ATTR_NAME))
                {
                    continue;
                }

                // a merge's share of the borrow (OWN_MERGE_SHARE_ATTR_NAME): rc's retain of it, used while it is borrowed,
                // and the branch that hands the share on, after which the merge holds a reference of its own
                if (isMergeShareUse(user, pending.value))
                {
                    continue;
                }

                // a move out of a record's field, its retain and its taker, which checkPlaceRead
                // decides (spec 48): a use of the borrow until it is taken
                if (takenOps.contains(user))
                {
                    continue;
                }

                // copied into a borrowing box: whatever runs the closure reads it
                if (auto found = run.captureStores.find(user); found != run.captureStores.end())
                {
                    for (auto *closureUse : found->second->uses)
                    {
                        uses.push_back({closureUse, pending.kills});
                    }
                }

                // stored into a field a borrowing record borrows (spec 32): whatever uses the record
                // reads it. A record holds the borrow of this read only when the read runs and then this store, after
                // the drop: each use is a use twice, killed by the read running again (the record made with a read
                // before a later argument freed what it borrows, own_err_record_borrow_in_try) and by this store
                // with what the record's own walk ends it at (a record kept in a local, read through it after the read
                // runs again and before the store: `p7 = mk(); p8 = { v: p7.v, items: [p8.v] }` in a loop, where `p8.v`
                // reads the record of the turn before, which borrows the `p7.v` that `p7 = mk()` freed, #1305). Either one
                // reached from a drop is reported, as the record's
                if (auto found = run.recordStoreUses.find(user); found != run.recordStoreUses.end())
                {
                    auto *record = found->second;
                    auto *box = record->box ? record->box.getOperation() : nullptr;
                    // (a record --own-fallback=count counts, countRefusedRecords, holds a count of each field of its own from
                    // the store on, as a counted read does: what uses the record no longer borrows the read)
                    auto recordCounted = box && (!dryRun || trialRun) && fn.countedRecordBoxes.contains(box);
                    for (auto &recordUse : recordCounted ? llvm::ArrayRef<BorrowUse>() : llvm::ArrayRef<BorrowUse>(record->walk.uses))
                    {
                        uses.push_back({recordUse.op, pending.kills, recordUse.callee, nullptr, nullptr, box});
                        if (box)
                        {
                            llvm::SmallVector<mlir::Operation *, 2> recordKills(recordUse.kills.begin(), recordUse.kills.end());
                            recordKills.push_back(user);
                            uses.push_back({recordUse.op, recordKills, recordUse.callee, nullptr, nullptr, box});
                        }
                    }
                }

                // given to the constructor of a borrowing object (TSLANG 228), which keeps it in a field: whatever uses
                // the object reads it - and nothing else keeps it: the object's end leaves the field to its owner
                if (auto found = run.borrowingObjectCalls.find(user); pending.borrowed && found != run.borrowingObjectCalls.end())
                {
                    for (auto &objectUse : found->second->walk.uses)
                    {
                        uses.push_back({objectUse.op, pending.kills, objectUse.callee});
                    }

                    continue;
                }

                // an element of an array literal that only borrows (TSLANG 55): whatever uses the
                // array reads it - and nothing else: its release leaves the element to its owner
                if (auto found = run.arrayElementUses.find(user); found != run.arrayElementUses.end())
                {
                    for (auto &arrayUse : found->second)
                    {
                        uses.push_back({arrayUse.op, pending.kills, arrayUse.callee});
                    }

                    continue;
                }

                if (pending.borrowed && keeping.returns && mlir::isa<mlir_ts::ReturnInternalOp>(user))
                {
                    continue;
                }

                if (pending.borrowed)
                {
                    // a handle read that rc counts (spec 23.3): a return or an `any` box rc
                    // retained for is a counted copy of its own; passesOn would hand them on
                    if (countedHandle && isCountedHandOff(user, pending.value))
                    {
                        continue;
                    }

                    // a field read out of a tuple value (`console.log(found)` of an optional record):
                    // a number keeps nothing, and a field that holds a block borrows it as the tuple does
                    if (mlir::isa<mlir_ts::ExtractPropertyOp>(user))
                    {
                        auto field = user->getResult(0);
                        if (mayPointInto(field) && seen.insert(field).second)
                        {
                            values.push_back({field, true, pending.kills});
                        }

                        continue;
                    }

                    // `u instanceof A` of a borrowed union (spec 61): the object as an opaque pointer,
                    // whose vtable is read for its class's `.instanceOf` - a test that keeps nothing
                    // (isBorrow), not a view whose vtable read would keep it (TSLANG 46)
                    if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
                        castOp && mlir::isa<mlir_ts::ClassType>(castOp.getIn().getType()) &&
                        mlir::isa<mlir_ts::OpaqueType>(castOp.getType()) && isBorrow(user, pending.value))
                    {
                        continue;
                    }

                    llvm::SmallVector<mlir::Value> same;
                    llvm::SmallVector<mlir::Operation *, 2> renewedAt;
                    if (passesOn(use, same, &renewedAt))
                    {
                        for (auto value : same)
                        {
                            if (mayPointInto(value) && seen.insert(value).second)
                            {
                                values.push_back({value, true, renewedAt.empty() ? pending.kills : renewedAt});
                            }
                        }

                        continue;
                    }

                    // a handle read that rc counts (spec 23.3): its retain, and what takes the value
                    // it retains for, are a counted copy of their own, as a string copy is; the
                    // read's other uses are the borrow's (Ruling 7)
                    if (countedHandle && isCountedHandleReceiver(user, pending.value))
                    {
                        continue;
                    }

                    if (isBorrower && isBorrower(user, pending.kills))
                    {
                        continue;
                    }

                    if (mlir::isa<mlir_ts::RetainOp>(user) || !isBorrow(user, pending.value))
                    {
                        return user;
                    }
                }

                // a copy (spec 22.2) reads the borrow into a block of its own, which points into
                // nothing, and so does a concatenation: `s + t` is a new string whatever s and t are
                // (a `+` of two strings lowers to ts.StringConcat, which always allocates)
                if (mlir::isa<mlir_ts::StringCopyOp, mlir_ts::StringConcatOp>(user) ||
                    (mlir::isa<mlir_ts::ArithmeticBinaryOp>(user) && mlir::isa<mlir_ts::StringType>(user->getResult(0).getType())))
                {
                    continue;
                }

                // a call whose result is the caller's own (callResultIsOwn) ends the walk at the call
                if (callResultIsOwn(user))
                {
                    continue;
                }

                // the function value a call goes through: what it returns is the caller's, not a part
                // of the function (`a.fn()` of a field `fn: () => string`, a string kept past `a`)
                // ...nor of its bound `this`: a method read out of a method field (`item.method(42)`, object-literal
                // references), whose `this` is the GetThis of the value the callee is the GetMethod of (isCalleeOperand)
                if (isCall(user) && ((use.getOperandNumber() == 0 && calleeValue(user) == pending.value) || isCalleeOperand(use)))
                {
                    continue;
                }

                // A WeakRef made of the borrow, or the object a borrowed WeakRef refers to, is no part
                // of it: the WeakRef finds the object gone, and the object is checked as its own
                // borrow (spec 84)
                if (mlir::isa<mlir_ts::WeakRefNewOp, mlir_ts::WeakRefDerefOp>(user))
                {
                    continue;
                }

                // A result that borrows what it was given borrows this too, and is walked as it - not a
                // result that says which arguments it borrows, given this as another one: `t.copy(pts[0])`
                // returning `t` (TSLANG 239)
                if (isCall(user) && user->getNumResults() == 1 && borrowingCall(user->getResult(0)) == user)
                {
                    auto args = callArgs(user);
                    auto borrowsThis = llvm::any_of(resultBorrowsAll(user), [&](int index) {
                        return static_cast<size_t>(index) < args.size() && args[index] == pending.value;
                    });
                    if (!borrowsThis)
                    {
                        continue;
                    }
                }

                for (auto result : user->getResults())
                {
                    if (mayPointInto(result) && seen.insert(result).second)
                    {
                        values.push_back({result, !!borrowingCall(result), pending.kills});
                    }
                }
            }
        }

        return nullptr;
    }

    bool OwnershipInferencePass::callResultIsOwn(mlir::Operation *call)
    {
        if (!isCall(call) || call->hasAttr(OWN_RESULT_BOUNDED_ATTR_NAME))
        {
            return false;
        }

        return call->hasAttr(OWN_FRESH_RESULT_ATTR_NAME) ||
               (call->getNumResults() == 1 && !isRecordResult(call) && isFresh(call->getResult(0)));
    }

    bool OwnershipInferencePass::isCalleeOperand(mlir::OpOperand &use)
    {
        auto *user = use.getOwner();
        auto callee = isCall(user) ? calleeValue(user) : mlir::Value();
        if (!callee)
        {
            return false;
        }

        if (use.getOperandNumber() == 0)
        {
            return true;
        }

        auto getThisOp = use.get().getDefiningOp<mlir_ts::GetThisOp>();
        auto getMethodOp = callee.getDefiningOp<mlir_ts::GetMethodOp>();
        if (use.getOperandNumber() != 1 || !getThisOp || !getMethodOp || getThisOp.getOperand() != getMethodOp.getBoundFunc())
        {
            return false;
        }

        // a method read out of a field, run on the object it was read from
        auto isMethodField = [](mlir_ts::LoadOp methodField) {
            if (mlir::isa<mlir_ts::BoundRefType>(methodField.getReference().getType()))
            {
                return true;
            }

            // ...or a closure this closure captured, read out of its own box (golden_line_cab's cabLimb: `cap` running
            // `ring`): a box's fields are filled once, where the closure is made, and never written again
            auto fieldOp = methodField.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
            auto box = fieldOp ? mlir::dyn_cast<mlir::BlockArgument>(fieldOp.getObjectRef()) : mlir::BlockArgument();
            auto refType = box ? mlir::dyn_cast<mlir_ts::RefType>(box.getType()) : mlir_ts::RefType();
            return refType && box.getArgNumber() == 0 && box.getOwner()->isEntryBlock() &&
                   mlir::isa<mlir_ts::TupleType>(refType.getElementType()) &&
                   mlir::isa<mlir_ts::BoundFunctionType>(methodField.getType());
        };

        auto bound = getThisOp.getOperand();
        if (auto methodField = bound.getDefiningOp<mlir_ts::LoadOp>())
        {
            return isMethodField(methodField);
        }

        // ...or a merge of such ways (`const h = o.g ?? v.g; h()`, object-literal references): each way a method field
        // as above, a method of an object here (its `this` owned or lent here), or a function value made here. A way
        // that is none of them is not taken
        auto isWay = [&](mlir::Value way) {
            while (auto castOp = way.getDefiningOp<mlir_ts::CastOp>())
            {
                if (!mlir::isa<mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType, mlir_ts::FunctionType>(castOp.getIn().getType()))
                {
                    break;
                }

                way = castOp.getIn();
            }

            auto *def = way.getDefiningOp();
            if (auto methodField = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(def))
            {
                return isMethodField(methodField);
            }

            return mlir::isa_and_nonnull<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp, mlir_ts::InterfaceSymbolRefOp,
                                         mlir_ts::CreateBoundFunctionOp,
                                         mlir_ts::SymbolRefOp>(def);
        };

        if (auto ifOp = bound.getDefiningOp<mlir_ts::IfOp>())
        {
            auto index = mlir::cast<mlir::OpResult>(bound).getResultNumber();
            for (auto *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()})
            {
                auto *terminator = region->empty() ? nullptr : region->back().getTerminator();
                if (!mlir::isa_and_nonnull<mlir_ts::ResultOp>(terminator) || index >= terminator->getNumOperands() ||
                    !isWay(terminator->getOperand(index)))
                {
                    return false;
                }
            }

            return true;
        }

        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(bound); argument && !argument.getOwner()->isEntryBlock())
        {
            auto *block = argument.getOwner();
            if (block->hasNoPredecessors())
            {
                return false;
            }

            for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
            {
                auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
                if (!branchOp)
                {
                    return false;
                }

                auto operands = branchOp.getSuccessorOperands(predecessor.getSuccessorIndex());
                auto way = operands[argument.getArgNumber()];
                if (!way || !isWay(way))
                {
                    return false;
                }
            }

            return true;
        }

        return false;
    }

} // namespace own_inference
