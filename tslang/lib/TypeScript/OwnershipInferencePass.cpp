// OwnershipInferencePass (see OwnershipInferencePass.h): the pass itself - each function analyzed,
// its retains decided and erased, string copies made.

#include "OwnershipInferencePass.h"
#include "TypeScript/TypeScriptPassContext.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"

#include <optional>
#include <thread>

#define DEBUG_TYPE "own"

namespace own_inference
{

    // Right after `op` in the code: an invoke - a call in a try's body, in a function whose try was lowered already
    // (the task of an `await`, outlined) - ends its block, so what follows it is at the start of its normal
    // destination; inserted after it, the op was after the block's terminator ("operation with block successors
    // must terminate its parent block")
    static void setInsertionPointAfterOp(mlir::OpBuilder &builder, mlir::Operation *op)
    {
        if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op))
        {
            builder.setInsertionPointToStart(invokeOp.getNormalDest());
            return;
        }

        builder.setInsertionPointAfter(op);
    }


    // A local declared in a `finally`: the lowering copies the body for each way into it (the end of the `try`, an
    // exception, a `return` or a `break`), and every copy declares the one hoisted slot (`ts.Store` + `ts.RetainSlot`), so
    // no step sees the local's one declaration (slotDeclarationStore, #2416). Each copy gets a slot of its own, where
    // every use of the slot is of one copy: dominated by its declaration, and no declaration by another.
    static void splitFinallyCopySlots(mlir::FunctionOpInterface f)
    {
        llvm::SmallVector<std::pair<mlir_ts::VariableOp, llvm::SmallVector<mlir::Operation *>>> candidates;
        f->walk([&](mlir_ts::VariableOp varOp) {
            if (varOp.getInitializer())
            {
                return;
            }

            llvm::SmallVector<mlir::Operation *> declarations;
            for (auto *user : varOp->getUsers())
            {
                auto storeOp = mlir::isa<mlir_ts::RetainSlotOp>(user)
                                   ? mlir::dyn_cast_or_null<mlir_ts::StoreOp>(user->getPrevNode())
                                   : mlir_ts::StoreOp();
                if (storeOp && storeOp.getReference() == varOp.getResult())
                {
                    declarations.push_back(storeOp);
                }
            }

            if (declarations.size() > 1)
            {
                candidates.push_back({varOp, declarations});
            }
        });

        if (candidates.empty())
        {
            return;
        }

        mlir::DominanceInfo dominance(f);
        for (auto &[varOp, declarations] : candidates)
        {
            llvm::SmallVector<std::pair<mlir::OpOperand *, size_t>> uses;
            auto split = true;
            for (auto &use : varOp->getUses())
            {
                auto *user = use.getOwner();
                // (the debugger's name for the slot: it stays with the first copy)
                if (mlir::isa<mlir_ts::DebugVariableOp>(user))
                {
                    continue;
                }

                llvm::SmallVector<size_t> of;
                for (auto [index, declaration] : llvm::enumerate(declarations))
                {
                    if (declaration == user || dominance.properlyDominates(declaration, user))
                    {
                        of.push_back(index);
                    }
                }

                if (of.size() != 1)
                {
                    split = false;
                    break;
                }

                uses.push_back({&use, of.front()});
            }

            if (!split)
            {
                continue;
            }

            mlir::OpBuilder builder(varOp->getContext());
            builder.setInsertionPointAfter(varOp);
            llvm::SmallVector<mlir::Value> slots{varOp.getResult()};
            while (slots.size() < declarations.size())
            {
                slots.push_back(builder.clone(*varOp)->getResult(0));
            }

            for (auto [use, index] : uses)
            {
                use->set(slots[index]);
            }
        }
    }

    void OwnershipInferencePass::runOnOperation()
    {
        if (getFunction().isExternal())
        {
            return;
        }

        splitFinallyCopySlots(getFunction());

        // the pass runs on one function after another: nothing said or decided about the last one carries over
        cycleWarnings.clear();
        functionFails = false;

        // a move that closes an ownership cycle (OWN_CYCLE_MOVE_ATTR_NAME: an object stored into itself, or
        // into what it keeps) is an error under plain own, there, whatever the checks below would say
        // (USER RULING 11-30); --own-fallback=count counts it and warns
        if (!countsFallback)
        {
            auto cycles = false;
            getFunction()->walk([&](mlir::Operation *op) {
                if (op->hasAttr(OWN_CYCLE_MOVE_ATTR_NAME))
                {
                    reportCycleMove(op);
                    cycles = true;
                }
            });

            if (cycles)
            {
                return;
            }
        }
        else
        {
            // an object moved into a place in itself: nothing below sees a second owner to count, so the
            // warning a counted cycle gets is found here - and given only if the function is built (a "counts this
            // object here" beside an error that stays read as if the program were built)
            getFunction()->walk([&](mlir::Operation *op) {
                if (auto kept = op->getAttrOfType<mlir::LocationAttr>(OWN_CYCLE_MOVE_ATTR_NAME); kept && kept == op->getLoc())
                {
                    cycleWarnings.push_back(op->getLoc());
                }
            });
        }

        if (!runOnFunction())
        {
            // (with the flag every report may be counted already: what is left to try is counting the copies)
            (countsFallback ? copiesCounted : overwriteCounts) = true;
            runOnFunction();
        }

        // (the next function decides again)
        overwriteCounts = false;
        copiesCounted = false;

        if (countsFallback && !functionFails)
        {
            warnCycles();
        }

        // (after runOnFunction's own exit steps: copyRepeatedTupleStrings makes copies too)
        if (report && !functionFails)
        {
            reportDecisions();
        }
    }

    void OwnershipInferencePass::warnCycles()
    {
        for (auto loc : cycleWarnings)
        {
            mlir::emitWarning(loc) << TSLANG_CODE(20823) << "-mm=own counts this object here (--own-fallback=count); a cycle through it is never freed";
        }

        cycleWarnings.clear();
    }

    mlir::FunctionOpInterface OwnershipInferencePass::getFunction()
    {
        return getOperation();
    }

    // `testIFace(o); testIFace(o)` of an object literal `o`: each argument is a view of the literal's
    // block made for its call (`ts.NewInterface`), retained before the call and released at the end
    // of the scope. Under rc each pair gives back what it took. Under own the first retain takes the
    // block and the last release frees it: the pairs in between take nothing and give nothing back,
    // as long as every view is used before that release, and only by calls that do not keep it.
    static void joinViewRetainPairs(mlir::FunctionOpInterface f)
    {
        struct View
        {
            mlir::Operation *view;
            mlir::Operation *retain;
            mlir::Operation *release;
            llvm::SmallVector<mlir::Operation *> uses;
        };

        llvm::MapVector<mlir::Value, llvm::SmallVector<View>> groups;
        f->walk([&](mlir_ts::NewInterfaceOp viewOp) {
            auto root = rootOf(viewOp.getResult());
            auto newOp = root.getDefiningOp<mlir_ts::NewOp>();
            if (!newOp || !mlir::isa<mlir_ts::ValueRefType>(newOp.getType()))
            {
                return;
            }

            View view{viewOp, nullptr, nullptr, {}};
            for (auto &use : viewOp->getUses())
            {
                auto *user = use.getOwner();
                if (user->getBlock() != viewOp->getBlock())
                {
                    return;
                }

                // (`--di`'s record of a `const` that holds the view)
                if (mlir::isa<mlir_ts::DebugVariableOp>(user))
                {
                    view.uses.push_back(user);
                    continue;
                }

                if (mlir::isa<mlir_ts::RetainOp>(user) && !view.retain)
                {
                    view.retain = user;
                    continue;
                }

                if (mlir::isa<mlir_ts::ReleaseOp>(user) && !view.release)
                {
                    view.release = user;
                    continue;
                }

                // an argument of a call that does not keep it
                if (isCall(user) && !llvm::is_contained(ownedParams(user), static_cast<int32_t>(
                                                                                 use.getOperandNumber() - callArgs(user).getBeginOperandIndex())))
                {
                    view.uses.push_back(user);
                    continue;
                }

                // ...or its object and its methods, read for a call (`o.toString()` through the view): the
                // object, the method, the method bound to the object, each only on its way to a call
                std::function<bool(mlir::Operation *, mlir::Value, int)> forCall = [&](mlir::Operation *op, mlir::Value from, int depth) {
                    if (depth > 6 || op->getBlock() != viewOp->getBlock())
                    {
                        return false;
                    }

                    view.uses.push_back(op);
                    if (isCall(op))
                    {
                        // (not kept by it)
                        auto args = callArgs(op);
                        return llvm::none_of(ownedParams(op), [&](int32_t index) {
                            return static_cast<size_t>(index) < args.size() && args[index] == from;
                        });
                    }

                    // ...or a field read out of it that owns nothing (`o.r` of a number)
                    if (mlir::isa<mlir_ts::LoadOp>(op) && op->getNumResults() == 1 && !ownsHeap(op->getResult(0)))
                    {
                        return true;
                    }

                    if (!mlir::isa<mlir_ts::ExtractInterfaceThisOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::LoadOp,
                                   mlir_ts::CreateBoundFunctionOp, mlir_ts::GetThisOp, mlir_ts::GetMethodOp>(op) ||
                        op->getNumResults() != 1)
                    {
                        return false;
                    }

                    return llvm::all_of(op->getUsers(), [&](mlir::Operation *next) { return forCall(next, op->getResult(0), depth + 1); });
                };

                if (mlir::isa<mlir_ts::ExtractInterfaceThisOp, mlir_ts::InterfaceSymbolRefOp>(user) &&
                    forCall(user, viewOp.getResult(), 0))
                {
                    continue;
                }

                return;
            }

            if (view.retain && view.release && view.retain->isBeforeInBlock(view.release))
            {
                groups[root].push_back(view);
            }
        });

        for (auto &[root, views] : groups)
        {
            if (views.size() < 2)
            {
                continue;
            }

            // every view in one block, and nothing else made of the block but these views
            auto *block = views.front().view->getBlock();
            auto viewsOnly = llvm::all_of(views, [&](View &view) { return view.view->getBlock() == block; });
            forEachUse(root, [&](mlir::Operation *user, mlir::Value) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                // (the store that fills the block, and `--di`'s record of the local for the debugger,
                // which names it and keeps nothing)
                if ((storeOp && storeOp.getReference() == root) || mlir::isa<mlir_ts::DebugVariableOp>(user))
                {
                    return;
                }

                viewsOnly = viewsOnly && llvm::any_of(views, [&](View &view) {
                                return view.retain == user || view.release == user || llvm::is_contained(view.uses, user);
                            });
            });

            if (!viewsOnly)
            {
                continue;
            }

            auto *first = views.front().retain;
            auto *last = views.front().release;
            for (auto &view : views)
            {
                first = view.retain->isBeforeInBlock(first) ? view.retain : first;
                last = last->isBeforeInBlock(view.release) ? view.release : last;
            }

            // every use before the one release left
            auto before = llvm::all_of(views, [&](View &view) {
                return llvm::all_of(view.uses, [&](mlir::Operation *use) { return use->isBeforeInBlock(last); });
            });
            if (!before)
            {
                continue;
            }

            for (auto &view : views)
            {
                if (view.retain != first)
                {
                    view.retain->erase();
                }

                if (view.release != last)
                {
                    view.release->erase();
                }
            }
        }
    }

    // A string put into one tuple twice (`<[V, V]>[value, value]`, a generator's `yield [v, v]` reading its state's slot
    // twice): the tuple owns each of its fields, and its release gave the one string back twice - a double free (a
    // set's entries() under -mm=own, TSLANG 225). Each repeat is a copy of its own, as a string given a second owner
    // is. A repeat is the same value, or a read of the same place (two loads through one reference, nothing stored in
    // between). An object given twice is refused by the move checks (a use after its move) and stays so.
    static void copyRepeatedTupleStrings(mlir::Operation *function)
    {
        llvm::SmallVector<mlir_ts::CreateTupleOp> tuples;
        function->walk([&](mlir_ts::CreateTupleOp createTupleOp) { tuples.push_back(createTupleOp); });
        for (auto createTupleOp : tuples)
        {
            llvm::SmallDenseMap<mlir::Value, unsigned, 4> seen;
            for (auto &operand : createTupleOp->getOpOperands())
            {
                auto value = operand.get();
                if (!isCopyableString(value.getType()))
                {
                    continue;
                }

                auto key = value;
                if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>(); loadOp && loadOp->getBlock() == createTupleOp->getBlock())
                {
                    // (a store through the same reference between the two reads gives the second a value of its own)
                    auto storedBetween = false;
                    for (auto *op = loadOp->getNextNode(); op && op != createTupleOp.getOperation(); op = op->getNextNode())
                    {
                        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op); storeOp && storeOp.getReference() == loadOp.getReference())
                        {
                            storedBetween = true;
                        }
                    }

                    key = storedBetween ? value : loadOp.getReference();
                }

                if (seen.try_emplace(key, operand.getOperandNumber()).second)
                {
                    continue;
                }

                mlir::OpBuilder builder(createTupleOp);
                auto copy = builder.create<mlir_ts::StringCopyOp>(createTupleOp->getLoc(), value.getType(), value);
                operand.set(copy);
            }
        }
    }

    // `c.next = (c = c.next, null)` of a `let c` the analysis counted (TSLANG 227): the field is named through the
    // object `c` held, and the right side gives `c` the next node, releasing the one held - its last reference once
    // the step before cut it off. The store then released what the field held, and wrote, into the freed object (a
    // Debug CRT's heap faulted there: own_counted_list_cut_in_step). The object is held from where its field is named
    // until the field's last use in that block, as -mm=rc holds it (MLIRGen's holdFieldObjectForWrite).
    // ...and of a local or a parameter that owns its object with no count (`p.v = (p = mkK(), new V(5))`, #1391): the
    // reassignment's release of the object held, its only owner, is put after the field's last use instead - as
    // `const o = p; p = mkK()` moves it to `o`, released at the end
    void OwnershipInferencePass::holdFieldObjectsAcrossReassign()
    {
        auto isStorageRef = [](mlir::Value value) {
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(value.getType());
            return refType && mlir::isa<mlir_ts::ClassStorageType>(refType.getElementType());
        };

        // (a field of a class, an object literal, or one seen through an interface, #1407)
        llvm::SmallVector<mlir::Operation *> fields;
        getFunction()->walk([&](mlir::Operation *op) {
            // (not a base's storage: the field read through it is the one named, #1398)
            if ((mlir::isa<mlir_ts::PropertyRefOp>(op) && !isStorageRef(op->getResult(0))) ||
                mlir::isa<mlir_ts::InterfaceSymbolRefOp>(op))
            {
                fields.push_back(op);
            }
        });
        std::optional<mlir::PostDominanceInfo> postDominance;
        for (auto *propertyRefOp : fields)
        {
            // (through a base's storage to the object: `p.v` of a `v` a base class declares, #1398)
            auto object = propertyRefOp->getOperand(0);
            while (isStorageRef(object))
            {
                auto storageRef = object.getDefiningOp<mlir_ts::PropertyRefOp>();
                if (!storageRef)
                {
                    break;
                }

                object = storageRef.getObjectRef();
            }

            auto read = object;
            if (auto castOp = read.getDefiningOp<mlir_ts::CastOp>())
            {
                read = castOp.getIn();
            }

            auto loadOp = read.getDefiningOp<mlir_ts::LoadOp>();
            auto slotOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            // (or a captured local's cell, read out of the capture box in a closure: `p.v = (p = mkK(), ..)` in the closure
            // that captured `p`, #1406)
            auto cellOf = [](mlir::Value reference) {
                auto cellRead = reference ? reference.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
                auto boxField = cellRead ? cellRead.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
                auto boxType = boxField ? mlir::dyn_cast<mlir_ts::RefType>(boxField.getObjectRef().getType()) : mlir_ts::RefType();
                return boxType && mlir::isa<mlir_ts::TupleType>(boxType.getElementType()) ? boxField : mlir_ts::PropertyRefOp();
            };
            auto cell = loadOp ? cellOf(loadOp.getReference()) : mlir_ts::PropertyRefOp();
            if ((!slotOp && !cell) || !mlir::isa<mlir_ts::ClassType, mlir_ts::ObjectType, mlir_ts::InterfaceType>(object.getType()))
            {
                continue;
            }

            // (a captured local is given another value by any call, which may run a closure that assigns it: `p.v = (r(),
            // ..)` of a `const r = () => { p = mkK(); }`, #1399)
            auto counted = fn.countedValues.contains(loadOp.getReference());
            auto captured = cell || slotOp.getCaptured().value_or(false);
            // (a local that does not own: only the release of what was read from it gives the object up - the read
            // that took it, before an overwrite: `p.v = (p = mkO(), ..)` of an interface's optional field)
            auto owning = counted || cell || isOwningVariable(slotOp);
            captured &= owning;

            auto slot = loadOp.getReference();
            auto field = propertyRefOp->getResult(0);
            // (an interface's optional field is written through a place taken after the right side: what the right
            // side did is after the read of the local, #1407)
            mlir::Operation *start = propertyRefOp;
            if (propertyRefOp->hasAttr(INTERFACE_OPTIONAL_WRITE_ATTR) && loadOp->getBlock() == propertyRefOp->getBlock())
            {
                start = loadOp;
            }

            auto gives = [&](mlir::Operation *op) {
                auto found = false;
                op->walk([&](mlir::Operation *inner) {
                    // (the object's release while the field is still to be used: its owner, the read, gave it back)
                    if (auto releaseOp = mlir::dyn_cast<mlir_ts::ReleaseOp>(inner);
                        releaseOp && (releaseOp->getOperand(0) == read || releaseOp->getOperand(0) == object))
                    {
                        found = true;
                    }

                    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(inner);
                        owning && storeOp && (storeOp.getReference() == slot ||
                                    (cell && cellOf(storeOp.getReference()) &&
                                     cellOf(storeOp.getReference()).getObjectRef() == cell.getObjectRef() &&
                                     cellOf(storeOp.getReference()).getPosition() == cell.getPosition())))
                    {
                        found = true;
                    }

                    found |= captured && isCall(inner);
                });
                return found;
            };

            mlir::Operation *reassign = nullptr;
            mlir::Operation *lastUse = nullptr;
            for (auto *op = start->getNextNode(); op; op = op->getNextNode())
            {
                auto usesField = false;
                op->walk([&](mlir::Operation *inner) { usesField |= llvm::is_contained(inner->getOperands(), field); });
                if (reassign && usesField)
                {
                    lastUse = op;
                }

                if (!reassign && gives(op))
                {
                    reassign = op;
                }
            }

            // ...or in a block after this one, given another value on the way to it: in a branch of the right side
            // (`p.v = (c ? (p = mkK()) : null, ..)`, `p ??= mkK()`, #1397), or after one (`p.v = (c ? take(p) : 0, p =
            // mkK(), ..)`, #1401). Held by an extra owner, which the release on the way takes
            // (also when the field is used in a block after this one, besides: its last use is there - an optional
            // field's write past the check that it has a place, the read of `q.v ??= ..`'s result after the branch)
            auto acrossBlocks = false;
            mlir::Block *holdInBlock = nullptr;
            mlir::Block *releaseBlock = nullptr;
            auto *region = propertyRefOp->getParentRegion();
            auto *fieldBlock = propertyRefOp->getBlock();
            auto usedInOtherBlock = llvm::any_of(field.getUsers(), [&](mlir::Operation *user) {
                auto *inRegion = region->findAncestorOpInRegion(*user);
                return !inRegion || inRegion->getBlock() != fieldBlock;
            });
            if (!lastUse || usedInOtherBlock)
            {
                // the uses in other blocks: the last of them in the block that comes after all the others
                llvm::SmallVector<mlir::Operation *> uses;
                auto inRegionOnly = true;
                for (auto *user : field.getUsers())
                {
                    // (not a use in the field's own block: no reassignment there has a use after it, or the scan above
                    // found it - `p.s += (c ? (p = mkK()) : null, ..)` reads the field before the branch)
                    auto *inRegion = region->findAncestorOpInRegion(*user);
                    if (inRegion && inRegion->getBlock() == fieldBlock)
                    {
                        continue;
                    }

                    if (!inRegion)
                    {
                        inRegionOnly = false;
                        break;
                    }

                    uses.push_back(inRegion);
                }

                if (!inRegionOnly || uses.empty())
                {
                    continue;
                }

                if (!postDominance)
                {
                    postDominance.emplace(getFunction());
                }

                mlir::Block *useBlock = nullptr;
                for (auto *use : uses)
                {
                    auto *block = use->getBlock();
                    if (llvm::all_of(uses, [&](mlir::Operation *other) {
                            return postDominance->postDominates(block, other->getBlock());
                        }) &&
                        postDominance->postDominates(block, fieldBlock))
                    {
                        useBlock = block;
                        break;
                    }
                }

                // ...or, all in one block that not every way passes (`p.v ??= (p = mkK(), ..)`: the store in the branch
                // that runs the right side), held there - when the object is given up nowhere before it
                auto oneUseBlock = llvm::all_of(uses, [&](mlir::Operation *use) { return use->getBlock() == uses.front()->getBlock(); });
                if (!useBlock && oneUseBlock)
                {
                    useBlock = uses.front()->getBlock();
                    holdInBlock = useBlock;
                }

                lastUse = nullptr;
                for (auto *use : uses)
                {
                    if (use->getBlock() == useBlock && (!lastUse || lastUse->isBeforeInBlock(use)))
                    {
                        lastUse = use;
                    }
                }

                if (!useBlock || useBlock == fieldBlock || !lastUse || lastUse->hasTrait<mlir::OpTrait::IsTerminator>())
                {
                    continue;
                }

                releaseBlock = useBlock;

                // the blocks on a way from the field's to its use's
                auto reach = [](mlir::Block *from, bool forward) {
                    llvm::SmallPtrSet<mlir::Block *, 16> seen;
                    llvm::SmallVector<mlir::Block *> work{from};
                    while (!work.empty())
                    {
                        auto *block = work.pop_back_val();
                        auto next = [&](mlir::Block *other) {
                            if (seen.insert(other).second)
                            {
                                work.push_back(other);
                            }
                        };
                        if (forward)
                        {
                            llvm::for_each(block->getSuccessors(), next);
                        }
                        else
                        {
                            llvm::for_each(block->getPredecessors(), next);
                        }
                    }

                    return seen;
                };
                auto after = reach(fieldBlock, true);
                auto before = reach(useBlock, false);

                auto given = false;
                for (auto &block : *region)
                {
                    for (auto &op : block)
                    {
                        auto between = (&block == fieldBlock && start->isBeforeInBlock(&op)) ||
                                       (&block == useBlock && op.isBeforeInBlock(lastUse)) ||
                                       (&block != fieldBlock && &block != useBlock && after.contains(&block) &&
                                        before.contains(&block));
                        if (between && gives(&op))
                        {
                            given = true;
                            // (given up on the way to it: held from the field on, as the release in the block takes
                            // only that way's owner - an extra owner left on a way that does not pass it)
                            if (&block != useBlock)
                            {
                                holdInBlock = nullptr;
                            }
                        }
                    }
                }

                if (!given && !reassign)
                {
                    continue;
                }

                acrossBlocks = true;
            }

            if (!lastUse)
            {
                continue;
            }

            // (the owner's: the release right before the reassigning store gives back the object read, nothing between
            // having stored into the slot - moved to after the field's last use, as the object's own release. Not a
            // captured local's, whose cell a closure may give back)
            if (!counted && !acrossBlocks && !captured)
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(reassign);
                auto releaseSlotOp = storeOp ? mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(storeOp->getPrevNode())
                                             : mlir_ts::ReleaseSlotOp();
                if (releaseSlotOp && releaseSlotOp->getOperand(0) == slotOp.getResult())
                {
                    mlir::OpBuilder builder(propertyRefOp->getContext());
                    setInsertionPointAfterOp(builder, lastUse);
                    builder.create<mlir_ts::ReleaseOp>(propertyRefOp->getLoc(), object);
                    releaseSlotOp->erase();
                    continue;
                }
            }

            // (not a release a loop repeats, of a hold made before it: the use in the loop's header of a field named
            // before the loop, `for (const x of k.arr)`, released once a turn what was held once - no hold is made)
            if (releaseBlock && !holdInBlock)
            {
                llvm::SmallPtrSet<mlir::Block *, 16> seen;
                llvm::SmallVector<mlir::Block *> work(releaseBlock->getSuccessors().begin(), releaseBlock->getSuccessors().end());
                auto repeats = false;
                while (!work.empty() && !repeats)
                {
                    auto *block = work.pop_back_val();
                    if (block == releaseBlock)
                    {
                        repeats = true;
                        break;
                    }

                    if (block == propertyRefOp->getBlock() || !seen.insert(block).second)
                    {
                        continue;
                    }

                    work.append(block->getSuccessors().begin(), block->getSuccessors().end());
                }

                if (repeats)
                {
                    continue;
                }
            }

            // (counted ops, as the lowering takes a counted value's: markCountedRetains - one more owner of the object
            // under plain own too, which the release on the way takes instead of destroying it)
            auto unit = mlir::UnitAttr::get(&getContext());
            mlir::OpBuilder builder(propertyRefOp->getContext());
            auto *objectOp = object.getDefiningOp();
            if (holdInBlock)
            {
                builder.setInsertionPointToStart(holdInBlock);
            }
            else
            {
                builder.setInsertionPointAfter(objectOp && objectOp->getBlock() == start->getBlock() && start->isBeforeInBlock(objectOp)
                                                   ? objectOp
                                                   : start);
            }

            builder.create<mlir_ts::RetainOp>(propertyRefOp->getLoc(), object)->setAttr(OWN_COUNTED_ATTR_NAME, unit);
            setInsertionPointAfterOp(builder, lastUse);
            builder.create<mlir_ts::ReleaseOp>(propertyRefOp->getLoc(), object)->setAttr(OWN_COUNTED_ATTR_NAME, unit);
        }
    }

    bool OwnershipInferencePass::runOnFunction()
    {
        // (after the analysis has decided rc's ops: the copy is then the repeat's own reference, which nothing else gives it)
        auto copyRepeats = llvm::make_scope_exit([&]() {
            copyRepeatedTupleStrings(getFunction());
            holdFieldObjectsAcrossReassign();
        });

        // what the real run may do that the dry run did not: only where the dry run failed, so a
        // function today's analysis accepts is decided as it was
        fn = FunctionState();

        // (a function that counts keeps rc's retain of the literal, which gives it an owner of its own)
        if (!countingMode())
        {
            takeFieldsIntoLiterals();
        }

        // --own-fallback=count: what the report sites emit is seen here first. In the dry run it is
        // recorded and swallowed; in the real run an error about a counted value becomes a note of
        // its warning, and any other stays an error. Only this thread's: the pass runs on the
        // module's functions at once, and a handler is the context's.
        std::optional<mlir::ScopedDiagnosticHandler> fallbackHandler;
        auto installFallbackHandler = [&]() {
            auto thread = std::this_thread::get_id();
            fallbackHandler.emplace(&getContext(), [this, thread](mlir::Diagnostic &diag) -> mlir::LogicalResult {
                if (std::this_thread::get_id() != thread || diag.getSeverity() != mlir::DiagnosticSeverity::Error)
                {
                    return mlir::failure();
                }

                // the value the report is about: the one its `reporting()` armed, used once
                auto subject = fn.armedSubject;
                fn.armedSubject = {};

                // a refusal by design is no reason to count, and is never a counted value's note; nor, in a function
                // plain own counts for an overwrite (overwriteCounts), a report of any other shape
                if (refusingByDesign > 0 || (overwriteCounts && overwriteReport == 0))
                {
                    if (dryRun)
                    {
                        return mlir::success();
                    }

                    ++fn.uncountedErrors;
                    return mlir::failure();
                }

                RecordedDiagnostic recorded{diag.getLocation(), diag.str(), {}};
                for (auto &note : diag.getNotes())
                {
                    recorded.notes.push_back({note.getLocation(), note.str()});
                }

                if (dryRun)
                {
                    fn.dryRunCapture.push_back({subject, std::move(recorded)});
                    return mlir::success();
                }

                // only an error about a counted value (or a counted record) is that value's note
                if (auto unit = countedUnitOf(subject);
                    unit && (fn.countedValues.contains(unit) || fn.countedRecordBoxes.contains(unit.getDefiningOp()) ||
                             fn.countedUnboxedLocals.contains(unit.getDefiningOp())))
                {
                    fn.countedErrors.push_back({unit, std::move(recorded)});
                    return mlir::success();
                }

                ++fn.uncountedErrors;
                return mlir::failure();
            });
        };
        if (countingMode())
        {
            installFallbackHandler();
        }

        // the dry run (spec 22.3): does today's analysis pass as it is?
        auto dryRunFailed = false;
        {
            llvm::SetVector<mlir::Operation *> toErase;
            auto borrowed = false;
            dryRun = true;
            failures = 0;
            auto passed = analyze(toErase);
            dryRun = false;
            // (what a report signalled under the flag is not this function's failure: the real run decides)
            fn.failureSignalled = false;

            // plain own refused a borrow used after this function overwrites what it borrows from: the function is
            // run again, counting it (overwriteCounts). Nothing of this run is kept: its attributes go, and the
            // steps at the exit run in that run.
            if (!passed && !countingMode() && fn.sawOverwriteRefusal)
            {
                splitLetCandidates.clear();
                copyRepeats.release();
                return false;
            }
            // ...and with the flag, a function with copies of borrows (borrowsOnce): a probe run that takes them for borrows
            // says whether that is all it needs - nothing is counted then - else it is run again, counting them
            if (!passed && countsFallback && !copiesCounted && copiesBorrow())
            {
                toErase.clear();
                fn.dryRunCapture.clear();
                dryRun = true;
                trialRun = true;
                failures = 0;
                passed = analyze(toErase);
                trialRun = false;
                dryRun = false;
                fn.failureSignalled = false;
                if (!passed)
                {
                    splitLetCandidates.clear();
                    copyRepeats.release();
                    return false;
                }

                borrowed = true;
            }

            // The copies are judged with the dry run's facts still set: a store into a borrowing
            // closure's box, or a borrowing field's, is a borrow only by its
            // `__own_capture_borrow`, a fact of the dry run's (`run.facts`, hasFact) until the next run starts.
            // makeStringCopies erases only retains, which the dry run sets no attribute on.
            if (!passed)
            {
                // a `let` used after a call that may free what it borrows: a reference of its own (USER RULING 11-27)
                countLetsUsedAfterCalls(toErase);
                // (the shares first: a counted slot's group leaves out what a share gives it)
                markMergeShares();
                countUninitializedLets();
                collectSilentCounts();

                // a closure an adapter this compiler made captures: rc's retain before the capture kept, counted, the
                // box's extra owner of it (TSLANG 220)
                for (auto *read : fn.adapterCaptures)
                {
                    fn.countedValues.insert(countedUnitOf(read->getResult(0)));
                }

                // the values the reports name, counted where they can be (the copies leave their
                // retains alone)
                if (countingMode())
                {
                    countRefusedRecords();
                    countRefusedValues(toErase);
                }

                makeStringCopies(toErase);
                if (!fn.countedValues.empty())
                {
                    retainKeptCountedArguments();
                }

                splitBorrowingLets();
                // (after the copies, which read the dry run's erased retains)
                joinViewRetainPairs(getFunction());
            }
            else if (!borrowed)
            {
                fn.localLetCandidates.clear();
            }

            splitLetCandidates.clear();

            dryRunFailed = !passed;
        }

        // plain own: a function the repairs leave refused, where the refusal is a borrow used after this function
        // overwrites what it borrows from (countableOverwrite, seen by a probe run that classifies the borrowing `let`s
        // as the real run will), counts from here as --own-fallback=count does, those values only (overwriteCounts)
        if (!countingMode() && dryRunFailed)
        {
            llvm::SetVector<mlir::Operation *> probeErase;
            fn.sawOverwriteRefusal = false;
            auto letsBefore = fn.letsUsedAfterCalls.size();
            dryRun = true;
            trialRun = true;
            failures = 0;
            analyze(probeErase);
            trialRun = false;
            dryRun = false;
            fn.failureSignalled = false;
            fn.foldedReadsLeft.clear();
            copyTextReadsFrom(letsBefore);
            // A `let` used after a call that may free what it borrows that only this run sees: one read through a copy of
            // it the dry run took for a move (`p = p.next!; let inner = p; cut(head); inner.value` - the dry run decides no
            // borrowing copies, localBorrowingLets). It takes a reference of its own as one the dry run saw does (#1292:
            // refused, not counted as `p.value` read directly is). Not where this run saw an overwrite refused: the run again
            // with overwriteCounts counts that one itself, and a count of it here too gave the value two owners
            // (own_deferred_split_let_field_overwritten)
            if (!fn.sawOverwriteRefusal && keepBorrowingLetsFrom(letsBefore))
            {
                countLetsUsedAfterCalls(probeErase, letsBefore);
                collectSilentCounts(letsBefore, /*letsOnly=*/true);
            }
            if (fn.sawOverwriteRefusal)
            {
                overwriteCounts = true;
                installFallbackHandler();
            }
        }

        // --own-fallback=count: what the repairs left refused, seen by a second trial run, is held (holdRefusedBorrows)
        if (countingMode() && dryRunFailed)
        {
            // (the dry run's errors are plain own's: kept for a function the repairs cannot leave whole)
            fn.plainOwnErrors = fn.dryRunCapture;
            fn.dryRunCapture.clear();
            llvm::SetVector<mlir::Operation *> trialErase;
            auto letsBefore = fn.letsUsedAfterCalls.size();
            fn.sawOverwriteRefusal = false;
            dryRun = true;
            // (it sees a `let` that borrows each value it is given as the real run will: what plain own accepts
            // that way reports nothing here, and is never held)
            trialRun = true;
            auto passed = analyze(trialErase);
            trialRun = false;
            dryRun = false;
            fn.failureSignalled = false;
            // ...and a `let` used after a call that may free what it borrows that only this run sees (read through a copy
            // the dry run took for a move, #1292): a reference of its own, as plain own's probe gives it - and, as there, not
            // where an overwrite was refused, which countRefusedValues counts (a count here too: two owners)
            copyTextReadsFrom(letsBefore);
            auto letsCounted = false;
            auto sawOverwrite = fn.sawOverwriteRefusal;
            fn.sawOverwriteRefusal = false;
            if (!passed && !sawOverwrite && keepBorrowingLetsFrom(letsBefore))
            {
                auto countedBefore = fn.countedValues.size();
                countLetsUsedAfterCalls(trialErase, letsBefore);
                collectSilentCounts(letsBefore, /*letsOnly=*/true);
                letsCounted = fn.countedValues.size() > countedBefore;
            }

            // A walking `let` the trial refused, counted here, is no borrower in the real run: the trial runs again with
            // it counted, so the holds are placed by a run that decides as the real run will (a hold placed by a run
            // that disagreed with the real one crashed: the inference driver's Stage 2 experiment)
            if (!passed && (countWalkingLets() || letsCounted))
            {
                fn.dryRunCapture.clear();
                trialErase.clear();
                dryRun = true;
                trialRun = true;
                failures = 0;
                passed = analyze(trialErase);
                trialRun = false;
                dryRun = false;
                fn.failureSignalled = false;
            }

            if (!passed)
            {
                holdRefusedBorrows(trialErase);
            }

            fn.foldedReadsLeft.clear();

        }

        llvm::SetVector<mlir::Operation *> toErase;
        if (analyze(toErase))
        {
            // (its refusals are about a getter's value, never a count: they stay errors)
            ++refusingByDesign;
            releaseCellReads();
            --refusingByDesign;
        }

        if (!countingMode())
        {
            // what plain own counts itself: the `let`s countLetsUsedAfterCalls gave a count
            markCountedRetains();
            if (!functionFails)
            {
                warnSilentCounts();
            }

            return true;
        }

        markCountedRetains();
        ownCountedRecords();
        countParamCells();
        // an error nobody counted, or a failure no counted value's error explains: the function fails, and is not
        // built - its counts are not reported (a "counts this object here" beside an error that stays read as if the
        // program were built, counting)
        if (fn.uncountedErrors > 0 || (fn.failureSignalled && fn.countedErrors.empty()))
        {
            functionFails = true;
            PassWrapper::signalPassFailure();
            return true;
        }

        // A retain the real run neither erased nor counted is one lowering refuses ("ownership inference left a
        // retain behind"): the repairs left this value's ops part own's and part rc's (a read held until the exit,
        // counted alone, given to a `let` whose group cannot be counted - `let a = h.a; a = [..]`, `let [a] =
        // pair`). Not built, then, and not counted: the function gives plain own's errors, the ones the dry run
        // recorded, as a site that cannot keep its value's ops whole does.
        if (auto *left = countsFallback ? leftUncountedRetain() : nullptr)
        {
            auto &errors = fn.plainOwnErrors.empty() ? fn.dryRunCapture : fn.plainOwnErrors;
            llvm::SmallVector<std::pair<mlir::Location, std::string>> said;
            for (auto &[subject, recorded] : errors)
            {
                auto again = llvm::any_of(said, [&](auto &other) {
                    return other.first == recorded.loc && other.second == recorded.message;
                });
                if (again)
                {
                    continue;
                }

                said.push_back({recorded.loc, recorded.message});
                auto diag = mlir::emitError(recorded.loc) << TSLANG_CODE(20824) << recorded.message;
                for (auto &[noteLoc, message] : recorded.notes)
                {
                    diag.attachNote(noteLoc) << message;
                }
            }

            // (never a failure without a message: none recorded, the place the count could not be kept)
            if (said.empty())
            {
                mlir::emitError(left->getLoc()) << TSLANG_CODE(20825) << "-mm=own cannot count this value here, even with --own-fallback=count";
            }

            functionFails = true;
            PassWrapper::signalPassFailure();
            return true;
        }

        // (a lent result the trial could not hold: holdRefusedBorrows)
        if (!fn.unheldErrors.empty())
        {
            for (auto &error : fn.unheldErrors)
            {
                auto diag = mlir::emitError(error.loc) << TSLANG_CODE(20826) << error.message;
                for (auto &[noteLoc, message] : error.notes)
                {
                    diag.attachNote(noteLoc) << message;
                }
            }

            functionFails = true;
            PassWrapper::signalPassFailure();
            return true;
        }

        warnSilentCounts();
        warnCounted();
        return true;
    }

    void OwnershipInferencePass::signalPassFailure()
    {
        if (countingMode())
        {
            fn.failureSignalled = true;
            return;
        }

        functionFails = true;
        PassWrapper::signalPassFailure();
    }

    // Does nothing `value` gives - its own value, a field read out of it, a call's result that may be it - leave
    // `block` (the function, when null)? Then the last of them that uses it is collected into `last` (in `block`
    // only). A scalar is not followed: it is a copy.
    static bool staysInBlock(mlir::Value value, mlir::Block *block, mlir::Operation *&last, int depth = 0)
    {
        auto isScalar = [](mlir::Type type) {
            return mlir::isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir::IntegerType, mlir::IndexType,
                             mlir::FloatType>(type);
        };

        auto follow = [&](mlir::Value result) {
            return isScalar(result.getType()) || staysInBlock(result, block, last, depth + 1);
        };

        if (depth > 8)
        {
            return false;
        }

        for (auto *user : value.getUsers())
        {
            // --di's record of a const's value (`const x = i.item`) only names it to the debugger
            if (mlir::isa<mlir_ts::DebugVariableOp>(user))
            {
                continue;
            }

            if (block && user->getBlock() != block)
            {
                return false;
            }

            if (block && (!last || last->isBeforeInBlock(user)))
            {
                last = user;
            }

            // (the type a union holds is named by a constant, not by the value)
            if (mlir::isa<mlir_ts::LengthOfOp, mlir_ts::StringLengthOp, mlir_ts::PrintOp, mlir_ts::GetTypeInfoFromUnionOp>(user))
            {
                continue;
            }

            // what the union holds, tested to be of that type
            if (mlir::isa<mlir_ts::GetValueFromUnionOp, mlir_ts::SafeCastOp>(user) && follow(user->getResult(0)))
            {
                continue;
            }

            // a field of it: what is read from the field is borrowed from it too
            if (mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp>(user))
            {
                for (auto *refUser : user->getResult(0).getUsers())
                {
                    if (block && refUser->getBlock() != block)
                    {
                        return false;
                    }

                    if (block && last->isBeforeInBlock(refUser))
                    {
                        last = refUser;
                    }

                    auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(refUser);
                    if (!loadOp || !follow(loadOp.getResult()))
                    {
                        return false;
                    }
                }

                continue;
            }

            // a method of it (`i.item.get()`): the method bound to it, its object and its function, which only
            // the call below uses
            if (mlir::isa<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp, mlir_ts::GetThisOp,
                          mlir_ts::GetMethodOp>(user) &&
                user->getNumResults() == 1 && follow(user->getResult(0)))
            {
                continue;
            }

            // an argument, or the method called: the result may be it, or borrowed from it
            if (mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallIndirectOp>(user))
            {
                for (auto result : user->getResults())
                {
                    if (!follow(result))
                    {
                        return false;
                    }
                }

                continue;
            }

            if (mlir::isa<mlir_ts::LogicalBinaryOp, mlir_ts::ArithmeticBinaryOp, mlir_ts::CastOp>(user) &&
                user->getNumResults() == 1 && follow(user->getResult(0)))
            {
                continue;
            }

            return false;
        }

        return true;
    }

    void OwnershipInferencePass::releaseCellReads()
    {
        llvm::SmallVector<mlir_ts::LoadOp> reads;
        getFunction()->walk([&](mlir_ts::LoadOp loadOp) {
            if (loadOp->hasAttr(OWN_CELL_READ_ATTR_NAME) && isInterfaceAccessorCellRef(loadOp.getReference()))
            {
                reads.push_back(loadOp);
            }
        });

        // an exchange of a field a getter fills would call the getter for a value nothing frees
        getFunction()->walk([&](mlir_ts::SwapOp swapOp) {
            for (auto place : swapOp->getOperands())
            {
                auto refOp = place.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
                auto fieldAttr = refOp ? mlir::dyn_cast<mlir::StringAttr>(refOp.getIdentifier()) : mlir::StringAttr();
                auto filler = fieldAttr ? accessorFiller(fieldAttr.getValue()) : llvm::StringRef();
                if (!filler.empty())
                {
                    swapOp.emitError() << TSLANG_CODE(20827) << "'" << fieldAttr.getValue()
                        << "' is exchanged through an interface, and '" << filler
                        << "' fills it with a getter, whose new value -mm=own frees only where it is read";
                    signalPassFailure();
                }
            }
        });

        for (auto loadOp : reads)
        {
            mlir::OpBuilder builder(loadOp->getContext());
            auto release = [&](mlir::Operation *at) {
                auto releaseOp = builder.create<mlir_ts::ReleaseOp>(loadOp.getLoc(), loadOp.getResult());
                releaseOp->setAttr(OWN_CELL_READ_ATTR_NAME, builder.getUnitAttr());
            };

            // read as a statement of its own (`i.item;`): the getter runs, and what it made is freed at once
            if (loadOp->use_empty())
            {
                builder.setInsertionPointAfter(loadOp);
                release(loadOp);
                continue;
            }

            mlir::Operation *last = nullptr;
            if (staysInBlock(loadOp.getResult(), loadOp->getBlock(), last) && last &&
                !last->hasTrait<mlir::OpTrait::IsTerminator>())
            {
                setInsertionPointAfterOp(builder, last);
                release(last);
                continue;
            }

            // ...or put in a `let` (`let x = i.item`) that is only read, across blocks too, and nothing read
            // out of it leaves the function: freed at the function's returns, when the read reaches them all
            // and the object it reads through is a parameter's, which outlives them
            auto exits = localHeldToExits(loadOp);
            for (auto *exit : exits)
            {
                builder.setInsertionPoint(exit);
                release(exit);
            }

            // ...else a getter's new value would be lost: returned, stored, or kept where nothing frees it. Only
            // a field some class of this module fills with accessors has one; its value cannot leave its read
            auto refOp = loadOp.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
            if (!exits.empty() || !refOp)
            {
                continue;
            }

            auto fieldAttr = mlir::dyn_cast<mlir::StringAttr>(refOp.getIdentifier());
            auto filler = fieldAttr ? accessorFiller(fieldAttr.getValue()) : llvm::StringRef();
            if (!filler.empty())
            {
                loadOp.emitError() << TSLANG_CODE(20827) << "'"
                    << fieldAttr.getValue() << "' is read through an interface, and '" << filler
                    << "' fills it with a getter, whose new value -mm=own frees only where it is read: it cannot "
                       "be returned, kept or outlive its block; read the field where it is used";
                signalPassFailure();
            }
        }
    }

    llvm::StringRef OwnershipInferencePass::accessorFiller(llvm::StringRef field)
    {
        // the cell of a class's accessors for an interface's field: `<class>.<interface>..vtbl.<field>.accessor`
        auto suffix = (llvm::Twine(".") + field + ".accessor").str();
        auto module = getFunction()->getParentOfType<mlir::ModuleOp>();
        llvm::StringRef found;
        // Only the module's own operations, which no function's pass changes: this pass runs on the
        // module's functions at once, on several threads, and module.walk went into the bodies of
        // the functions the other threads were putting releases in and erasing reads from. It read a
        // list as it was relinked, and the compiler ended with an access violation about once in
        // 500 runs (test/tester/own/own_field_chain_let.ts).
        for (auto &moduleOp : *module.getBody())
        {
            auto globalOp = mlir::dyn_cast<mlir_ts::GlobalOp>(&moduleOp);
            if (!globalOp)
            {
                continue;
            }

            auto name = globalOp.getSymName();
            auto vtbl = name.find("..vtbl.");
            if (vtbl != llvm::StringRef::npos && name.ends_with(suffix) && vtbl + 6 + suffix.size() == name.size())
            {
                // the class: up to the interface's name
                auto head = name.take_front(vtbl);
                found = head.take_front(head.rfind('.') == llvm::StringRef::npos ? head.size() : head.rfind('.'));
                break;
            }
        }

        return found;
    }

    llvm::SmallVector<mlir::Operation *> OwnershipInferencePass::localHeldToExits(mlir_ts::LoadOp read)
    {
        auto result = read.getResult();
        auto varOp = result.hasOneUse() ? mlir::dyn_cast<mlir_ts::VariableOp>(*result.getUsers().begin()) : mlir_ts::VariableOp();
        if (!varOp || varOp.getInitializer() != result || varOp.getCaptured().value_or(false))
        {
            return {};
        }

        // only read, and what is read stays in the function
        for (auto *user : varOp->getUsers())
        {
            mlir::Operation *ignored = nullptr;
            auto slotRead = mlir::dyn_cast<mlir_ts::LoadOp>(user);
            if (!mlir::isa<mlir_ts::DebugVariableOp>(user) &&
                (!slotRead || !staysInBlock(slotRead.getResult(), /*block=*/nullptr, ignored)))
            {
                return {};
            }
        }

        // read through a parameter: `i.item` of an interface parameter `i`
        auto refOp = read.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
        auto objectRead = refOp ? refOp->getOperand(0).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        auto objectSlot = objectRead ? objectRead.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto index = -1;
        if (!objectSlot || !isParameterSlot(objectSlot, index))
        {
            return {};
        }

        // every return, after the read
        auto f = getFunction();
        mlir::DominanceInfo dominanceInfo(f);
        llvm::SmallVector<mlir::Operation *> exits;
        auto all = true;
        f.walk([&](mlir_ts::ReturnInternalOp returnOp) {
            exits.push_back(returnOp);
            all = all && dominanceInfo.properlyDominates(read.getOperation(), returnOp.getOperation());
        });

        return all ? exits : llvm::SmallVector<mlir::Operation *>();
    }

    bool OwnershipInferencePass::analyze(llvm::SetVector<mlir::Operation *> &toErase)
    {
        // (keyed by op: the repairs between the runs insert and erase ops)
        fn.overwriteChecks.clear();
        fn.blockIndex.clear();
        fn.reachableFrom.clear();
        fn.successorsOf.clear();
        auto f = getFunction();
        mlir::DominanceInfo dominanceInfo(f);
        dominance = &dominanceInfo;
        // it is this call's: nothing after it (the copies, the next run) may read it
        auto dominanceGone = llvm::make_scope_exit([&]() { dominance = nullptr; });

        resetFunctionState();

        // first: whether a closure borrows what it captures changes what its box's stores are
        classifyClosures();
        classifyLiteralCaptures();
        classifyStateBoxes();
        classifyBorrowingFields();
        // ...and whether an object literal borrows what its fields hold (spec 32)
        classifyRecords();
        // ...and whether a class instance kept nowhere borrows what its constructor stored (TSLANG 228)
        classifyBorrowingObjects();
        // ...and whether an array given to a rest parameter takes its elements (spec 49)
        classifyArgumentArrays();
        // ...and whether an array literal in a local only borrows its elements (TSLANG 55)
        classifyLocalBorrowingArrays();
        classifyArrayViews();
        classifyBorrowingBoxes();
        // ...and whether a `let` given reads of owning locals borrows each of them
        classifyLocalBorrowingLets();
        // a kept parameter the body may not move on every path is released at its exits (spec 33)
        releaseKeptParamsAtExits();
        auto exitReleasesGone = llvm::make_scope_exit([&]() {
            // the dry run changes nothing: what it put in goes again
            if (dryRun)
            {
                for (auto *release : exitReleases)
                {
                    toErase.remove(release);
                    release->erase();
                }
            }

            exitReleases.clear();
        });

        FunctionOps ops;
        // what the walk refuses is a shape (a handle in an owning union, a cell, `delete`, a parameter
        // assigned, an Opaque or @weak store), never a value with a retain to keep: no count explains it
        ++refusingByDesign;
        collectOwnershipOps(ops, toErase);
        --refusingByDesign;
        auto proven = checkOwnershipOps(ops, toErase);

        Receivers slotReceivers;
        Receivers paramReceivers;
        decideRetains(ops, proven, slotReceivers, paramReceivers, toErase);
        giveKeptArguments(ops, slotReceivers, paramReceivers);

        for (auto &entry : slotReceivers)
        {
            SubjectScope subject(*this, entry.first);
            decideSlot(entry.first, entry.second, toErase);
        }

        for (auto &entry : paramReceivers)
        {
            SubjectScope subject(*this, entry.first);
            decideParam(entry.first, entry.second, toErase);
        }

        decideClosures(toErase);
        decideCells();
        checkBorrowedReads();
        checkBoundedResults();
        ++refusingByDesign;
        checkRestTakes();
        checkCannotShare();
        --refusingByDesign;
        checkBorrowingRecords();
        checkRecordResults();
        checkLetHolders(toErase);
        toErase.insert(run.fieldBorrowReleases.begin(), run.fieldBorrowReleases.end());

        if (dryRun)
        {
            return failures == 0;
        }

        // a handle's retains and releases are rc's, and stay (spec 23.2); but not the release of a
        // yielded field's old value: the yield gave the state's count to the caller, who owns the
        // record `next` returns and releases it; nor the retain for a box that borrows what it holds:
        // that box gives nothing back
        // ...nor the release of a fresh handle stored into a record literal that moves (recordRetainOf:
        // `const o = { w: new WeakRef(n) }`, `return { s: new Shared(k) }`): rc's retain of the record
        // is erased as the move, so the handle's count moved in with it, and the record's release
        // gives it back; the temporary's release would give it back twice
        llvm::SmallPtrSet<mlir::Operation *, 4> movedHandleReleases;
        getFunction().walk([&](mlir_ts::ReleaseOp releaseOp) {
            auto value = releaseOp.getReference();
            if (!isHandle(value))
            {
                return;
            }

            for (auto *user : value.getUsers())
            {
                auto *retain = recordRetainOfStore(user);
                if (retain && toErase.contains(retain))
                {
                    movedHandleReleases.insert(releaseOp);
                    return;
                }
            }
        });

        toErase.remove_if([&](mlir::Operation *op) {
            auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op);
            return touchesHandle(op) && !(releaseSlotOp && isYieldedField(releaseSlotOp.getSlot())) && !run.captureRetains.contains(op) &&
                   !movedHandleReleases.contains(op);
        });
        toErase.insert(movedHandleReleases.begin(), movedHandleReleases.end());
        keepCountedOps(toErase);
        placeEdgeReleases();
        // what owns nothing gives nothing back, wherever the moves put its releases (spec 36)
        dropUnboxedRecordCounts(toErase);
        // a select of two fresh values moved both into what it selected: the other is released where
        // rc's retain of the selected one was - the point the moves were checked from, after which
        // nothing uses either - chosen by the same condition the other way round
        for (auto *op : run.selectMoves)
        {
            auto selectOp = mlir::cast<mlir::arith::SelectOp>(op);
            auto *retain = selectRetainOf(selectOp, selectOp.getTrueValue());
            mlir::OpBuilder builder(selectOp->getContext());
            if (retain)
            {
                builder.setInsertionPoint(retain);
            }
            else
            {
                builder.setInsertionPointAfter(selectOp);
            }

            auto notSelected = builder.create<mlir::arith::SelectOp>(selectOp.getLoc(), selectOp.getCondition(),
                                                                      selectOp.getFalseValue(), selectOp.getTrueValue());
            builder.create<mlir_ts::ReleaseOp>(selectOp.getLoc(), notSelected.getResult());
        }

        // (what the steps after keepCountedOps put in, too)
        if (!fn.countedValues.empty())
        {
            // a borrowing record's retain of a held value goes too: the record takes nothing (keptForCounted)
            for (auto *op : run.fieldBorrowRetains)
            {
                if (touchesCounted(op) && fn.heldUnits.contains(countedUnitOfOp(op)))
                {
                    toErase.insert(op);
                }
            }

            toErase.remove_if([&](mlir::Operation *op) { return keptForCounted(op); });
            // (once what stays is known)
            addLentResultCounts(toErase);
        }

        for (auto *op : toErase)
        {
            op->erase();
        }

        stripFacts();
        return true;
    }

    // A release of a field's old value made by this function's own assignment (`a.next = null`, rc's ReleaseSlot right
    // before the store) that a local borrow outlives (`let q = a; q = q.next; a.next = null; q.i`): the borrow is
    // counted (overwriteCounts) when the release runs at most once (no loop round it), the new value is a fresh one,
    // the function has one exit and no `try` - the conditions the deferred release it replaces had (USER RULING
    // 2026-12-10); anywhere else it stays an error
    bool OwnershipInferencePass::countableOverwrite(mlir::Operation *end)
    {
        auto releaseSlotOp = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(end);
        auto storeOp = releaseSlotOp ? mlir::dyn_cast_or_null<mlir_ts::StoreOp>(end->getNextNode()) : mlir_ts::StoreOp();
        if (!storeOp || storeOp.getReference() != releaseSlotOp.getSlot() ||
            !releaseSlotOp.getSlot().getDefiningOp<mlir_ts::PropertyRefOp>())
        {
            return false;
        }

        auto &body = getFunction().getFunctionBody();
        if (body.findAncestorOpInRegion(*end) != end)
        {
            return false;
        }

        // the new value is a fresh one (`null`, a literal, `new C()`), or a local only ever given one: a value read
        // out of memory may be part of the old value (`this.head = h.next`), which the exit's release would free with
        // it and which own moves out of the old value - a later read of `h.next` would see null
        std::function<bool(mlir::Value, int)> fresh = [&](mlir::Value value, int depth) {
            while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
            {
                value = castOp.getIn();
            }

            value = rootOf(value);
            auto *def = value.getDefiningOp();
            if (!def || depth > 4 || mlir::isa<mlir::CallOpInterface>(def) || mlir::isa<mlir_ts::InvokeOp>(def))
            {
                return false;
            }

            auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(def);
            if (!loadOp)
            {
                return true;
            }

            auto varOp = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            if (!varOp || varOp.getCaptured().value_or(false) || (varOp.getInitializer() && !fresh(varOp.getInitializer(), depth + 1)))
            {
                return false;
            }

            return llvm::all_of(varOp->getUsers(), [&](mlir::Operation *user) {
                auto store = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                return mlir::isa<mlir_ts::LoadOp>(user) || (store && store.getReference() == varOp.getResult() &&
                                                             fresh(store.getValue(), depth + 1));
            });
        };
        // ...or it was taken out of the old value first: `const h = this.head; this.head = h.next;` empties `h.next` before the
        // store, or gives what it holds an owner where `h` is held (ts.TakeOutOfField), and `const t = h.next; h.next = null;
        // this.head = t;` hands it over (#2872)
        auto takenOut = [&]() {
            auto loadOp = rootOf(storeOp.getValue()).getDefiningOp<mlir_ts::LoadOp>();
            FieldTake splice;
            FieldTake refilled;
            mlir::Operation *refill = nullptr;
            return loadOp && ((splicedFieldTakeOf(loadOp, splice) && splice.taker == storeOp) ||
                              (refilledFieldTakeOf(loadOp, storeOp, refilled, refill) && refill->isBeforeInBlock(end)));
        };
        if (!fresh(storeOp.getValue(), 0) && !takenOut())
        {
            return false;
        }

        // once: its block is on no cycle
        auto *start = end->getBlock();
        llvm::SmallVector<mlir::Block *> work(start->getSuccessors().begin(), start->getSuccessors().end());
        llvm::SmallPtrSet<mlir::Block *, 16> seen;
        while (!work.empty())
        {
            auto *block = work.pop_back_val();
            if (block == start)
            {
                return false;
            }

            if (seen.insert(block).second)
            {
                work.append(block->getSuccessors().begin(), block->getSuccessors().end());
            }
        }

        auto exits = 0;
        auto tries = false;
        getFunction().walk([&](mlir::Operation *op) {
            exits += mlir::isa<mlir_ts::ReturnInternalOp>(op) ? 1 : 0;
            tries = tries || mlir::isa<mlir_ts::InvokeOp, mlir_ts::LandingPadOp>(op);
        });
        return exits > 0 && !tries;
    }

    void OwnershipInferencePass::resetFunctionState()
    {
        auto f = getFunction();
        run = RunState();
        // the stores that take a value out of the object their place holds, for every walk of this
        // function to see (never another function's: its operations are gone, their addresses reused)
        f->walk([&](mlir_ts::LoadOp loadOp) {
            FieldTake take;
            if (splicedFieldTakeOf(loadOp, take))
            {
                run.splicedTakers.insert(take.taker);
            }
        });
        run.returnsBorrowOf = resultBorrows(f);
        run.returnsRecordOf = isRecordResult(f) ? resultBorrowsAll(f) : llvm::SmallVector<int>();
    }

    // A store of a value that owns a block into a parameter's own slot: the function's argument, which no local
    // that owns what it holds took over (MLIRGen's mlirGenFunctionOwnAssignedParams makes one only of a string or a
    // Shared<T> parameter). Another parameter's value may go there: the caller holds both for the whole call.
    static bool assignsParameter(mlir_ts::StoreOp storeOp)
    {
        auto isParameterSlot = [](mlir_ts::VariableOp slot) {
            auto argument = slot ? mlir::dyn_cast_or_null<mlir::BlockArgument>(slot.getInitializer()) : nullptr;
            return slot && !isOwningVariable(slot) && argument && argument.getOwner()->isEntryBlock() &&
                   mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp());
        };

        if (!isParameterSlot(storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()) || !ownsHeap(storeOp.getValue()))
        {
            return false;
        }

        auto value = storeOp.getValue();
        while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
        {
            value = castOp.getIn();
        }

        auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
        return !loadOp || !isParameterSlot(loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>());
    }

    void OwnershipInferencePass::collectOwnershipOps(FunctionOps &ops, llvm::SetVector<mlir::Operation *> &toErase)
    {
        auto f = getFunction();
        // A view of a block is that block: the candidate is always the root.
        f.walk([&](mlir::Operation *op) {
            // A handle put into a union with a member that owns a block of its own: counting the
            // union would count that member's single-owner block, and not counting it would lose
            // the handle's count (spec 23.2).
            reportHandleInOwningUnion(op);

            // A handle's retains and releases are rc's, counted, and nobody's to decide (spec 23.2).
            // An overwrite of a field or an element that holds one is still a drop: the old handle
            // may be the last, and its payload goes with it.
            if (touchesHandle(op) && !mlir::isa<mlir_ts::ReleaseSlotOp>(op))
            {
                return;
            }

            // ...nor a counted value's (--own-fallback=count): rc's, and they stay
            if (!dryRun && touchesCounted(op))
            {
                return;
            }

            if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(op))
            {
                ops.retains.push_back(op);
                ops.candidates.insert(rootOf(retainOp.getReference()));
            }
            else if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
            {
                ops.retains.push_back(op);
            }
            else if (auto releaseOp = mlir::dyn_cast<mlir_ts::ReleaseOp>(op))
            {
                ops.candidates.insert(rootOf(releaseOp.getReference()));
            }
            else if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(op))
            {
                if (varOp.getInitializer() && isOwningVariable(varOp) && !isHandle(varOp.getInitializer()))
                {
                    ops.candidates.insert(rootOf(varOp.getInitializer()));
                }
            }
            else if (mlir::isa<mlir_ts::RetainCellOp>(op))
            {
                // a box taking a cell: a closure that borrows it (decideClosures) claimed it
                if (!run.captureRetains.contains(op) && reporting())
                {
                    op->emitError() << TSLANG_CODE(20828) << "closures that capture a variable are not supported by -mm=own here yet";
                    signalPassFailure();
                }
            }
            else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
                     storeOp && assignsParameter(storeOp) &&
                     !countsParamCell(storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()))
            {
                // A parameter's slot given another value: the slot owns nothing, so the value is neither
                // taken from its owner nor retained, and the owner frees it - `p = n; n = mk()` left `p`
                // reading freed memory. Reported where a retain for it would have been, but there is none.
                if (reporting())
                {
                    // a parameter's name is known only from its debug location (--di)
                    auto name = varName(storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>());
                    if (name == "this value")
                    {
                        op->emitError() << TSLANG_CODE(20829) << "a parameter cannot be assigned under -mm=own yet";
                    }
                    else
                    {
                        op->emitError() << TSLANG_CODE(20783) << "'" << name << "' is a parameter and cannot be assigned under -mm=own yet";
                    }

                    signalPassFailure();
                }
            }
            else if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(op);
                     castOp && mlir::isa<mlir_ts::OpaqueType>(castOp.getType()) && ownsHeap(castOp.getIn()))
            {
                // `<Opaque>new Item()`: an Opaque only borrows, so a temporary nothing else holds would be
                // freed under it (spec 92). A `const` or a local holding the object owns it. Only an
                // Opaque that is kept - stored in a field or a variable - outlives the statement: one
                // given straight to a call (a bound method's `this`, a generic's argument) is read while
                // the temporary is still alive. A scalar boxed into `any` (`<Opaque><any>0`) holds no object.
                std::function<bool(mlir::Value)> storedValue = [&](mlir::Value value) {
                    return llvm::any_of(value.getUsers(), [&](mlir::Operation *user) {
                        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
                            return storeOp.getValue() == value;
                        if (mlir::isa<mlir_ts::CastOp, mlir_ts::OptionalValueOp>(user))
                            return storedValue(user->getResult(0));
                        return mlir::isa<mlir_ts::VariableOp>(user);
                    });
                };
                auto stored = storedValue(castOp.getResult());
                auto *def = rootOf(castOp.getIn()).getDefiningOp();
                if (stored && !mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getIn().getType()) && def &&
                    isFresh(rootOf(castOp.getIn())) && !def->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) &&
                    llvm::none_of(def->getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::VariableOp>(user); }) &&
                    reporting())
                {
                    op->emitError() << TSLANG_CODE(20830) << "an Opaque only borrows what it points at, and nothing else keeps this object under "
                                  "-mm=own: keep the object in a variable first";
                    signalPassFailure();
                }
            }
            else if (auto weakRefNewOp = mlir::dyn_cast<mlir_ts::WeakRefNewOp>(op);
                     weakRefNewOp && weakRefNewOp.getWeakField())
            {
                // a @weak field owns nothing (spec 93): a new object written to it, which nothing else
                // holds, would be freed at once and leave the field pointing at a tombstone
                std::function<bool(mlir::Value, unsigned)> newUnheld = [&](mlir::Value value, unsigned depth) -> bool {
                    // `= null`: casts of a null or undefined constant
                    auto *source = value.getDefiningOp();
                    while (source && mlir::isa<mlir_ts::CastOp, mlir_ts::ValueOrDefaultOp, mlir_ts::ValueOp>(source) &&
                           source->getNumOperands() > 0)
                    {
                        source = source->getOperand(0).getDefiningOp();
                    }

                    auto target = rootOf(value);
                    // `cond ? new Node() : p`: what either arm gives, merged into a block argument
                    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(target))
                    {
                        auto *block = argument.getOwner();
                        if (block->isEntryBlock() || depth > 8)
                        {
                            return false;
                        }

                        for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
                        {
                            auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
                            if (!branchOp)
                            {
                                continue;
                            }

                            auto operands = branchOp.getSuccessorOperands(predecessor.getSuccessorIndex());
                            if (argument.getArgNumber() < operands.getProducedOperandCount())
                            {
                                continue;
                            }

                            if (auto incoming = operands[argument.getArgNumber()]; incoming && newUnheld(incoming, depth + 1))
                            {
                                return true;
                            }
                        }

                        return false;
                    }

                    auto *def = target.getDefiningOp();
                    if (!def)
                    {
                        return false;
                    }

                    // the same, before the conditional is flattened into blocks
                    if (auto ifOp = mlir::dyn_cast<mlir_ts::IfOp>(def))
                    {
                        auto index = mlir::cast<mlir::OpResult>(target).getResultNumber();
                        for (auto &region : ifOp->getRegions())
                        {
                            for (auto &block : region)
                            {
                                auto resultOp = mlir::dyn_cast_or_null<mlir_ts::ResultOp>(block.getTerminator());
                                if (resultOp && index < resultOp->getNumOperands() &&
                                    newUnheld(resultOp->getOperand(index), depth + 1))
                                {
                                    return true;
                                }
                            }
                        }

                        return false;
                    }

                    auto isNull = mlir::isa_and_nonnull<mlir_ts::NullOp, mlir_ts::UndefOp, mlir_ts::OptionalUndefOp>(source);
                    // a read of a variable, a parameter or a field has an owner: that place; so does a value a
                    // `const` holds (declare() names its defining op)
                    auto isRead = mlir::isa_and_nonnull<mlir_ts::LoadOp>(source) || nameAt(def->getLoc()) != "this value";
                    return !isNull && !isRead && ownsHeap(target) && isFresh(target) &&
                           !def->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) &&
                           llvm::none_of(def->getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::VariableOp>(user); });
                };

                if (newUnheld(weakRefNewOp.getTarget(), 0) && reporting())
                {
                    op->emitError() << TSLANG_CODE(20831) << ("the @" WEAK_DECORATOR " field '")
                        << weakFieldShortName(weakRefNewOp.getWeakField().value_or(""))
                        << "' cannot own a new object; it would be freed at once";
                    signalPassFailure();
                }
            }
            else if (auto deleteOp = mlir::dyn_cast<mlir_ts::DeleteOp>(op))
            {
                // MLIRGen makes one only for a box of a number (`new (TypeOf<1>)()`): nothing counts it, and
                // the delete frees it outright, as under rc
                if (!mlir::isa<mlir_ts::ValueRefType>(deleteOp.getReference().getType()) && reporting())
                {
                    op->emitError() << TSLANG_CODE(20832) << "'delete' is not supported by -mm=own yet";
                    signalPassFailure();
                }
            }
            else if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(op))
            {
                // a yield's read of a field that only yields (OWN_YIELDED_FIELDS_ATTR_NAME) takes
                // the value out: fresh, not a borrow of the state
                // nor is a keeper's element, which no release frees (OWN_KEEPER_READ_ATTR_NAME)
                if (placeReadOf(loadOp.getResult()) && !loadOp->hasAttr(OWN_FRESH_RESULT_ATTR_NAME) &&
                    !loadOp->hasAttr(OWN_KEEPER_READ_ATTR_NAME))
                {
                    ops.placeReads.push_back(loadOp);
                }
                else if (isGlobalRead(loadOp))
                {
                    ops.globalReads.push_back(loadOp);
                }
            }
            else if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op); releaseSlotOp && isYieldedField(releaseSlotOp.getSlot()))
            {
                // what the field held was yielded, the caller's now
                toErase.insert(op);
                return;
            }
            else if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                // an overwrite of a field or an element, or an assignment to a captured variable or
                // a global (spec 29: the global may hold what `this` or a parameter is)
                auto slot = releaseSlotOp.getSlot();
                // a fill of an empty field frees nothing (TSLANG 47, the signature pass's verdict)
                if (!releasesNothing(releaseSlotOp) && !releaseSlotOp->hasAttr(OWN_FILL_ATTR_NAME) &&
                    (isPlace(slot) || isCellVariable(slot) || isLoadedCell(slot) || slot.getDefiningOp<mlir_ts::AddressOfOp>()))
                {
                    run.drops.push_back(op);
                }
            }
            else if (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(op) || growsOnly(op))
            {
                // through a handle, it may move the elements another handle's borrow reads (spec 23.3)
                if (reachesSharedValue(op->getOperand(0)))
                {
                    run.drops.push_back(op);
                }
            }
            else if (mlir::isa<mlir_ts::SwapOp>(op))
            {
                // an exchange of two places, which moves their values (spec 42)
                run.drops.push_back(op);
            }
            else if (mlir::isa<mlir_ts::WeakRefDerefOp>(op))
            {
                // the object a WeakRef refers to: a borrow of a place nobody here knows, which anything
                // that may free an object of its type ends (spec 84)
                ops.placeReads.push_back(op);
            }
            else if (mlir::isa<mlir_ts::ArrayPopOp, mlir_ts::ArrayShiftOp, mlir_ts::ArraySpliceOp,
                               mlir_ts::SetLengthOfOp>(op) ||
                     isCall(op))
            {
                run.drops.push_back(op);
                if (op->getNumResults() == 1 && placeReadOf(op->getResult(0)) == op)
                {
                    ops.placeReads.push_back(op);
                }

                if (!ownedParams(op).empty())
                {
                    ops.keepingCalls.push_back(op);
                }
            }

            for (auto result : op->getResults())
            {
                if (!isView(op) && isFresh(result) && ownsHeap(result) && !isHandle(result))
                {
                    ops.candidates.insert(result);
                }
            }
        });
    }

    llvm::DenseSet<mlir::Value> OwnershipInferencePass::checkOwnershipOps(const FunctionOps &ops, llvm::SetVector<mlir::Operation *> &toErase)
    {
        // Every value gets the owner check, fresh or not: rc can hand a value it did not make to
        // two consuming declarations without a single retain (the result of an indirect call
        // taken by `let b = a; let c = a;`). Only a fresh value's retains can be erased.
        llvm::DenseSet<mlir::Value> proven;
        for (auto value : ops.candidates)
        {
            // a tuple that owns nothing has no owner to find: copies of it are free, and what it
            // borrows bounds every use of it (spec 36)
            if (auto flow = unboxedRecordFlow(value); flow == UnboxedFlow::Unboxed || flow == UnboxedFlow::Counted)
            {
                continue;
            }

            SubjectScope subject(*this, value);
            if (checkValueMoves(value, toErase) && isFresh(value))
            {
                proven.insert(value);
            }
        }

        for (auto read : ops.placeReads)
        {
            // a counted read keeps rc's ops: nothing to decide (nor the result of a call lending a counted one back)
            if (!dryRun && read->getNumResults() == 1 &&
                (fn.countedValues.contains(countedUnitOf(read->getResult(0))) ||
                 (isCall(read) && fn.countedValues.contains(countedUnitOf(lentRootOf(read->getResult(0)))))))
            {
                // ...but the call lends it back with no count of its own (`B.add(st)` returning `this`, a borrow the
                // callee's own body gives without a retain): rc's release of its result, for the count an rc callee
                // would have given, has none to give back - kept, it freed the counted object one release early
                // (TSLANG 240: `const B = this.B; B.add(st); B.add(st)` crashed)
                if (isCall(read) && !fn.countedValues.contains(countedUnitOf(read->getResult(0))))
                {
                    for (auto *user : read->getResult(0).getUsers())
                    {
                        if (mlir::isa<mlir_ts::ReleaseOp>(user))
                        {
                            toErase.insert(user);
                        }
                    }
                }

                continue;
            }

            SubjectScope subject(*this, read->getNumResults() == 1 ? read->getResult(0) : mlir::Value());
            checkPlaceRead(read, toErase);
        }

        for (auto read : ops.globalReads)
        {
            // (a `const` folded into a global's read, counted by the repair: countLetsUsedAfterCalls)
            if (!dryRun && fn.countedValues.contains(countedUnitOf(read.getResult())))
            {
                continue;
            }

            SubjectScope subject(*this, read.getResult());
            checkGlobalRead(read);
        }

        checkArgumentsAssigned();
        if (!dryRun)
        {
            refuseGlobalArgumentsLent();
        }

        return proven;
    }

    void OwnershipInferencePass::decideRetains(const FunctionOps &ops, const llvm::DenseSet<mlir::Value> &proven, Receivers &slotReceivers,
                       Receivers &paramReceivers, llvm::SetVector<mlir::Operation *> &toErase)
    {
        // What is proven loses its retains; any other retain is a second reference nobody
        // proved safe - of a loaded value, a parameter, an unknown producer, or of a fresh value
        // whose own check was reported above.
        // Receivers of each owning local are decided together: one may move it, but where there
        // are several, each borrows it, since a borrow pins its owner.
        for (auto *op : ops.retains)
        {
            SubjectScope subject(*this, countedUnitOfOp(op));
            if (touchesHandle(op))
            {
                continue;
            }

            if (run.captureRetains.contains(op))
            {
                continue; // a borrowing box's copy of a value: decideClosures decides it
            }

            if (run.fieldBorrowRetains.contains(op))
            {
                toErase.insert(op); // a borrowing field's: it takes nothing
                continue;
            }

            if (run.mergeBorrowRetains.contains(op))
            {
                continue; // a `let` that borrows a merge: borrowsThroughMerge erased it
            }

            if (op->hasAttr(OWN_MERGE_SHARE_ATTR_NAME))
            {
                continue; // a merge's share of a borrow: kept (markMergeShares)
            }

            if (toErase.contains(op))
            {
                continue; // decided already: a `let` that borrows a field of a record (checkValueMoves)
            }

            // a tuple that owns nothing takes nothing (spec 36)
            if (auto value = retainedValue(op); value && unboxedRecordFlow(value) == UnboxedFlow::Unboxed)
            {
                toErase.insert(op);
                continue;
            }

            // ...and one --own-fallback=count counts as rc's record keeps rc's retains (countRefusedRecords)
            if (auto value = retainedValue(op); value && unboxedRecordFlow(value) == UnboxedFlow::Counted)
            {
                continue;
            }

            // a retain of what holds no block takes nothing: a union's number payload made into
            // another union is a view of the union it came from, but a number all the way
            if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(op); retainOp && holdsNoBlock(retainOp.getReference()))
            {
                toErase.insert(op);
                continue;
            }

            auto value = retainedValue(op);
            if (value && proven.contains(value))
            {
                toErase.insert(op);
                continue;
            }

            // (not a keeper's element, which is no place read: immortal, decided below)
            if (value && placeReadOf(value) && !isKeptForGood(value))
            {
                continue; // a read out of a container: checkPlaceRead decided it
            }

            // rc's reference for what keeps a parameter this function keeps
            if (auto load = value ? keptParamLoadOf(value) : mlir_ts::LoadOp())
            {
                paramReceivers[load.getReference()].push_back({op, value, load});
                continue;
            }

            // rc's reference for the caller, on a parameter this function returns a borrow of
            // (not the copy put in a closure's box, `p.setCb(() => p.x)` of a function that also returns `p.a`: the
            // box owns it, and the parameter's value is the caller's - decided as any other capture of it, below)
            // (MLIRGen's mlirGenRetainCaptured reads the slot again for the box's field, at the retain's location)
            auto isBoxFill = [&](mlir::Operation *user, mlir::Value stored) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto propertyRefOp = storeOp && storeOp.getValue() == stored
                                         ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                         : mlir_ts::PropertyRefOp();
                return propertyRefOp && closureOfBox(propertyRefOp.getObjectRef()) && user->getLoc() == op->getLoc();
            };
            auto retainedRead = value ? value.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
            auto fillsBox = retainedRead && llvm::any_of(retainedRead.getReference().getUsers(), [&](mlir::Operation *user) {
                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                return loadOp && llvm::any_of(loadOp->getUsers(), [&](mlir::Operation *fill) {
                           return isBoxFill(fill, loadOp.getResult());
                       });
            });
            if (value && !fillsBox && run.returnsBorrowOf >= 0 && borrowedParam(value) == run.returnsBorrowOf)
            {
                if (run.returnedParams.insert(value).second)
                {
                    checkReturnedParam(value, toErase);
                }

                continue;
            }

            if (auto load = value ? slotLoadOf(value) : mlir_ts::LoadOp())
            {
                slotReceivers[load.getReference()].push_back({op, value, load});
                continue;
            }

            // `return kept` of an owning captured local, its last use (#1432): the value moves out of the cell
            if (value && movesOutOfCell(op, value))
            {
                toErase.insert(op);
                continue;
            }

            // a `let` declared from a read of an owning captured local (`const s = xs` of an `xs` a closure reads, #1427):
            // it borrows the cell's value, as it would the local's - until the cell may stop holding it
            if (auto borrower = value && mlir::isa<mlir_ts::RetainSlotOp>(op) ? borrowerOf(op) : mlir_ts::VariableOp())
            {
                auto cellRead = rootOf(value).getDefiningOp<mlir_ts::LoadOp>();
                auto cell = cellRead ? cellRead.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                if (auto ends = cell ? capturedCellEnds(cell) : std::nullopt)
                {
                    // (a refused borrow is reported there)
                    borrowWith(borrower, op, *ends, varName(cell), toErase);
                    continue;
                }
            }

            // a `let` declared from a merge of owning locals (TSLANG 58): it borrows each of them;
            // and one that only borrows, assigned a merge (`qq = r && q`)
            mlir::Operation *from = nullptr;
            if (auto argument = value ? mlir::dyn_cast<mlir::BlockArgument>(rootOf(value)) : mlir::BlockArgument();
                argument && ((mlir::isa<mlir_ts::RetainSlotOp>(op) && borrowerOf(op)) || localBorrowerOf(op, from)))
            {
                llvm::SmallVector<mlir_ts::LoadOp> loads;
                if (slotLoadsOfMerge(argument, loads) && !loads.empty())
                {
                    run.mergedSlotRetains.insert(op);
                    llvm::SmallPtrSet<mlir::Value, 4> slots;
                    for (auto load : loads)
                    {
                        if (slots.insert(load.getReference()).second)
                        {
                            slotReceivers[load.getReference()].push_back({op, value, load});
                        }
                    }

                    continue;
                }
            }

            if (value && isReadOutOfException(value))
            {
                toErase.insert(op);
                continue;
            }

            if (value && holdsConstantsOrMoves(value))
            {
                // the reads of owning `let`s stored into its fields move out of them, at this retain
                for (auto load : recordSlotLoads(value))
                {
                    slotReceivers[load.getReference()].push_back({op, load.getResult(), load});
                }

                // ...and the reads of parameters this function keeps, as rc's reference for the record
                // (spec 95)
                for (auto load : recordSlotLoads(value, /*keptParams=*/true))
                {
                    paramReceivers[load.getReference()].push_back({op, load.getResult(), load});
                }

                toErase.insert(op);
                continue;
            }

            // data nothing owns (isConstantData): a number or null in a union, a function, a
            // literal, a tuple of literals. A slot's retain is decided on its initializer, so only
            // where the slot still holds it.
            if (value && isConstantData(value) && (mlir::isa<mlir_ts::RetainOp>(op) || slotHoldsInitializerAt(op)))
            {
                toErase.insert(op);
                continue;
            }

            // an immortal global's value (spec 25): owned by no one, so returned, stored or kept
            // as often as it is read, and its releases skip it
            if (value && (isImmortalGlobalRead(value) || isKeptForGood(value)) &&
                (mlir::isa<mlir_ts::RetainOp>(op) || slotHoldsInitializerAt(op)))
            {
                toErase.insert(op);
                continue;
            }

            // a merge of what nothing owns (`first ? shared : other` of immortal globals,
            // `c ? 1 : "one"`): it owns nothing either
            if (value && (mlir::isa<mlir_ts::RetainOp>(op) || slotHoldsInitializerAt(op)) && mergeOwnsNothing(value))
            {
                toErase.insert(op);
                continue;
            }

            // an array a spread builds, read into the owning local it is made for, or returned
            if (value && mlir::isa<mlir_ts::RetainSlotOp>(op) && isBuiltArrayRead(op, value))
            {
                toErase.insert(op);
                continue;
            }

            if (value && mlir::isa<mlir_ts::RetainOp>(op) && isBuiltArrayReturned(op, value))
            {
                toErase.insert(op);
                continue;
            }

            if (!value || isFresh(value) == false)
            {
                reportSecondReference(op);
            }
        }
    }

    void OwnershipInferencePass::giveKeptArguments(const FunctionOps &ops, Receivers &slotReceivers, Receivers &paramReceivers)
    {
        // An argument a callee keeps moves into the call (spec 2.4): out of an owning local or a
        // parameter this function keeps, like any other taker; a fresh value is decided with the
        // other takers of it, a read out of a container by its own check. Anything else is not
        // this function's to give.
        for (auto *call : ops.keepingCalls)
        {
            auto args = callArgs(call);
            for (auto index : ownedParams(call))
            {
                // a handle given to a callee that keeps it is a counted copy (spec 23.2)
                if (static_cast<size_t>(index) >= args.size() || holdsNoBlock(args[index]) ||
                    isImmortalLiteral(args[index]) || isHandle(args[index]) ||
                    (!dryRun && fn.countedValues.contains(countedUnitOf(args[index]))))
                {
                    continue;
                }

                auto arg = args[index];
                // lent to a borrowing object's constructor, which the object borrows (TSLANG 228): nothing moves
                if (auto found = run.borrowingObjectCalls.find(call);
                    found != run.borrowingObjectCalls.end() && llvm::is_contained(found->second->borrowedArgs, arg))
                {
                    continue;
                }

                SubjectScope subject(*this, arg);
                auto root = rootOf(arg);
                if (auto load = slotLoadOf(arg))
                {
                    slotReceivers[load.getReference()].push_back({call, root, load});
                }
                else if (auto load = keptParamLoadOf(arg))
                {
                    paramReceivers[load.getReference()].push_back({call, root, load});
                }
                else if (!isFresh(root) && !placeReadOf(root))
                {
                    // a string read out of a parameter this function only borrows: the callee takes a
                    // copy (spec 22), as it does of one read out of a place (callCopies). The adapter
                    // that calls a callback declaring fewer parameters (`(v) => names.push(v)`) passes
                    // its parameters on so, once the callbacks passed in its place disagree on them.
                    // The dry run still fails here: its failure is what makes the copies, and the real
                    // run then finds a fresh copy given
                    auto loadOp = arg.getDefiningOp<mlir_ts::LoadOp>();
                    auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                    auto position = -1;
                    if (dryRun && varOp && isParameterSlot(varOp, position) && copiesInto(call, arg))
                    {
                        run.callCopies.push_back({loadOp, call});
                    }
                    reportGivenNotOwned(call, arg);
                }
            }
        }
    }

    void OwnershipInferencePass::stripFacts()
    {
        run.returnedParams.clear();
        getFunction().walk([](mlir::Operation *op) {
            // what each call moves, for UnwindReleasePass, which no longer knows its callee's facts: a value only lent
            // to a call in a `finally` is still the frame's to give back when the exception leaves through it (#1302)
            if (isCall(op))
            {
                // (a call through a function value says nothing of its result, but an array that takes it gives it back)
                auto isTakenByArray = [&]() {
                    return !directCallee(op) && resultBorrows(op) < 0 && !takenOutOfBorrowedRest(op) && op->getResult(0).hasOneUse()
                           && mlir::isa<mlir_ts::CreateArrayOp, mlir_ts::ArrayPushOp>(*op->getResult(0).user_begin());
                };
                if (op->getNumResults() == 1 && (isFresh(op->getResult(0)) || isTakenByArray()))
                {
                    op->setAttr(op->hasAttr(OWNED_RESULT_NAMED_CALL_ATTR_NAME) ? OWN_FRESH_CALL_ATTR_NAME : OWN_FRESH_TEMPORARY_ATTR_NAME,
                                mlir::UnitAttr::get(op->getContext()));
                }

                auto args = callArgs(op);
                llvm::SmallVector<int32_t> moved;
                auto known = true;
                for (auto index : ownedParams(op))
                {
                    if (index < 0 || static_cast<size_t>(index) >= args.size())
                    {
                        // not an operand of the call: left unmarked, as moving anything
                        known = false;
                        break;
                    }

                    moved.push_back(static_cast<int32_t>(args.getBeginOperandIndex()) + index);
                }

                if (known)
                {
                    op->setAttr(OWN_CALL_MOVES_ATTR_NAME, mlir::DenseI32ArrayAttr::get(op->getContext(), moved));
                }
            }

            for (auto *name : {OWN_PARAMS_ATTR_NAME, OWN_CAPTURED_ARGS_ATTR_NAME, OWN_PARAMS_RELEASED_ATTR_NAME, OWN_RESULT_BORROWS_ATTR_NAME,
                               OWN_RESULT_PLACES_ATTR_NAME,
                               OWN_RESULT_RECORD_ATTR_NAME, OWN_RESULT_RECORD_UNBOXED_ATTR_NAME,
                               OWN_RECORD_UNBOXED_FIELDS_ATTR_NAME, OWN_RECORD_TEMPORARY_ATTR_NAME,
                               OWN_NO_DROPS_ATTR_NAME, OWN_DROP_FIELDS_ATTR_NAME, OWN_DROP_FIELD_OWNERS_ATTR_NAME, OWN_DROP_FIELD_CLASSES_ATTR_NAME,
                               OWN_FACTS_LOST_ATTR_NAME,
                               OWN_OVERRIDABLE_CALL_ATTR_NAME, OWN_OVERRIDABLE_VIA_ATTR_NAME, OWN_FILL_ATTR_NAME,
                               OWN_FRESH_RESULT_ATTR_NAME, OWN_USED_PLACES_ATTR_NAME, OWN_USED_OWNERS_ATTR_NAME, OWN_REACHES_OUTSIDE_ATTR_NAME,
                               OWN_ASSIGNS_CAPTURES_ATTR_NAME,
                               OWN_RESULT_BOUNDED_ATTR_NAME, OWN_STATE_BORROW_ATTR_NAME, OWN_GENERATOR_MAKER_ATTR_NAME,
                               OWN_CAPTURE_BORROW_ATTR_NAME, OWN_BORROWING_ARRAY_ATTR_NAME,
                               OWN_BORROWING_BOX_ATTR_NAME})
            {
                op->removeAttr(name);
            }
        });
    }

    bool OwnershipInferencePass::mergeOwnsNothing(mlir::Value value, unsigned depth)
    {
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(rootOf(value));
        if (!argument || argument.getOwner()->isEntryBlock() || depth > 8)
        {
            return false;
        }

        auto *block = argument.getOwner();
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

            auto root = rootOf(incoming);
            if (mlir::isa<mlir::BlockArgument>(root))
            {
                if (!mergeOwnsNothing(root, depth + 1))
                {
                    return false;
                }

                continue;
            }

            if (!(isConstantData(incoming) || isConstantData(root) || isImmortalGlobalRead(root) || isImmortalLiteral(root)))
            {
                return false;
            }
        }

        return true;
    }

    bool OwnershipInferencePass::reporting()
    {
        if (quiet)
        {
            return false;
        }

        // the report is about the value the running check is about (fallbackHandler takes it)
        fn.armedSubject = fn.reportSubject;
        if (dryRun)
        {
            ++failures;
            // with --own-fallback=count the dry run's report is emitted and recorded (dryRunCapture),
            // never shown: what it names may be counted
            return countingMode();
        }

        return true;
    }

    bool OwnershipInferencePass::reportingUncounted()
    {
        auto result = reporting();
        fn.armedSubject = {};
        return result;
    }

    // A fact a run decides about an op: in the real run, the op's attribute, for good; in a dry or trial run, an entry of
    // `run.facts` only, so the IR stays the function's own - gone when the next run starts (`run = RunState()`), after
    // the repairs between the runs have read it.
    void OwnershipInferencePass::setAttrTracked(mlir::Operation *op, llvm::StringRef name)
    {
        auto attrName = mlir::StringAttr::get(&getContext(), name);
        if (dryRun)
        {
            run.facts.insert({op, attrName.getAsOpaquePointer()});
            return;
        }

        op->setAttr(attrName, mlir::UnitAttr::get(&getContext()));
    }

    bool OwnershipInferencePass::hasFact(mlir::Operation *op, llvm::StringRef name) const
    {
        auto attrName = mlir::StringAttr::get(op->getContext(), name);
        return op->hasAttr(attrName) || run.facts.contains({op, attrName.getAsOpaquePointer()});
    }

    llvm::SmallVector<mlir::Operation *> OwnershipInferencePass::otherKeepersOf(mlir::Operation *call, mlir::Value value)
    {
        // (an invoke too: the callee takes the count on entry, and its own cleanup gives it back if it throws)
        llvm::SmallVector<mlir::Operation *> keepers;
        getFunction()->walk([&](mlir::Operation *op) {
            if (op == call || !isCall(op))
            {
                return;
            }

            auto args = callArgs(op);
            size_t given = 0;
            for (auto index : ownedParams(op))
            {
                given += static_cast<size_t>(index) < args.size() && args[index] == value ? 1 : 0;
            }

            size_t retained = 0;
            for (auto *prev = op->getPrevNode(); prev && mlir::isa<mlir_ts::RetainOp>(prev); prev = prev->getPrevNode())
            {
                retained += prev->getOperand(0) == value ? 1 : 0;
            }

            for (auto i = retained; i < given; ++i)
            {
                keepers.push_back(op);
            }
        });

        return keepers;
    }

    void OwnershipInferencePass::makeStringCopies(const llvm::SetVector<mlir::Operation *> &erased)
    {
        llvm::SmallVector<mlir::Operation *> retains;
        getFunction()->walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op) && !erased.contains(op) &&
                !run.captureRetains.contains(op) && !run.fieldBorrowRetains.contains(op))
            {
                retains.push_back(op);
            }
        });

        for (auto *retain : retains)
        {
            // a counted value keeps its retains (countRefusedValues)
            if (touchesCounted(retain))
            {
                continue;
            }

            copyForRetain(retain);
        }

        // a text chosen from what others own, given to an object literal's field (`{ b: t ?? "none" }` of a parameter `t`):
        // rc retains nothing for the merge, the literal's retain is all there is - the field takes a copy (#2849)
        llvm::SmallVector<mlir_ts::StoreOp> chosenFields;
        getFunction()->walk([&](mlir_ts::StoreOp storeOp) {
            auto value = storeOp.getValue();
            auto propertyRefOp = storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
            auto record = propertyRefOp ? propertyRefOp->getOperand(0).getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
            if (record && argument && !argument.getOwner()->isEntryBlock() &&
                mlir::isa<mlir_ts::StringType, mlir_ts::UnionType, mlir_ts::OptionalType>(value.getType()) &&
                recordRetainOf(record) && !ownedFieldValue(value) &&
                llvm::none_of(value.getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(user); }))
            {
                chosenFields.push_back(storeOp);
            }
        });

        for (auto storeOp : chosenFields)
        {
            mlir::OpBuilder builder(storeOp);
            auto value = storeOp.getValue();
            if (!mlir::isa<mlir_ts::StringType>(value.getType()))
            {
                // (a text or null: copied where a branch brings it, when every other brings null or a number)
                llvm::SmallVector<mlir::Operation *> wraps;
                auto *block = value.getParentBlock();
                auto known = value.hasOneUse();
                for (auto predecessor = block->pred_begin(); known && predecessor != block->pred_end(); ++predecessor)
                {
                    auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
                    auto incoming = branchOp ? branchOp.getSuccessorOperands(predecessor.getSuccessorIndex())
                                                   [mlir::cast<mlir::BlockArgument>(value).getArgNumber()]
                                             : mlir::Value();
                    auto *wrap = incoming ? incoming.getDefiningOp() : nullptr;
                    if (mlir::isa_and_nonnull<mlir_ts::NullOp, mlir_ts::UndefOp, mlir_ts::OptionalUndefOp>(wrap))
                    {
                        continue;
                    }

                    known = mlir::isa_and_nonnull<mlir_ts::CastOp, mlir_ts::OptionalValueOp, mlir_ts::CreateUnionInstanceOp>(wrap) &&
                            wrap->hasOneUse();
                    if (known && mlir::isa<mlir_ts::StringType>(wrap->getOperand(0).getType()))
                    {
                        wraps.push_back(wrap);
                    }
                    else if (known)
                    {
                        known = mlir::isa_and_nonnull<mlir_ts::NullOp, mlir_ts::UndefOp>(wrap->getOperand(0).getDefiningOp()) ||
                                holdsNoBlock(wrap->getResult(0));
                    }
                }

                for (auto *wrap : known ? wraps : llvm::SmallVector<mlir::Operation *>())
                {
                    auto text = wrap->getOperand(0);
                    if (!isFresh(rootOf(text)))
                    {
                        builder.setInsertionPoint(wrap);
                        wrap->setOperand(0, builder.create<mlir_ts::StringCopyOp>(wrap->getLoc(), text.getType(), text));
                    }
                }

                continue;
            }

            storeOp.getValueMutable().assign(builder.create<mlir_ts::StringCopyOp>(storeOp->getLoc(), value.getType(), value));
        }

        // --own-fallback=count: a counted `let` lent to a call and given a new value before the call takes it - rc's
        // retain of the value read, right after the read, and its release after the call (unless the callee keeps it)
        // (per read: a call may be given the `let` twice, `f(n, n, (n = ...))`, each read its own; a read given to a kept
        // parameter gives that count to the callee - one for each - and one given to a borrowing parameter is given back)
        llvm::DenseSet<std::pair<mlir::Operation *, mlir::Value>> givenCounts;
        for (auto [read, call, value] : fn.reassignedArguments)
        {
            if (!fn.countedValues.contains(countedUnitOf(value)) || !givenCounts.insert({call, value}).second)
            {
                continue;
            }

            auto args = callArgs(call);
            auto owned = ownedParams(call);
            size_t keptCount = 0;
            auto borrowed = false;
            for (auto [index, arg] : llvm::enumerate(args))
            {
                if (rootOf(arg) != value)
                {
                    continue;
                }

                if (llvm::is_contained(owned, static_cast<int32_t>(index)))
                {
                    ++keptCount;
                }
                else
                {
                    borrowed = true;
                }
            }

            fn.countedReassignedArguments.insert({call, value});
            fn.reassignedKeptCounts[{call, rootOf(value)}] += keptCount;
            auto counted = mlir::UnitAttr::get(&getContext());
            mlir::OpBuilder builder(read);
            setInsertionPointAfterOp(builder, read);
            for (size_t i = 0; i < keptCount + (borrowed ? 1 : 0); ++i)
            {
                builder.create<mlir_ts::RetainOp>(read->getLoc(), value)->setAttr(OWN_COUNTED_ATTR_NAME, counted);
            }

            if (borrowed)
            {
                mlir::OpBuilder after(call);
                setInsertionPointAfterOp(after, call);
                after.create<mlir_ts::ReleaseOp>(call->getLoc(), value)->setAttr(OWN_COUNTED_ATTR_NAME, counted);
            }
        }

        // (the calls already given a count of the value: otherKeepersOf, or listed twice)
        llvm::DenseSet<std::pair<mlir::Operation *, mlir::Value>> countedCopies;
        for (auto [read, call] : run.callCopies)
        {
            auto value = read->getResult(0);
            if (countedCopies.contains({call, value}))
            {
                continue;
            }

            // a counted read is given a count of its own, as a handle is (--own-fallback=count), through
            // the view the call is given too; any other read that cannot be copied stays the dry run's
            // error
            auto counted = fn.countedValues.contains(countedUnitOf(value)) &&
                           llvm::any_of(call->getOperands(), [&](mlir::Value operand) { return rootOf(operand) == value; });
            // (the result of calls lending a counted read back, `ys.push(id(xs[0]))`: the keeper's count is the read's,
            // marked counted here - the facts that say the result is a lent one are gone by markCountedRetains)
            auto lentCounted = !counted && isCall(read) && fn.countedValues.contains(countedUnitOf(lentRootOf(value))) &&
                               llvm::is_contained(call->getOperands(), value);
            counted = counted || lentCounted;
            auto markLent = [&](mlir::Operation *retain) {
                if (lentCounted)
                {
                    retain->setAttr(OWN_COUNTED_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
                }
            };
            if (!counted && !llvm::is_contained(call->getOperands(), value))
            {
                continue;
            }

            if (countsFallback && !counted && !isHandle(value) && !isCopyableValueAt(call, value.getType()))
            {
                continue;
            }

            // the place owns the copy, or a count of a handle's of its own (spec 23.2)
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(call))
            {
                mlir::OpBuilder builder(storeOp);
                // (the result of a call that lends it, `b.s = id(xs[0])`, is copied or counted where the call made it: a
                // store into a field gives back what the field held first, which may be what the result borrows)
                if (isCall(read))
                {
                    setInsertionPointAfterOp(builder, read);
                }

                if (isHandle(value) || counted)
                {
                    markLent(builder.create<mlir_ts::RetainOp>(storeOp->getLoc(), value));
                    continue;
                }

                auto copy = builder.create<mlir_ts::StringCopyOp>(storeOp->getLoc(), value.getType(), value);
                storeOp.getValueMutable().assign(copy);
                continue;
            }

            // ...an array a push or an unshift fills: it keeps the copy, as a place does, or the count of a counted
            // value (an object a call lent, `ys.push(id(xs[0]))` with --own-fallback=count) - made where the call made it
            if (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(call) && (isHandle(value) || counted))
            {
                mlir::OpBuilder builder(call);
                if (isCall(read))
                {
                    setInsertionPointAfterOp(builder, read);
                }

                markLent(builder.create<mlir_ts::RetainOp>(call->getLoc(), value));
                continue;
            }

            if (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(call))
            {
                mlir::OpBuilder builder(call);
                if (isCall(read))
                {
                    setInsertionPointAfterOp(builder, read);
                }

                auto copy = builder.create<mlir_ts::StringCopyOp>(call->getLoc(), value.getType(), value);
                for (auto &operand : call->getOpOperands())
                {
                    if (operand.get() == value)
                    {
                        operand.set(copy);
                    }
                }

                continue;
            }

            // a callee that keeps it takes the copy; else it is released after the call
            auto args = callArgs(call);
            auto kept = llvm::any_of(ownedParams(call), [&](int32_t index) {
                return static_cast<size_t>(index) < args.size() && (args[index] == value || (counted && rootOf(args[index]) == value));
            });

            mlir::OpBuilder builder(call);
            // a handle: a count of its own for the call, given back after it (spec 50); a counted value
            // the same
            if (isHandle(value) || counted)
            {
                // (once: the same read and call may be listed twice, found through the call and the read - a second
                // count leaked the object, `const n = g(k.n); f(n)` of an `f` that keeps it)
                countedCopies.insert({call, value});
                markLent(builder.create<mlir_ts::RetainOp>(call->getLoc(), value));
                if (!kept)
                {
                    setInsertionPointAfterOp(builder, call);
                    builder.create<mlir_ts::ReleaseOp>(call->getLoc(), value);
                }
                else if (counted)
                {
                    // ...and so does each other call that keeps it. The read is found kept by one call only, and
                    // counted, nothing checks it after: a `finally` is built twice, for the normal way out and the
                    // unwinding one, and the callee of the other copy released a count it was never given (mm_fuzz
                    // --classes --own-fallback 760261); one in a `try` inside it is an invoke, which is never the one found
                    for (auto *copy : otherKeepersOf(call, value))
                    {
                        countedCopies.insert({copy, value});
                        mlir::OpBuilder copyBuilder(copy);
                        markLent(copyBuilder.create<mlir_ts::RetainOp>(copy->getLoc(), value));
                    }
                }

                continue;
            }

            auto copy = builder.create<mlir_ts::StringCopyOp>(call->getLoc(), value.getType(), value);
            for (auto &operand : call->getOpOperands())
            {
                if (operand.get() == value)
                {
                    operand.set(copy);
                }
            }

            if (!kept)
            {
                setInsertionPointAfterOp(builder, call);
                builder.create<mlir_ts::ReleaseOp>(call->getLoc(), copy);
            }
        }
    }

    bool OwnershipInferencePass::borrowsKnownParam(mlir::Value value)
    {
        auto param = borrowedParam(value);
        return param >= 0 && (llvm::is_contained(ownedParams(getFunction()), param) || param == run.returnsBorrowOf);
    }

    bool OwnershipInferencePass::mayBeReturned(mlir_ts::VariableOp varOp)
    {
        llvm::SmallVector<mlir::Value> slots{varOp.getResult()};
        llvm::SmallPtrSet<mlir::Value, 4> seen{varOp.getResult()};
        while (!slots.empty())
        {
            auto slot = slots.pop_back_val();
            for (auto *user : slot.getUsers())
            {
                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                if (!loadOp)
                {
                    continue;
                }

                auto returned = false;
                forEachUse(loadOp.getResult(), [&](mlir::Operation *loadUser, mlir::Value used) {
                    if (mlir::isa<mlir_ts::ReturnInternalOp>(loadUser))
                    {
                        returned = true;
                        return;
                    }

                    mlir::Value other;
                    if (auto otherVar = mlir::dyn_cast<mlir_ts::VariableOp>(loadUser))
                    {
                        other = otherVar.getResult();
                    }
                    else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(loadUser);
                             storeOp && storeOp.getValue() == used && storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>())
                    {
                        other = storeOp.getReference();
                    }

                    if (other && seen.insert(other).second)
                    {
                        slots.push_back(other);
                    }
                });

                if (returned)
                {
                    return true;
                }
            }
        }

        return false;
    }

    bool OwnershipInferencePass::isForDroppedMerge(mlir::Operation *retain)
    {
        auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(retain);
        if (!retainOp || !isCopyableString(retainOp.getReference().getType()))
        {
            return false;
        }

        auto value = retainOp.getReference();
        auto merged = mergedValuesOf(retain->getBlock()->getTerminator(), value);
        return !merged.empty() && llvm::all_of(merged, [](mlir::Value argument) {
            return llvm::any_of(argument.getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::ReleaseOp>(user); });
        });
    }

    bool OwnershipInferencePass::isForMergeBeforeGiven(mlir::Operation *retain)
    {
        auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(retain);
        if (!retainOp || !isCopyableString(retainOp.getReference().getType()))
        {
            return false;
        }

        auto value = retainOp.getReference();
        auto load = keptParamLoadOf(value);
        if (!load || mergedValuesOf(retain->getBlock()->getTerminator(), value).empty())
        {
            return false;
        }

        return llvm::any_of(load.getReference().getUsers(), [&](mlir::Operation *user) {
            auto otherRead = mlir::dyn_cast<mlir_ts::LoadOp>(user);
            return otherRead && otherRead != load && llvm::any_of(otherRead->getUsers(), [&](mlir::Operation *otherRetain) {
                return mlir::isa<mlir_ts::RetainOp>(otherRetain) &&
                       reachableAfter(retain, otherRetain, llvm::ArrayRef<mlir::Operation *>{});
            });
        });
    }

    bool OwnershipInferencePass::copyForRetain(mlir::Operation *retain)
    {
        // `let x = v`: the local starts from a copy
        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(retain))
        {
            auto varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
            // (one declared in a `try` stands in front of it, with no value: the store there gives it its value, #2669)
            auto declaredBy = varOp && !varOp.getInitializer() ? slotDeclarationStore(retain) : mlir_ts::StoreOp();
            auto init = declaredBy ? declaredBy.getValue() : varOp ? varOp.getInitializer() : mlir::Value();
            if (!init || !isCopyableValueAt(varOp, init.getType()) || isCellVariable(varOp.getResult()))
            {
                return false;
            }

            // a read of the parameter the result borrows, into a local that is not returned (a swap's
            // `let v = this[i]` in a function that returns `this`): a copy, as any read is
            if (borrowsKnownParam(init) &&
                !(borrowedParam(init) == run.returnsBorrowOf &&
                  !llvm::is_contained(ownedParams(getFunction()), run.returnsBorrowOf) && !mayBeReturned(varOp)))
            {
                return false;
            }

            mlir::OpBuilder builder(declaredBy ? declaredBy.getOperation() : varOp.getOperation());
            auto copy = builder.create<mlir_ts::StringCopyOp>(varOp.getLoc(), init.getType(), init);
            if (declaredBy)
            {
                declaredBy.getValueMutable().assign(copy);
            }
            else
            {
                varOp.getInitializerMutable().assign(copy);
            }

            retain->erase();
            return true;
        }

        auto retainOp = mlir::cast<mlir_ts::RetainOp>(retain);
        auto value = retainOp.getReference();
        if (copyIntoTuple(retainOp))
        {
            return true;
        }

        if (!isCopyableValueAt(retain, value.getType()))
        {
            return false;
        }

        // the one use rc retained it for. Of several (`f(s); f(s)` boxing `s` into `any` twice), the
        // first after the retain in its block: rc retains each beside the use it takes it for.
        mlir::OpOperand *taking = nullptr;
        mlir::OpOperand *nearest = nullptr;
        auto several = false;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(user) || isBorrow(user, used))
            {
                return;
            }

            for (auto &operand : user->getOpOperands())
            {
                if (operand.get() == used)
                {
                    several = several || taking;
                    taking = &operand;
                    if (user->getBlock() == retain->getBlock() && retain->isBeforeInBlock(user) &&
                        (!nearest || user->isBeforeInBlock(nearest->getOwner())))
                    {
                        nearest = &operand;
                    }
                }
            }
        });

        if (several)
        {
            taking = nearest;
            several = false;
        }

        if (!taking || several || !isCopyableValueAt(retain, taking->get().getType()))
        {
            return false;
        }

        // A read of a parameter this function owns, or of the one its result borrows, stays what it
        // is: the borrow it returns, or the parameter's own. Stored into an element or a field
        // (`this[t] = this[s]` in a function that returns `this`) it is a copy, as any read is; not
        // into a local, which may be what is returned. And given to a merge that is given back here, a text chosen or a
        // new one that is only read (`print(x); return x;` of an `x: string | number`, #2843).
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(taking->getOwner());
        auto intoPlace = storeOp && storeOp.getValue() == taking->get() &&
                         mlir::isa_and_nonnull<mlir_ts::ElementRefOp, mlir_ts::PropertyRefOp>(storeOp.getReference().getDefiningOp());
        if (borrowsKnownParam(value) && !isForDroppedMerge(retain) && !isForMergeBeforeGiven(retain) &&
            !(intoPlace && borrowedParam(value) == run.returnsBorrowOf &&
              !llvm::is_contained(ownedParams(getFunction()), run.returnsBorrowOf)))
        {
            return false;
        }

        // only a retain in the use's block: a copy made elsewhere (rc's birth retain, after the
        // producer) has no owner on a path that does not reach the use; rc retains for the use
        // beside it too
        if (taking->getOwner()->getBlock() != retain->getBlock())
        {
            return false;
        }

        // made where rc took its reference: a store releases what it overwrites first, and that may
        // be the very string (`b.s = b.s`), or one the analysis cannot tell from it (`b.s = a.s`)
        auto *at = taking->getOwner();
        auto *def = taking->get().getDefiningOp();
        if (taking->get() == value || (def && def->getBlock() == retain->getBlock() && def->isBeforeInBlock(retain)))
        {
            // the use reads the copy, so the retain must come before it
            if (!retain->isBeforeInBlock(taking->getOwner()))
            {
                return false;
            }

            at = retain;
        }

        mlir::OpBuilder builder(at);
        auto copy = builder.create<mlir_ts::StringCopyOp>(retain->getLoc(), taking->get().getType(), taking->get());
        taking->set(copy);
        retain->erase();
        return true;
    }

    bool OwnershipInferencePass::copyIntoTuple(mlir_ts::RetainOp retainOp)
    {
        // `[s, n]` of a borrowed string: rc retains the tuple, which retains the string in it. The
        // tuple starts from a copy instead, which is its own (spec 22). A handle in it takes a count
        // of its own, which own leaves to rc (spec 23.2): `[key, shared]`. Only when strings and
        // handles are all it holds blocks of: a borrowed object in it cannot be copied.
        auto createTupleOp = retainOp.getReference().getDefiningOp<mlir_ts::CreateTupleOp>();
        if (!createTupleOp || createTupleOp->getBlock() != retainOp->getBlock() ||
            !createTupleOp->isBeforeInBlock(retainOp))
        {
            return false;
        }

        llvm::SmallVector<mlir::OpOperand *> borrowed;
        llvm::SmallVector<mlir::Value> handles;
        for (auto &operand : createTupleOp->getOpOperands())
        {
            auto field = operand.get();
            if (holdsNoBlock(field) || isConstantData(field) || isFresh(rootOf(field)))
            {
                continue;
            }

            if (isHandle(field))
            {
                handles.push_back(field);
                continue;
            }

            if (!isCopyableValueAt(retainOp, field.getType()) || borrowsKnownParam(field))
            {
                return false;
            }

            borrowed.push_back(&operand);
        }

        if (borrowed.empty() && handles.empty())
        {
            return false;
        }

        mlir::OpBuilder builder(createTupleOp);
        for (auto *operand : borrowed)
        {
            operand->set(builder.create<mlir_ts::StringCopyOp>(retainOp->getLoc(), operand->get().getType(), operand->get()));
        }

        builder.setInsertionPoint(retainOp);
        for (auto handle : handles)
        {
            builder.create<mlir_ts::RetainOp>(retainOp->getLoc(), handle);
        }

        retainOp->erase();
        return true;
    }

    mlir::Value OwnershipInferencePass::countedUnitOf(mlir::Value value)
    {
        if (!value)
        {
            return {};
        }

        auto root = rootOf(value);
        if (auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>())
        {
            if (auto varOp = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>())
            {
                return varOp.getResult();
            }
        }

        return root;
    }

    mlir::Value OwnershipInferencePass::countedUnitOfOp(mlir::Operation *op)
    {
        if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(op))
        {
            return countedUnitOf(op->getOperand(0));
        }

        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
        {
            return retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>() ? retainSlotOp.getSlot() : mlir::Value();
        }

        if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
        {
            return releaseSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>() ? releaseSlotOp.getSlot() : mlir::Value();
        }

        return {};
    }

    bool OwnershipInferencePass::touchesCounted(mlir::Operation *op)
    {
        if (fn.countedValues.empty())
        {
            return false;
        }

        auto unit = countedUnitOfOp(op);
        return unit && fn.countedValues.contains(unit);
    }

    mlir::Value OwnershipInferencePass::lentRootOf(mlir::Value value)
    {
        // through each call that hands back a borrow of one argument, to what the first of them was given
        auto current = rootOf(value);
        for (auto depth = 0; depth < 8; ++depth)
        {
            auto *lender = current.getDefiningOp();
            if (!lender || !isCall(lender) || lender->getNumResults() != 1 || isRecordResult(lender))
            {
                break;
            }

            // Only a call that hands back the argument itself (`id(x)`, OWN_RESULT_ITSELF_ATTR_NAME): its result is
            // that value. One that lends a part of it (`k.cur` returning `this.arr[0]`, `k.at(i)`) hands back another
            // object: taken for the counted `k`, it was left out of own's checks as `k` is, and a call that replaced
            // `k.arr` freed it while it was still used (mm_fuzz --deep, --own-fallback).
            if (!lender->hasAttr(OWN_RESULT_ITSELF_ATTR_NAME))
            {
                break;
            }

            auto borrows = resultBorrowsAll(lender);
            auto args = callArgs(lender);
            if (borrows.size() != 1 || borrows.front() < 0 || static_cast<size_t>(borrows.front()) >= args.size())
            {
                break;
            }

            current = rootOf(args[borrows.front()]);
        }

        return current;
    }

    // A block an array literal makes (`[i, 1]`), or the copy of a constant array a literal of constants makes (`[0, 1]`):
    // rc makes it at zero, and the retain of the local it declares takes its count. Own's literal has its owner already.
    static bool arrayLiteral(mlir::Value value)
    {
        if (auto createArrayOp = value.getDefiningOp<mlir_ts::CreateArrayOp>())
        {
            return !createArrayOp->hasAttr(STACK_ALLOC_ATTR_NAME);
        }

        auto castOp = value.getDefiningOp<mlir_ts::CastOp>();
        return castOp && mlir::isa<mlir_ts::ConstArrayType>(castOp.getIn().getType()) &&
               mlir::isa<mlir_ts::ArrayType>(castOp.getType());
    }

    // rc's retain of a local declared from an array literal, right where it is declared (`initUnit`, its initializer's
    // counted unit, the literal, given to nothing else): the one rc op a counted local so declared does not keep
    // (keepCountedOps). None for a local declared otherwise, or when rc placed the retain elsewhere.
    static mlir::Operation *literalDeclarationRetain(mlir_ts::VariableOp varOp, mlir::Value initUnit)
    {
        auto init = varOp.getInitializer();
        // ...and a string made here (`let s = "s" + i`, a number made a string): rc makes it at zero too, and retains it
        // right before the local it declares; own's string has its owner already. Not a call's result: its callee
        // retained it for the return, its first count under rc.
        auto *stringDef = init && init == initUnit && mlir::isa<mlir_ts::StringType>(init.getType()) ? init.getDefiningOp() : nullptr;
        if (stringDef && stringDef->hasAttr(OWNED_RESULT_ATTR_NAME) && mlir::isa<mlir_ts::ArithmeticBinaryOp, mlir_ts::CastOp>(stringDef))
        {
            auto *previous = varOp->getPrevNode();
            auto retainOp = previous ? mlir::dyn_cast<mlir_ts::RetainOp>(previous) : mlir_ts::RetainOp();
            auto onlyThose = llvm::all_of(init.getUsers(), [&](mlir::Operation *user) { return user == previous || user == varOp; });
            return retainOp && retainOp.getReference() == init && onlyThose ? previous : nullptr;
        }

        if (!init || !initUnit || !init.hasOneUse() || !initUnit.hasOneUse() || !arrayLiteral(initUnit))
        {
            return nullptr;
        }

        auto *next = varOp->getNextNode();
        auto retainSlotOp = next ? mlir::dyn_cast<mlir_ts::RetainSlotOp>(next) : mlir_ts::RetainSlotOp();
        return retainSlotOp && retainSlotOp.getSlot() == varOp.getResult() ? next : nullptr;
    }

    bool OwnershipInferencePass::countable(mlir::Value unit)
    {
        // A merge of a place's read, made optional, and undefined (`let [a] = pair` past the end): no share under rc or
        // own, as the read itself
        auto elementOrUndefined = [&](mlir::Value value) {
            auto argument = mlir::dyn_cast_or_null<mlir::BlockArgument>(value);
            if (!argument || !ownsHeap(argument) || isHandle(argument))
            {
                return false;
            }

            auto *block = argument.getOwner();
            if (block->hasNoPredecessors() || block->isEntryBlock())
            {
                return false;
            }

            // (a loop's back edge is no merge of an element and undefined)
            mlir::DominanceInfo dominanceInfo(block->getParentOp());
            auto read = false;
            for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
            {
                auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
                if (!branchOp || dominanceInfo.dominates(block, *predecessor))
                {
                    return false;
                }

                auto operands = branchOp.getSuccessorOperands(predecessor.getSuccessorIndex());
                if (argument.getArgNumber() < operands.getProducedOperandCount() || !operands[argument.getArgNumber()])
                {
                    return false;
                }

                auto incoming = operands[argument.getArgNumber()];
                if (incoming.getDefiningOp<mlir_ts::OptionalUndefOp>())
                {
                    continue;
                }

                auto optionalOp = incoming.getDefiningOp<mlir_ts::OptionalValueOp>();
                auto root = optionalOp ? rootOf(optionalOp.getIn()) : mlir::Value();
                auto loadOp = root ? root.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
                if (!loadOp || placeReadOf(root) != loadOp || !ownsHeap(root) || isHandle(root))
                {
                    return false;
                }

                read = true;
            }

            return read;
        };

        auto *def = unit ? unit.getDefiningOp() : nullptr;
        // a result that borrows a parameter, or a record of borrows: the caller gives back nothing rc's
        // return retained for it
        if (run.returnsBorrowOf >= 0 || !run.returnsRecordOf.empty())
        {
            return false;
        }

        if (!def)
        {
            return elementOrUndefined(unit);
        }

        // --own-fallback=count: a method read through an interface (`ig.get`) is a unit of its own - born at zero under rc
        // (only its receivers take a count) and owning nothing under own, so rc's ops on it, all kept, balance; each is
        // an extra owner of the object through the tag it takes from the interface's vtable (OWN_COUNTED_BOUND_ATTR_NAME;
        // own fallback method values design)
        if (countsFallback && mlir::isa<mlir_ts::InterfaceSymbolRefOp, mlir_ts::CreateBoundFunctionOp>(def) && methodValueOf(unit) == def)
        {
            return true;
        }

        // A root born owning one share under rc and under own: a `new` of a class (rc writes its count
        // as one, LowerToLLVM's NewOpLowering) and a fresh call's result (rc's callee retains it for the
        // return). A read of a place: no share under either. Anything else - a block rc makes at zero
        // whose first owner's retain own erases (`[...]`, `"a" + i`) - stays an error.
        auto bornRoot = [&](mlir::Value root) {
            auto *rootDef = root.getDefiningOp();
            if (!rootDef || isHandle(root) || !ownsHeap(root))
            {
                return false;
            }

            if (auto newOp = mlir::dyn_cast<mlir_ts::NewOp>(rootDef))
            {
                // (an object literal's block: its `new` is cast to the object, and the cast carries the mark - rc's
                // NewOpLowering writes its count as one, as a class object's)
                auto literalObject = llvm::any_of(newOp->getUsers(), [&](mlir::Operation *user) {
                    return mlir::isa<mlir_ts::CastOp>(user) && user->hasAttr(OWNED_RESULT_ATTR_NAME) &&
                           mlir::isa<mlir_ts::ObjectType>(user->getResult(0).getType());
                });
                return (newOp->hasAttr(OWNED_RESULT_ATTR_NAME) || literalObject) && !newOp.getStackAlloc().value_or(false);
            }

            if (isCall(rootDef))
            {
                // (a lent result given a count right after its call by the fallback: countLetsUsedAfterCalls)
                return isFresh(root) || fn.lentResultsCounted.contains(rootDef);
            }

            // (a mortal global's read, as a place's: rc retains it for the local it declares - TSLANG 225)
            auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(rootDef);
            return loadOp && (placeReadOf(root) == rootDef || isGlobalRead(loadOp));
        };

        // A read of a place kept as a borrow past its retains. rc reads a place where it takes it, but
        // the signature pass (TSLANG 47) reads a field in place of the local just moved into it, and
        // that read stands for the local's value further on: it is counted with the value stored there
        // (fieldReadPartner), whose own release holds the block to the end of its scope, as rc's does.
        // Any other read only where nothing may free what it reads before its last use. A store's
        // release of the old value right after a retain of the read is that store's, as under rc.
        auto readCountable = [&](mlir::Value root) {
            // (the partner is in the read's group: countedGroup)
            if (fieldReadPartner(root))
            {
                return true;
            }

            auto *read = root.getDefiningOp();
            mlir::Operation *last = read;
            auto sameBlock = true;
            forEachUse(root, [&](mlir::Operation *user, mlir::Value) {
                if (user->getBlock() != read->getBlock())
                {
                    sameBlock = false;
                    return;
                }

                last = last->isBeforeInBlock(user) ? user : last;
            });

            if (!sameBlock)
            {
                return false;
            }

            // a read lent to a call and given a new value through what it was read out of before the call takes it
            // (`checkItem(n.items[0], (n = mk(2), 0))`): the real run gives it a count right after the read and gives it
            // back after the call (fn.reassignedArguments), as rc holds it - what runs between frees none of it
            // (only one the call borrows: given to a parameter the callee keeps, rc's retain after the read and the count
            // the keeping call is given were both kept, with no release - one count too many, every round's object leaked
            // when looped; that one stays an error)
            auto heldToCall = llvm::any_of(fn.reassignedArguments, [&](auto &entry) {
                auto *call = std::get<1>(entry);
                if (rootOf(std::get<2>(entry)) != root || call != last)
                {
                    return false;
                }

                auto args = callArgs(call);
                return llvm::none_of(ownedParams(call), [&](int32_t index) {
                    return index >= 0 && static_cast<size_t>(index) < args.size() && rootOf(args[index]) == root;
                });
            });
            if (heldToCall)
            {
                return true;
            }

            // a named const read out of a place (`const nx = n.next; n.next = null; n = nx`): MLIRGen folds the const,
            // so rc's count of it - the const's own slot under rc - is not there, and what runs before it is stored may
            // free it. Its one taker the store into a local, rc's retain right before that store, and no use after: that
            // retain is moved to right after the read (hoistCountedNamedReads), the read held from there as under rc
            // (not one used after the store: the local may be given another value while it is still read)
            // (only with the flag: plain own's own counts - an overwrite run at most once, overwriteCounts - leave a cut on
            // every turn of a loop an error, as it says)
            if (countsFallback && read->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) && placeReadOf(root) == read)
            {
                mlir::Operation *hoisted = nullptr;
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(last);
                auto releaseSlotOp = storeOp ? mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(storeOp->getPrevNode())
                                             : mlir_ts::ReleaseSlotOp();
                auto retainOp = releaseSlotOp ? mlir::dyn_cast_or_null<mlir_ts::RetainOp>(releaseSlotOp->getPrevNode())
                                              : mlir_ts::RetainOp();
                if (storeOp && releaseSlotOp && retainOp && storeOp.getValue() == root &&
                    storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() && releaseSlotOp.getSlot() == storeOp.getReference() &&
                    retainOp.getReference() == root)
                {
                    hoisted = retainOp;
                }

                // (and the read's other uses only reads of it, before the store)
                auto onlyRead = hoisted && llvm::all_of(root.getUsers(), [&](mlir::Operation *user) {
                    return user == storeOp.getOperation() || user == hoisted ||
                           mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::CastOp>(user);
                });
                if (onlyRead)
                {
                    fn.namedReadHoists[read] = hoisted;
                    return true;
                }
            }

            llvm::SmallPtrSet<mlir::Operation *, 16> dropping(run.drops.begin(), run.drops.end());
            // (a call it is lent to is given a count of its own for the call: callCopies)
            llvm::SmallPtrSet<mlir::Operation *, 4> lentTo;
            for (auto [lent, call] : run.callCopies)
            {
                if (lent == read)
                {
                    lentTo.insert(call);
                }
            }

            for (auto *op = read->getNextNode(); op && op != last->getNextNode(); op = op->getNextNode())
            {
                auto *previous = op->getPrevNode();
                // (a call that drops nothing and hands the read back, `id(xs[0])`, frees nothing of it: it is the
                // read, counted with it - lentRootOf)
                auto lendsIt = isCall(op) && op->hasAttr(OWN_NO_DROPS_ATTR_NAME) && op->getNumResults() == 1 &&
                               lentRootOf(op->getResult(0)) == root;
                // (the last use a call that keeps it: the call is given a count of its own right before it,
                // retainKeptCountedArguments, as rc's callee takes one; not a string, which is copied, never counted; nor
                // the constructor of a borrowing object made here (classifyBorrowingObjects), whose field is emptied and
                // not released: that count would never be given back - every round's object leaked, found in review. An
                // object the constructor makes that is kept or leaves the function owns its field, and gives it back:
                // raytrace's `new Sphere(.., Surfaces.shiny)` in the scene it returns)
                auto keptBy = false;
                if (op == last && isCall(op) && !mlir::isa<mlir_ts::StringType>(root.getType()))
                {
                    auto args = callArgs(op);
                    auto constructed = !args.empty() && rootOf(args.front()).getDefiningOp<mlir_ts::NewOp>() &&
                                       llvm::StringRef(calleeName(op)).ends_with(".constructor") &&
                                       run.borrowingObjectCalls.count(op);
                    keptBy = !constructed &&
                             llvm::any_of(ownedParams(op), [&](int32_t index) {
                                 return index >= 0 && static_cast<size_t>(index) < args.size() && rootOf(args[index]) == root;
                             });
                }
                auto retainedBefore = (mlir::isa<mlir_ts::ReleaseSlotOp>(op) && previous &&
                                       mlir::isa<mlir_ts::RetainOp>(previous) && rootOf(previous->getOperand(0)) == root) ||
                                      (lentTo.contains(op) && op == last) || lendsIt || keptBy;
                if ((dropping.contains(op) || isCall(op)) && !retainedBefore)
                {
                    return false;
                }
            }

            return true;
        };

        if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(def))
        {
            auto type = mlir::cast<mlir_ts::RefType>(varOp.getType()).getElementType();
            if (varOp.getCaptured().value_or(false) || isCellVariable(varOp.getResult()) || isHandle(varOp.getResult()) ||
                !ownsHeap(def->getLoc(), type) || (isCopyableValueAt(def, type) && !isCopyableString(type)))
            {
                return false;
            }

            // a parameter: borrowed, or kept and released at the exits (releaseKeptParamsAtExits)
            auto index = -1;
            if (isParameterSlot(varOp, index))
            {
                return true;
            }

            // an owning local declared with a value rc counts as own does: rc's retain of the slot, or
            // the value it consumes, is the local's share (what it is assigned is in its group:
            // countedGroup). Not one declared from a literal, which rc makes at zero (a constant
            // array's copy) and own's first owner holds: its retain would be one too many.
            auto init = declaredValueOf(varOp);
            if (!isOwningVariable(varOp) || !init)
            {
                return false;
            }

            // `let x: C;`: rc's default value, null, holds nothing; each value it is given is counted with it
            // (countedGroup) - USER RULING 2026-11-28
            if (isUninitializedLet(varOp))
            {
                return true;
            }

            // ...and so does one declared `null` or `undefined` (`let tail: N | null = null`): the same default, given by hand
            // (#1201). Only those: a string literal or a function holds no block either, but is a value of its own.
            auto declaredEmpty = init;
            while (auto castOp = declaredEmpty.getDefiningOp<mlir_ts::CastOp>())
            {
                declaredEmpty = castOp.getIn();
            }

            if (declaredEmpty.getDefiningOp<mlir_ts::NullOp>() || declaredEmpty.getDefiningOp<mlir_ts::UndefOp>())
            {
                return true;
            }

            auto initUnit = countedUnitOf(init);
            if (auto initVar = initUnit.getDefiningOp<mlir_ts::VariableOp>())
            {
                auto initIndex = -1;
                return isParameterSlot(initVar, initIndex) || isOwningVariable(initVar);
            }

            // a `let` destructured from an element (`let [a] = pair`): MLIRGen gives it the element read, made optional,
            // or undefined past the end, merged where the two arms meet; rc's retain of the slot is its share, as for the
            // read itself (elementOrUndefined)
            if (elementOrUndefined(initUnit))
            {
                return true;
            }

            // ...and one declared from an array literal (`const x = [i, 1]`, or a constant array's copy): rc's ops are its
            // count, less the retain where it is declared - rc makes the literal at zero, own's has its owner already
            // (literalDeclarationRetain, not kept: keepCountedOps). Not one given a literal later (`x = [2, 3]`): the
            // literal is then in its group (countedGroup), which counts no literal, and it stays an error.
            if (literalDeclarationRetain(varOp, initUnit))
            {
                return true;
            }

            // ...and one that holds only method values (`let c = ig.get`, `c = jg.get`): rc's retain of the slot is its
            // share, an extra owner of the object through the method value's tag (holdsOnlyMethodValues)
            if (holdsOnlyMethodValues(varOp.getResult()))
            {
                return true;
            }

            return bornRoot(initUnit);
        }

        // a select of two values (countedGroup counts both with it): rc's retain of what it selects is its share
        if (auto selectOp = mlir::dyn_cast<mlir::arith::SelectOp>(def))
        {
            return ownsHeap(unit) && !isHandle(unit) && countable(countedUnitOf(selectOp.getTrueValue())) &&
                   countable(countedUnitOf(selectOp.getFalseValue()));
        }

        // (a string copyForRetain refused counts as an object does; `any` and `@copies` arrays stay copies)
        if ((isCopyableValueAt(def, unit.getType()) && !isCopyableString(unit.getType())) || !bornRoot(unit))
        {
            return false;
        }

        return !mlir::isa<mlir_ts::LoadOp>(def) || readCountable(unit);
    }

    mlir::Value OwnershipInferencePass::fieldReadPartner(mlir::Value read)
    {
        // `h.node = n; ...n...` as the signature pass leaves it: the store of `n`, then right after it
        // the read of the same field that later uses of `n` read
        auto loadOp = read.getDefiningOp<mlir_ts::LoadOp>();
        auto refOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        if (!refOp)
        {
            return {};
        }

        // the same object: one value, or reads of one local (`h.node` twice reads `h` twice)
        auto sameObject = [](mlir::Value first, mlir::Value second) {
            auto firstLoad = first.getDefiningOp<mlir_ts::LoadOp>();
            auto secondLoad = second.getDefiningOp<mlir_ts::LoadOp>();
            return first == second || (firstLoad && secondLoad && firstLoad.getReference() == secondLoad.getReference() &&
                                       firstLoad.getReference().getDefiningOp<mlir_ts::VariableOp>());
        };

        for (auto *op = refOp->getPrevNode(); op; op = op->getPrevNode())
        {
            auto variableRead = mlir::isa<mlir_ts::LoadOp>(op) && op->getOperand(0).getDefiningOp<mlir_ts::VariableOp>();
            if (mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::CastOp, mlir_ts::ConstantOp>(op) || variableRead)
            {
                continue;
            }

            // `const d = new Demo(ui); ...ui...` as the signature pass leaves it (TSLANG 53): the constructor that
            // keeps a parameter in that field, then right after it the read of the field that later uses of `ui`
            // read. The kept argument of the field's type is the value the read stands for (one of them only)
            if (auto callOp = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(op);
                callOp && callOp.getCallee().ends_with(".constructor"))
            {
                auto args = callArgs(op);
                if (args.empty() || !sameObject(args.front(), refOp.getObjectRef()))
                {
                    return {};
                }

                mlir::Value kept;
                for (auto index : ownedParams(op))
                {
                    if (index <= 0 || static_cast<size_t>(index) >= args.size() || args[index].getType() != loadOp.getType())
                    {
                        continue;
                    }

                    if (kept)
                    {
                        return {};
                    }

                    kept = args[index];
                }

                auto stored = kept ? countedUnitOf(kept) : mlir::Value();
                return !stored || stored.getDefiningOp<mlir_ts::LoadOp>() ? mlir::Value() : stored;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
            auto storedRef = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
            if (!storedRef || !sameObject(storedRef.getObjectRef(), refOp.getObjectRef()) ||
                storedRef.getPosition() != refOp.getPosition())
            {
                return {};
            }

            // only a value own takes its place for: one the analysis can count (a slot's read is the slot)
            auto stored = countedUnitOf(storeOp.getValue());
            return stored.getDefiningOp<mlir_ts::LoadOp>() ? mlir::Value() : stored;
        }

        return {};
    }

    // A `let` given a read of a place and used after a call that may free what it reads (`const e = a[0]; new Q(a);
    // print(e)` of a constructor that empties `a`, letsUsedAfterCalls) holds a reference of its own (USER RULING 11-27,
    // TSLANG 218): a string or an `any` is copied into it, as copyForRetain copies one; anything else keeps rc's ops,
    // its block counted (countedValues, as --own-fallback=count counts), so the call's release leaves it to the `let`'s.
    // Where neither can be made, the dry run's error stands. A `let` assigned again is counted with every value it is
    // given (countedGroup), a string's too. So is a free by this function itself (`a.pop()`, `a[0] = x`).
    bool OwnershipInferencePass::keepBorrowingLetsFrom(size_t from)
    {
        // (nor one the dry run's repair split, splitBorrowingLets: its fresh values go into a holder and it is given the
        // holder's value - `n12 = mk(i)` - which is counted where its report is, countRefusedValues: a count of the slot
        // too gave them two owners, mm_fuzz 1472r)
        auto givenOwnedValue = [&](mlir_ts::VariableOp varOp) {
            auto fromHolder = [](mlir::Value value) {
                auto loadOp = value ? value.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
                auto holder = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                return holder && holder->hasAttr(OWN_LET_HOLDER_ATTR_NAME);
            };

            return fromHolder(varOp.getInitializer()) ||
                   llvm::any_of(varOp.getResult().getUsers(), [&](mlir::Operation *user) {
                       auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                       return storeOp && storeOp.getReference() == varOp.getResult() && fromHolder(storeOp.getValue());
                   });
        };

        // (or one a value of which is counted already - the dry run's repair, countRefusedValues, counts the values its
        // reports name: a count of the slot's group too gave them two owners, mm_fuzz 1472r)
        auto groupCounted = [&](mlir_ts::VariableOp varOp) {
            llvm::SetVector<mlir::Value> group;
            if (fn.countedValues.contains(varOp.getResult()) || !countedGroup(varOp.getResult(), group))
            {
                return fn.countedValues.contains(varOp.getResult());
            }

            return llvm::any_of(group, [&](mlir::Value member) {
                return fn.countedValues.contains(member) || fn.countedValues.contains(countedUnitOf(member));
            });
        };

        // (only a `let` given nothing but borrows - a walk, a copy of one: localBorrowingLets, borrowsOnly. One also given
        // values it owns - `n = mk(i)` - is counted where the real run refuses its values,
        // countRefusedValues: a count of its slot here too gave them two owners, mm_fuzz 1472r)
        llvm::SmallVector<mlir::Operation *> others;
        for (auto index = from; index < fn.letsUsedAfterCalls.size(); ++index)
        {
            auto *candidate = fn.letsUsedAfterCalls[index];
            auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(candidate);
            // (or one given a field read and nothing else, a for-of's held array: isFieldReadAlias, #1418)
            if (!varOp || !(run.localBorrowingLets.contains(varOp) || borrowsOnly(varOp) || isFieldReadAlias(varOp)) ||
                givenOwnedValue(varOp) || groupCounted(varOp))
            {
                others.push_back(candidate);
            }
        }

        for (auto *other : others)
        {
            fn.letsUsedAfterCalls.remove(other);
        }

        return fn.letsUsedAfterCalls.size() > from;
    }

    // `const t = a[i]; a[i] = a[j]; a[j] = t`: the dry run refuses the store of `t` and makes it a copy; that `a[i]` is
    // overwritten while `t` is still read is seen only by the run after it. `t` is a copy of the text from its read on (#2846)
    void OwnershipInferencePass::copyTextReadsFrom(size_t from)
    {
        llvm::SmallVector<mlir::Operation *> reads;
        for (auto index = from; index < fn.letsUsedAfterCalls.size(); ++index)
        {
            auto *candidate = fn.letsUsedAfterCalls[index];
            if (!mlir::isa<mlir_ts::VariableOp>(candidate) && isCopyableString(candidate->getResult(0).getType()))
            {
                reads.push_back(candidate);
            }
        }

        for (auto *read : reads)
        {
            fn.letsUsedAfterCalls.remove(read);
            countFoldedConstRead(read);
        }
    }

    void OwnershipInferencePass::countLetsUsedAfterCalls(llvm::SetVector<mlir::Operation *> &erased, size_t from)
    {
        // (by index: a candidate's repair does not add one, but the list is the function's, read again later)
        for (auto index = from; index < fn.letsUsedAfterCalls.size(); ++index)
        {
            auto *candidate = fn.letsUsedAfterCalls[index];
            // a `const` folded into the read (`const e = a[0]`): no rc op of its own to keep. The read is given a
            // count right after it and that count back after its last use, all in the read's block; anything else
            // (a use in another block, a return before the last use, a value that can't be counted) stays an error
            if (!mlir::isa<mlir_ts::VariableOp>(candidate))
            {
                countFoldedConstRead(candidate);
                continue;
            }

            auto varOp = mlir::cast<mlir_ts::VariableOp>(candidate);
            auto slot = varOp.getResult();
            auto type = mlir::cast<mlir_ts::RefType>(varOp.getType()).getElementType();
            if (!declaredValueOf(varOp) || varOp.getCaptured().value_or(false) || isCellVariable(slot) || isHandle(slot) ||
                fn.countedValues.contains(slot))
            {
                continue;
            }

            // rc's retain of the declaration, and no other store into the slot
            mlir_ts::RetainSlotOp retain;
            auto assigned = false;
            for (auto *user : slot.getUsers())
            {
                if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(user); retainSlotOp && !retain)
                {
                    retain = retainSlotOp;
                }

                assigned = assigned || isAssignmentOf(user, varOp);
            }

            // a `let` declared from a call's result that the callee lends (`let b = h.first()`,
            // used after `h` is given a new value) has no retain of its own - rc's is the callee's, which own's callee
            // does not make. It is taken here, right after the call, and the `let`'s own releases give it back, as
            // under rc.
            auto lentResult = false;
            if (!retain && !assigned && !isCopyableValueAt(varOp, type) &&
                mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType>(type))
            {
                auto initializer = declaredValueOf(varOp);
                auto *call = initializer.getDefiningOp();
                if (call && isCall(call) && borrowingCall(initializer) == call && !mlir::isa<mlir_ts::InvokeOp>(call))
                {
                    // (with the count taken here the result is born owning a share, as a fresh call's is: countable)
                    fn.lentResultsCounted.insert(call);
                    llvm::SetVector<mlir::Value> group;
                    if (!countedGroup(slot, group))
                    {
                        fn.lentResultsCounted.erase(call);
                    }
                    else
                    {
                        mlir::OpBuilder builder(&getContext());
                        setInsertionPointAfterOp(builder, call);
                        builder.create<mlir_ts::RetainOp>(call->getLoc(), initializer)
                            ->setAttr(OWN_LENT_COUNT_ATTR_NAME, builder.getUnitAttr());
                        fn.countedValues.insert(group.begin(), group.end());
                        fn.countedValues.insert(countedUnitOf(initializer));
                        mlir::emitWarning(varOp->getLoc()) << TSLANG_CODE(20833) << "-mm=own counts this object here" << fallbackTag() << ": it is lent by the "
                                          "call that returns it, and is still used after what lends it may be released "
                                          "or overwritten; a cycle through it is never freed";
                        lentResult = true;
                    }
                }
            }

            if (!retain)
            {
                continue;
            }

            // (a `let` assigned again keeps rc's ops for each value it is given, counted with them: countedGroup)
            if (!assigned && isCopyableValueAt(varOp, type))
            {
                auto wasErased = erased.contains(retain.getOperation());
                erased.remove(retain.getOperation());
                if (!copyForRetain(retain) && wasErased)
                {
                    erased.insert(retain.getOperation());
                }

                continue;
            }

            llvm::SetVector<mlir::Value> group;
            if (!countedGroup(slot, group))
            {
                continue;
            }

            fn.countedValues.insert(group.begin(), group.end());
        }
    }

    static bool touchesCount(mlir::Operation *user, mlir::Value used);

    // --own-fallback=count (#1201): a `let` declared from a call's result that the callee lends and given such results again
    // (`let e = nn(p); ... e = nn(q)` of a list walked through `nn(n: N | null): N { return n!; }`): under rc each result
    // is born owning one share, the callee's retain for the return, which own's callee does not make. Its group is refused
    // only for that (countable: a lent result is no born root). Each such call reached by the group - a local's
    // initializer, a value stored into a local, a member itself - is given that share right after it, as
    // countLetsUsedAfterCalls gives one to a `let` never assigned again, and the group is decided again, until it is
    // counted or nothing more is lent. Where it still fails, nothing is changed and the error stays.
    bool OwnershipInferencePass::countedGroupWithLentResults(mlir::Value unit, llvm::SetVector<mlir::Value> &group)
    {
        // the counts are given back by the locals' own releases: at a `return`, before a `throw` (the scope's), at a
        // handler's exit UnwindReleasePass gives the frame's back at - not where the handler uses a member, nor where
        // nothing gives them back (unwindHandlersGiveBack); there the error stays. A call in a `try` (`ts.Invoke`) is
        // given its share at its normal way on: on the unwind it returned nothing to count.
        auto handlersGiveBack = [&]() { return handlersGiveBackFor(group.getArrayRef()); };

        llvm::SmallVector<mlir::Operation *, 4> lentCalls;
        auto lend = [&](mlir::Value value) {
            if (!value)
            {
                return;
            }

            auto root = rootOf(value);
            auto *call = borrowingCall(root);
            if (!call || call->getNumResults() != 1 || fn.lentResultsCounted.contains(call) ||
                !mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType>(root.getType()) || isCopyableValueAt(call, root.getType()))
            {
                return;
            }

            fn.lentResultsCounted.insert(call);
            lentCalls.push_back(call);
        };

        for (;;)
        {
            auto before = lentCalls.size();
            for (auto member : group)
            {
                if (auto varOp = member.getDefiningOp<mlir_ts::VariableOp>())
                {
                    lend(varOp.getInitializer());
                    for (auto *user : member.getUsers())
                    {
                        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == member)
                        {
                            lend(storeOp.getValue());
                        }
                    }

                    continue;
                }

                lend(member);
            }

            if (lentCalls.size() == before)
            {
                break;
            }

            group.clear();
            if (countedGroup(unit, group) && handlersGiveBack())
            {
                mlir::OpBuilder builder(&getContext());
                for (auto *call : lentCalls)
                {
                    setInsertionPointAfterOp(builder, call);
                    builder.create<mlir_ts::RetainOp>(call->getLoc(), call->getResult(0))
                        ->setAttr(OWN_LENT_COUNT_ATTR_NAME, builder.getUnitAttr());
                    fn.countedValues.insert(countedUnitOf(call->getResult(0)));
                }

                return true;
            }
        }

        for (auto *call : lentCalls)
        {
            fn.lentResultsCounted.erase(call);
        }

        group.clear();
        return false;
    }

    // An op whose result reaches into its operand's block: a place in it, a method or `this` of it, a view of it. A
    // use of the result is a use of the block.
    static bool derivesFrom(mlir::Operation *op)
    {
        return mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::PointerOffsetRefOp, mlir_ts::ThisSymbolRefOp,
                         mlir_ts::ThisVirtualSymbolRefOp, mlir_ts::GetThisOp, mlir_ts::GetMethodOp, mlir_ts::ExtractInterfaceThisOp,
                         mlir_ts::ExtractInterfaceVTableOp, mlir_ts::VTableOffsetRefOp, mlir_ts::CreateBoundFunctionOp,
                         mlir_ts::ArrayViewOp, mlir_ts::SharedValueRefOp>(op) ||
               llvm::any_of(op->getResultTypes(), [](mlir::Type type) { return mlir::isa<mlir_ts::RefType, mlir_ts::BoundRefType>(type); });
    }

    // countLetsUsedAfterCalls' `const` folded into its read: a string or an `any` is copied right after the read and
    // that copy used in its place, given back after the last use; a class instance or an array is given a count of
    // its own there (OWN_COUNTED_ATTR_NAME, markCountedRetains) and the count back where it is last used on each path
    // (below). A value chosen from it (`c ? e : o`: an `arith.select`, or a block's argument where the read's block
    // dominates the block) is a use of it. (A loop's `break` and `continue` are branches by now: the affine lowering
    // made them.)
    // --own-fallback=count is a general rule (USER RULING 2026-12-09): what own refuses is left to rc. What is still
    // refused after the repairs (a second trial run says: a program plain own accepts is decided as without the flag)
    // and is about a value with no rc op to keep - a read of a place, a call's result its callee lends: a borrow, which
    // holds no share in rc's IR as own shapes it - is given a share of its own: a count where it is made, held until it
    // is made again or the function returns (holdReadUntilExit). It then lives at least as long as its uses here, and
    // whatever else keeps it has rc's own count. In the order of the reports, for the same code each time.
    // A value the fallback can give a count of its own: an object or an array, or one that may be missing (`C | null`,
    // `C | undefined`, an optional `C`) - a pointer or none, which a retain and a release take as they are. Not a
    // string or an `any` (own copies those), nor a union of several shapes (its payload is behind a tag).
    static bool holdable(mlir::Type type)
    {
        auto block = [](mlir::Type inner) { return mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType>(inner); };
        if (block(type))
        {
            return true;
        }

        if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
        {
            return block(optionalType.getElementType());
        }

        if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
        {
            auto blocks = 0;
            for (auto member : unionType.getTypes())
            {
                if (block(member))
                {
                    ++blocks;
                }
                else if (!mlir::isa<mlir_ts::NullType, mlir_ts::UndefinedType>(member))
                {
                    return false;
                }
            }

            return blocks == 1;
        }

        return false;
    }

    bool OwnershipInferencePass::mayFreeLentAfter(mlir::Operation *call, mlir::Value lender)
    {
        // the objects the lender was read through: a local this function made, or anything else (a parameter, `this`, a
        // global), which any call that drops may reach
        // (a read of a field or an element: chainOf walks places only - a local's or a global's read is taken as freed)
        auto *read = lender.getDefiningOp();
        if (!read || !mlir::isa<mlir_ts::LoadOp>(read) || placeReadOf(lender) != read)
        {
            return true;
        }

        auto chain = chainOf(read);
        llvm::SmallPtrSet<mlir::Value, 4> roots;
        auto localOnly = !chain.anyPlace && !chain.roots.empty();
        for (auto [root, kind] : chain.roots)
        {
            roots.insert(root);
            localOnly = localOnly && kind != Chain::NotOwned;
        }

        auto reaches = [&](mlir::Value value) {
            return roots.contains(rootOf(value)) || roots.contains(rootOf(lentRootOf(value)));
        };

        auto frees = false;
        getFunction()->walk([&](mlir::Operation *op) {
            if (frees || op == call || !reachableAfter(call, op, llvm::ArrayRef<mlir::Operation *>()))
            {
                return;
            }

            // a call that may drop something it reaches: what it is given, or anything when the lender's object is
            // not this function's own
            if (isCall(op) && !op->hasAttr(OWN_NO_DROPS_ATTR_NAME))
            {
                frees = !localOnly || llvm::any_of(callArgs(op), reaches);
                return;
            }

            // ...and an overwrite of a field or an element under those objects
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
            {
                auto *place = storeOp.getReference().getDefiningOp();
                frees = mlir::isa_and_nonnull<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp>(place) &&
                        reaches(place->getOperand(0));
            }
        });

        return frees;
    }

    void OwnershipInferencePass::refuseGlobalArgumentsLent()
    {
        getFunction()->walk([&](mlir::Operation *op) {
            if (!op->hasAttr(OWN_GLOBAL_ARGUMENT_LENT_ATTR_NAME))
            {
                return;
            }

            op->removeAttr(OWN_GLOBAL_ARGUMENT_LENT_ATTR_NAME);
            for (auto argument : callArgs(op))
            {
                // (a method's object: `this` of the method bound to it, as the signature pass reads it)
                argument = methodObjectOf(argument);

                auto loadOp = rootOf(argument).getDefiningOp<mlir_ts::LoadOp>();
                auto global = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp();
                if (!global || fn.countedValues.contains(countedUnitOf(loadOp.getResult())))
                {
                    continue;
                }

                if (reportingUncounted())
                {
                    op->emitError() << TSLANG_CODE(20822) << "a value read out of the global '"
                        << global.getGlobalName()
                        << "' is lent to a call that may release or overwrite it; -mm=own cannot prove it outlives the call";
                    signalPassFailure();
                }
            }
        });
    }

    // The store of a held value into the hidden local holdReadUntilExit made for it: right after the hold's count
    // (fn.holdRetains) and the release of what the local held before. Its releases at the exits give back that count.
    bool OwnershipInferencePass::isHoldStore(mlir_ts::StoreOp storeOp)
    {
        auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
        auto *release = storeOp->getPrevNode();
        auto *retain = release ? release->getPrevNode() : nullptr;
        return varOp && varOp.getInitializer() && varOp.getInitializer().getDefiningOp<mlir_ts::DefaultOp>() &&
               mlir::isa<mlir_ts::ReleaseSlotOp>(release) && retain && fn.holdRetains.contains(retain);
    }

    // A call's result whose every taker - a `let` declared from it or given it - releases nothing: each `ts.ReleaseSlot`
    // of the `let` is erased (it borrows what it holds). Reads of it, and of those `let`s, take nothing. False for any
    // other taker (a field, an element, a call's argument, a return, a temporary rc releases) or no `let` at all.
    bool OwnershipInferencePass::takenOnlyByLetsReleasingNothing(mlir::Value result, const llvm::SetVector<mlir::Operation *> &erased)
    {
        auto lets = 0;
        auto other = false;
        // a `let` that borrows: it had releases, and the dry run erased each of them; and it hands nothing on - each
        // read of it is read only (a field, an element, a test, a print). One with no release at all moved its value
        // on (`let n15 = g2(.., HG.n); return n15`: the count is the caller's - own_fallback_held_call_result_returned)
        auto releasesNothing = [&](mlir_ts::VariableOp varOp) {
            if (!varOp || !isOwningVariable(varOp))
            {
                return false;
            }

            auto releases = 0;
            auto handsOn = false;
            for (auto *user : varOp->getUsers())
            {
                if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
                {
                    ++releases;
                    handsOn = handsOn || !erased.contains(user);
                    continue;
                }

                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                if (!loadOp)
                {
                    // (a store into it, a retain of the slot rc made: not a hand-on of what it holds)
                    handsOn = handsOn || !mlir::isa<mlir_ts::StoreOp, mlir_ts::RetainSlotOp>(user);
                    continue;
                }

                forEachUse(loadOp.getResult(), [&](mlir::Operation *reader, mlir::Value) {
                    auto tested = mlir::isa<mlir_ts::CastOp>(reader) && reader->getNumResults() == 1 &&
                                  mlir::isa<mlir_ts::BooleanType>(reader->getResult(0).getType());
                    handsOn = handsOn || !(tested || mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::PrintOp,
                                                               mlir_ts::LogicalBinaryOp>(reader));
                });
            }

            return releases > 0 && !handsOn;
        };
        forEachUse(result, [&](mlir::Operation *user, mlir::Value used) {
            if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user); varOp && varOp.getInitializer() == used)
            {
                other = other || !releasesNothing(varOp);
                ++lets;
                return;
            }

            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == used)
            {
                // (the hidden local a hold made for it gives back its own count: holdReadUntilExit)
                if (isHoldStore(storeOp))
                {
                    return;
                }

                auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                other = other || !releasesNothing(varOp);
                ++lets;
                return;
            }

            other = other || !mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::PrintOp, mlir_ts::RetainOp,
                                        mlir_ts::LogicalBinaryOp>(user);
        });
        return lets > 0 && !other;
    }

    bool OwnershipInferencePass::countWalkingLets()
    {
        // does `block` reach itself: a loop runs it again
        auto inLoop = [](mlir::Block *block) {
            llvm::SmallPtrSet<mlir::Block *, 16> seen;
            llvm::SmallVector<mlir::Block *> work(block->getSuccessors().begin(), block->getSuccessors().end());
            while (!work.empty())
            {
                auto *next = work.pop_back_val();
                if (next == block)
                {
                    return true;
                }

                if (seen.insert(next).second)
                {
                    work.append(next->getSuccessors().begin(), next->getSuccessors().end());
                }
            }

            return false;
        };

        // a `let` that only borrows (TSLANG 56) given nothing but reads of places and of parameters (`let c = l.head;
        // c = c.next`): not one given what a call lends back (`n = g(mk(i), n)`), whose group's ops are no walk's - counted
        // so, the fuzz crashed (mm_fuzz --own-fallback 1871r, --classes 2000)
        auto walksPlaces = [&](mlir_ts::VariableOp varOp) {
            auto read = [&](mlir::Value value) {
                auto root = rootOf(value);
                auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
                if (!loadOp)
                {
                    return false;
                }

                auto slot = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                auto index = -1;
                return placeReadOf(root) == loadOp.getOperation() || (slot && isParameterSlot(slot, index));
            };
            if (!borrowsOnly(varOp) || !read(declaredValueOf(varOp)))
            {
                return false;
            }

            return llvm::all_of(varOp.getResult().getUsers(), [&](mlir::Operation *user) {
                return !isAssignmentOf(user, varOp) || read(mlir::cast<mlir_ts::StoreOp>(user).getValue());
            });
        };

        auto counted = false;
        for (auto &[subject, recorded] : fn.dryRunCapture)
        {
            auto unit = countedUnitOf(subject);
            auto *def = unit ? unit.getDefiningOp() : nullptr;
            // a `let` the trial made a borrower of a local's value (`b = r`), refused itself: used after what it borrows
            // is given a new value (tryBorrow names it) - under rc it holds a count of its own there
            mlir_ts::VariableOp walker;
            if (auto varOp = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(def); varOp && run.localBorrowingLets.contains(varOp))
            {
                walker = varOp;
            }

            // a read of a place (`node.next`) the trial refused...
            if (!walker && (!def || !mlir::isa<mlir_ts::LoadOp>(def) || placeReadOf(unit) != def))
            {
                continue;
            }

            // ...stored, in a loop, into a `let` the trial made a borrower of (`node = node.next`), or into one that only
            // borrows (TSLANG 56: `let c = l.head; while (c) { const p = c; c = c.next; p.next = null }`)
            if (!walker) forEachUse(unit, [&](mlir::Operation *user, mlir::Value used) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto slot = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                                 : mlir_ts::VariableOp();
                if (slot && (run.localBorrowingLets.contains(slot) || walksPlaces(slot)) && inLoop(storeOp->getBlock()))
                {
                    walker = slot;
                }
            });
            if (!walker || fn.countedValues.contains(walker.getResult()) ||
                isCopyableValueAt(walker, mlir::cast<mlir_ts::RefType>(walker.getType()).getElementType()))
            {
                continue;
            }

            // counted with its group (what it is declared from and given: the head, each `node.next`), or not at all
            llvm::SetVector<mlir::Value> group;
            if (!countedGroup(walker.getResult(), group))
            {
                continue;
            }

            fn.countedValues.insert(group.begin(), group.end());
            fn.countedOrder.push_back(walker.getResult());
            fn.dryRunDiagnostics.try_emplace(walker.getResult(), recorded);
            counted = true;
        }

        // (a counted value given to a call that keeps it: the count the keeper takes over)
        if (counted)
        {
            retainKeptCountedArguments();
        }

        return counted;
    }

    void OwnershipInferencePass::holdRefusedBorrows(const llvm::SetVector<mlir::Operation *> &erased)
    {
        // rc's store of a value into a place whose release of the old value the trial erased for another value
        // (`p.v = p.v; p.v = p.v`, countRefusedValues' claimed stores): counted, the value's retain would stand
        // while that release stays erased. Not held: the error stays.
        auto claimed = [&](mlir::Value unit) {
            auto found = false;
            getFunction()->walk([&](mlir::Operation *op) {
                if (found || !mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op) || erased.contains(op))
                {
                    return;
                }

                auto release = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(op->getNextNode());
                auto storeOp = release ? mlir::dyn_cast_or_null<mlir_ts::StoreOp>(release->getNextNode()) : mlir_ts::StoreOp();
                found = countedUnitOfOp(op) == unit && storeOp && storeOp.getReference() == release.getSlot() &&
                        !release.getSlot().getDefiningOp<mlir_ts::VariableOp>() && countedUnitOf(storeOp.getValue()) == unit &&
                        erased.contains(release);
            });
            return found;
        };

        // rc's retain of a held value for its store into a local `let` that only borrows what it is given (`node =
        // node.next`): the trial erased the `let`'s releases. Counted, the retain stays (a counted value keeps rc's
        // ops) while those releases, which are the `let`'s and not the value's, still go: each value the
        // `let` was given kept a count nothing gave back (a list walked while it is cut leaked every node). The hidden
        // local holds the value; the `let` goes on borrowing.
        auto borrowerRetainsOf = [&](mlir::Value unit) {
            llvm::SmallVector<mlir::Operation *> retains;
            for (auto *user : unit.getUsers())
            {
                auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(user);
                // (the retain itself the trial left: it is what the report is about)
                if (!retainOp || user->hasAttr(OWN_LENT_COUNT_ATTR_NAME))
                {
                    continue;
                }

                auto storeOp = storeAfterRetain(retainOp);
                auto slot = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                auto releases = 0;
                auto kept = 0;
                if (slot)
                {
                    for (auto *slotUser : slot->getUsers())
                    {
                        if (mlir::isa<mlir_ts::ReleaseSlotOp>(slotUser))
                        {
                            ++releases;
                            kept += erased.contains(slotUser) ? 0 : 1;
                        }
                    }
                }

                if (releases > 0 && kept == 0)
                {
                    retains.push_back(user);
                }
            }

            return retains;
        };

        auto hold = [&](mlir::Operation *read, bool warn) {
            auto unit = read->getNumResults() == 1 ? countedUnitOf(read->getResult(0)) : mlir::Value();
            auto retains = unit ? borrowerRetainsOf(unit) : llvm::SmallVector<mlir::Operation *>();
            if (!holdReadUntilExit(read, warn))
            {
                return false;
            }

            for (auto *retain : retains)
            {
                retain->erase();
            }

            return true;
        };

        auto held = false;
        // a `const` folded into its read that the repair could not count where it is used (countFoldedConstRead), where
        // the trial has a report to show for it (one it only counted, by design, is no reason to hold: plain own
        // accepts such a function)
        for (auto *read : fn.dryRunCapture.empty() ? llvm::ArrayRef<mlir::Operation *>() : llvm::ArrayRef<mlir::Operation *>(fn.foldedReadsLeft))
        {
            held = hold(read, /*warn=*/true) || held;
        }

        fn.foldedReadsLeft.clear();
        // (the calls lending back a borrow that were not held: see after the loop)
        llvm::SmallVector<mlir::Operation *> unheldCalls;
        for (auto &[subject, recorded] : fn.dryRunCapture)
        {
            auto unit = countedUnitOf(subject);
            auto *def = unit ? unit.getDefiningOp() : nullptr;
            if (!def || fn.countedValues.contains(unit) || claimed(unit))
            {
                continue;
            }

            auto borrowed = (mlir::isa<mlir_ts::LoadOp>(def) && placeReadOf(unit) == def) ||
                            (isCall(def) && !mlir::isa<mlir_ts::InvokeOp>(def) && borrowingCall(unit) == def);
            auto heldHere = borrowed && hold(def, /*warn=*/false);
            // A call's result lent from a counted value that cannot be held (a `let` in a loop that carries it into the
            // next round, a value a `finally` passes to a call as the exception leaves, one thrown) is what
            // the real run takes as counted with its lender and leaves unchecked, so its error would go unsaid and the
            // borrow dangle (`n = g(k.n); k.self().swapIn(); ... finally { f(n) }`, mm_fuzz --classes --own-fallback
            // 760261). Its error stays.
            if (borrowed && !heldHere && isCall(def) && fn.countedValues.contains(countedUnitOf(lentRootOf(unit))) &&
                mayFreeLentAfter(def, lentRootOf(unit)))
            {
                fn.unheldErrors.push_back(recorded);
            }

            if (borrowed && !heldHere && isCall(def) && !mlir::isa<mlir_ts::InvokeOp>(def))
            {
                unheldCalls.push_back(def);
            }

            if (heldHere)
            {
                fn.countedOrder.push_back(unit);
                fn.dryRunDiagnostics.try_emplace(unit, recorded);
                held = true;

                // A call's result arrives, in rc's IR, owning the count rc's callee took for the return: rc releases it
                // where its statement ends (the temporary), or hands it on - to a `let`, to what keeps it (a push).
                // Own's callee lends it and takes none. Counted, rc's ops for it stay, so that count is taken here.
                // (`ys.push(id(id(xs[0])))`: the inner result was freed while the array held it, and the outer one
                // went into the array with no count for the array.)
                // Not where every taker of it is a `let` whose releases the dry run erased (`let e = id(h.f); e = nn(h.g)`:
                // `e` borrows, and owns nothing it is given): nothing gives that count back, and the hold keeps the
                // object alive for the `let` to its exits (#1245: one object leaked per call).
                if (isCall(def) && !takenOnlyByLetsReleasingNothing(unit, erased))
                {
                    mlir::OpBuilder builder(&getContext());
                    setInsertionPointAfterOp(builder, def);
                    builder.create<mlir_ts::RetainOp>(def->getLoc(), unit)
                        ->setAttr(OWN_LENT_COUNT_ATTR_NAME, builder.getUnitAttr());
                }
            }
        }

        // A call's result lent back from a value counted here, the call itself not held (`let n16 = g10(HG.n, ..)` of a
        // `g10` returning its first parameter, `HG.n`'s read held above): the real run takes it as counted with its lender
        // and keeps rc's ops for the `let` declared from it - its release where it ends, a captured one's cell's. rc's
        // callee gives the result a count of its own for that release; own's lends it and takes none. So the `let`'s
        // release freed the object the hold still had, and the hold's release in the next round freed it again (#1283).
        // The count is taken here, right after the call, as for a held call's result above - not where every `let` taking
        // it releases nothing (#1245), nor where rc's release of it as a temporary is left (that one goes in the real
        // run: TSLANG 240).
        for (auto *call : unheldCalls)
        {
            auto result = call->getResult(0);
            if (!fn.countedValues.contains(countedUnitOf(lentRootOf(result))) || fn.countedValues.contains(countedUnitOf(result)))
            {
                continue;
            }

            auto declares = false;
            auto released = false;
            for (auto *user : result.getUsers())
            {
                auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
                declares = declares || (varOp && varOp.getInitializer() == result && isOwningVariable(varOp));
                released = released || mlir::isa<mlir_ts::ReleaseOp>(user);
            }

            if (!declares || released || takenOnlyByLetsReleasingNothing(result, erased))
            {
                continue;
            }

            mlir::OpBuilder builder(&getContext());
            setInsertionPointAfterOp(builder, call);
            builder.create<mlir_ts::RetainOp>(call->getLoc(), result)->setAttr(OWN_LENT_COUNT_ATTR_NAME, builder.getUnitAttr());
            // (with that count the result is born owning a share, as a fresh call's is: counted, its rc ops stay)
            fn.countedValues.insert(countedUnitOf(result));
        }

        // ...and a counted value given to a call that keeps it gets the count the keeper takes over
        if (held)
        {
            retainKeptCountedArguments();
        }
    }

    // A use of a value that changes what the frame's release of it gives back, as UnwindReleasePass's `touches` takes it:
    // a retain or a release of it, a store of it (under own: a move) or into it (a slot), a call that moves it - one whose
    // callee keeps that parameter (ownedParams: OWN_CALL_MOVES_ATTR_NAME is made of it), any where that is not known. A
    // read of it, a field of it, a call it is only lent to change nothing (#1302).
    static bool touchesCount(mlir::Operation *user, mlir::Value used)
    {
        if (mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp, mlir_ts::RetainCellOp, mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp,
                      mlir_ts::ReleaseCellOp>(user))
        {
            return user->getNumOperands() > 0 && user->getOperand(0) == used;
        }

        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
        {
            return storeOp.getValue() == used || storeOp.getReference() == used;
        }

        if (isCall(user))
        {
            auto args = callArgs(user);
            for (auto index : ownedParams(user))
            {
                if (index < 0 || static_cast<size_t>(index) >= args.size())
                {
                    return llvm::is_contained(user->getOperands(), used);
                }

                if (args[index] == used)
                {
                    return true;
                }
            }
        }

        return false;
    }

    // A function's handlers, for a count of a value touched (touchesCount) in `usersBlocks` that the function gives back at its exits
    // (holdReadUntilExit's hidden local, a `let`'s own counts): false where no one would give it back on an exception's
    // way out. A handler entered only by invokes that ends only by unwinding out of the function (no catch that ends, no
    // `return`) and is entered by its pad only is UnwindReleasePass's: it copies the frame's releases to its exits,
    // or puts them on the pad when the handler does not touch the value - not when the handler touches it (a call that
    // moves it there, a store of it: that pass copies nothing past one; a call only lent it no longer stops it, #1302:
    // `finally { f(n) }`). Its blocks go into
    // `passHandlers`, whose exits the caller leaves to that pass. Any other handler that unwinds out by a cleanup's end:
    // nothing gives the count back there. `tries`: whether the function has a landing pad.
    bool OwnershipInferencePass::unwindHandlersGiveBack(const llvm::DenseSet<mlir::Block *> &usersBlocks,
                                                        llvm::DenseSet<mlir::Block *> &passHandlers, bool &tries)
    {
        auto refused = false;
        for (auto &block : getFunction().getFunctionBody())
        {
            if (block.empty() || block.getNumArguments() > 0 || !mlir::isa<mlir_ts::LandingPadOp>(block.front()))
            {
                continue;
            }

            tries = true;
            auto entered = !block.hasNoPredecessors();
            auto onlyInvokes = entered;
            auto thrownInto = false;
            for (auto *pred : block.getPredecessors())
            {
                // (a `throw` in the `try` enters it as a call's exception does)
                auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(pred->getTerminator());
                auto throws = mlir::isa<mlir_ts::ThrowUnwindOp>(pred->getTerminator());
                thrownInto = thrownInto || throws;
                onlyInvokes = onlyInvokes &&
                              (throws || (invokeOp && invokeOp.getUnwindDest() == &block && invokeOp.getNormalDest() != &block));
            }

            // (a pad entered otherwise - a cleanup's end chained to it - is part of the handler that enters it)
            if (!onlyInvokes)
            {
                continue;
            }

            llvm::SetVector<mlir::Block *> handler;
            llvm::SmallVector<mlir::Block *> worklist{&block};
            auto closed = true;
            auto cleanupExit = false;
            while (!worklist.empty())
            {
                auto *next = worklist.pop_back_val();
                if (!handler.insert(next))
                {
                    continue;
                }

                auto *terminator = next->getTerminator();
                // (a catch that ends: the exception taken, the function going on. Not in a block that lets one go on -
                // wasm ends the clause an exception leaves there)
                for (auto &op : *next)
                {
                    closed = closed && (!mlir::isa<mlir_ts::EndCatchOp>(op) || mlir::isa<mlir_ts::EndCleanupOp>(terminator));
                }

                if (terminator->getNumSuccessors() == 0)
                {
                    cleanupExit = cleanupExit || mlir::isa<mlir_ts::EndCleanupOp>(terminator);
                    closed = closed && mlir::isa<mlir_ts::EndCleanupOp, mlir_ts::ThrowCallOp, mlir_ts::UnreachableOp>(terminator);
                }

                for (auto *successor : terminator->getSuccessors())
                {
                    worklist.push_back(successor);
                }
            }

            for (auto *handlerBlock : handler)
            {
                for (auto *pred : handlerBlock->getPredecessors())
                {
                    closed = closed && (handlerBlock == &block || handler.contains(pred));
                }
            }

            auto readsIt = llvm::any_of(handler, [&](mlir::Block *handlerBlock) { return usersBlocks.contains(handlerBlock); });
            if (closed)
            {
                refused = refused || readsIt;
                passHandlers.insert(handler.begin(), handler.end());
            }
            else
            {
                // (a handler a `throw` enters that goes on, a `catch` that ends: its ways on give the count back)
                refused = refused || (cleanupExit && !thrownInto);
            }
        }

        return !refused;
    }

    bool OwnershipInferencePass::handlersGiveBackFor(llvm::ArrayRef<mlir::Value> values)
    {
        llvm::DenseSet<mlir::Block *> usersBlocks;
        auto touched = [&](mlir::Operation *user, mlir::Value used) {
            if (touchesCount(user, used))
            {
                usersBlocks.insert(user->getBlock());
            }
        };

        for (auto value : values)
        {
            if (!value)
            {
                continue;
            }

            if (value.getDefiningOp<mlir_ts::VariableOp>())
            {
                // the slot given a new value, retained, released; what is read out of it, as a value
                for (auto *user : value.getUsers())
                {
                    auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                    if (loadOp && loadOp.getReference() == value)
                    {
                        forEachUse(loadOp.getResult(), touched);
                        continue;
                    }

                    touched(user, value);
                }

                continue;
            }

            forEachUse(value, touched);
        }

        llvm::DenseSet<mlir::Block *> passHandlers;
        auto tries = false;
        return unwindHandlersGiveBack(usersBlocks, passHandlers, tries);
    }

    bool OwnershipInferencePass::holdReadUntilExit(mlir::Operation *read, bool warn)
    {
        if (!countingMode() || read->getNumResults() != 1)
        {
            return false;
        }

        auto value = read->getResult(0);
        auto type = value.getType();
        if (!holdable(type) || fn.countedValues.contains(countedUnitOf(value)))
        {
            return false;
        }

        // a call in a `try` (`ts.Invoke`, `acc += kthrow(p5, p5.cur, 8)` of a getter): a held call's result takes a count
        // for rc's release of it, and an invoke's was given none then (lent counts passed invokes over), so rc's release
        // spent the hold's and the local's freed it again (mm_fuzz --deep --own-fallback 2085r, 2219r). An invoke's
        // result is given that count since (addLentResultCounts, #1326); its hold stays refused
        if (mlir::isa<mlir_ts::InvokeOp>(read))
        {
            return false;
        }

        // every exit gives the local back: a `return`, and a `throw` that leaves the function (`ts.ThrowCall`). An
        // exception leaving it through a handler - a `finally`'s end with nowhere further to unwind (`ts.EndCleanup`
        // with no successor), a `throw` in it - is UnwindReleasePass's: it copies the frame's releases there (the
        // local's, and the count a held call's result takes for rc's release of it, OWN_LENT_COUNT_ATTR_NAME), or puts
        // them on the pad when the handler does not read the value. A release here at such an exit would be a touch of
        // the value's name there, and that pass would copy none of the others (a leak each throw). So:
        // - a handler entered only by invokes, that ends only by unwinding (no catch that ends, no `return`) and is
        //   entered by its pad only, is that pass's: no release of the local here, and no hold where it reads the
        //   value (under own a call that is given it there may move it, and that pass copies nothing past it: rc's
        //   release of a counted call's result was lost each throw, `try { .. } finally { f(n) }`);
        // - any other handler that unwinds out of the function by a cleanup's end: no hold (nothing gives it back
        //   there); its `throw`s and `return`s are given the release here.
        // A `throw` of the held value itself (it goes with the exception) is not held either: the error stays.
        // (plain own's overwrite counts keep a function with a `try` refused themselves: countableOverwrite)
        llvm::SmallVector<mlir::Operation *> exits;
        auto throwsIt = false;
        auto tries = false;
        llvm::DenseSet<mlir::Block *> usersBlocks;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            throwsIt = throwsIt || mlir::isa<mlir_ts::ThrowOp, mlir_ts::ThrowCallOp, mlir_ts::ThrowUnwindOp>(user);
            if (touchesCount(user, used))
            {
                usersBlocks.insert(user->getBlock());
            }
        });
        llvm::DenseSet<mlir::Block *> passHandlers;
        auto refused = !unwindHandlersGiveBack(usersBlocks, passHandlers, tries);
        getFunction().walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::ReturnInternalOp, mlir_ts::ThrowCallOp>(op) &&
                !passHandlers.contains(op->getBlock()))
            {
                exits.push_back(op);
            }

            tries = tries || mlir::isa<mlir_ts::InvokeOp>(op);
        });
        if (exits.empty() || throwsIt || (tries && refused))
        {
            return false;
        }

        // A `let` declared from the read (`let v5 = G.v`) takes it with rc's retain of its own slot, which is the
        // `let`'s and not the read's: counted alone, the read keeps its ops while the `let`'s are decided as own's,
        // and own's give nothing the `let` hands the value to a count. So the `let`s declared from the read, and
        // each local given one of them after (`let w = v5`), may only read it: a field or an element of it, a
        // comparison, a test, a print. Anything else hands it on - a store into a field, an element or a global, a call's
        // argument, an array or object literal, a closure's box, a return - with no count of its own: a double free
        // or a read of freed memory (`G.items[0] = v5`, `G.items.push(v5)`, `new K(v5)`, `[v5]`, `() => w.x`:
        // mm_fuzz --own-fallback 1400025r and the shapes after it). Not held, then: the error stays, as plain own's.
        // A call's result held (`let n15 = g2(.., HG.n); return n15`) keeps its `let`'s ops as rc's: it is not a place
        // read out of something that may free it under the `let` (mm_fuzz --own-fallback --deep 1440211r: not held, its
        // `let`'s retain went and the result returned with no count). Place reads only (`ts.Load`).
        auto handsOnLet = false;
        llvm::SmallVector<mlir_ts::VariableOp> lets;
        llvm::SmallPtrSet<mlir::Operation *, 8> seenLets;
        auto addLet = [&](mlir_ts::VariableOp varOp) {
            if (varOp && isOwningVariable(varOp) && seenLets.insert(varOp).second)
            {
                lets.push_back(varOp);
            }
        };
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
            if (mlir::isa<mlir_ts::LoadOp>(read) && varOp && varOp.getInitializer() == used)
            {
                addLet(varOp);
            }
        });
        for (size_t i = 0; i < lets.size() && !handsOnLet; ++i)
        {
            for (auto *slotUser : lets[i]->getUsers())
            {
                // (the slot itself handed on - a captured `let`'s cell, stored into a closure's box - hands on what
                // it holds)
                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser);
                if (!loadOp || loadOp.getReference() != lets[i].getResult())
                {
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(slotUser);
                    auto intoSlot = storeOp && storeOp.getReference() == lets[i].getResult() &&
                                    storeOp.getValue() != lets[i].getResult();
                    handsOnLet = handsOnLet || !(intoSlot || mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp>(slotUser));
                    continue;
                }

                forEachUse(loadOp.getResult(), [&](mlir::Operation *user, mlir::Value read) {
                    if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user); varOp && varOp.getInitializer() == read)
                    {
                        addLet(varOp);
                        handsOnLet = handsOnLet || !isOwningVariable(varOp);
                        return;
                    }

                    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
                    {
                        auto slot = storeOp.getValue() == read ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                               : mlir_ts::VariableOp();
                        addLet(slot);
                        handsOnLet = handsOnLet || (storeOp.getValue() == read && !(slot && isOwningVariable(slot)));
                        return;
                    }

                    // (a test of it, `z ? z.i : -1`: its cast to a boolean)
                    auto tested = mlir::isa<mlir_ts::CastOp>(user) && user->getNumResults() == 1 &&
                                  mlir::isa<mlir_ts::BooleanType>(user->getResult(0).getType());
                    auto readsIt = tested || mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::LogicalBinaryOp,
                                                       mlir_ts::PrintOp, mlir_ts::RetainOp, mlir_ts::ReleaseOp>(user);
                    handsOnLet = handsOnLet || !readsIt;
                });
            }
        }
        // ...and a field of a record that only borrows it (`{ v: n11.items[0], .. }`, OWN_RECORD_BORROWED_FIELDS_ATTR_NAME)
        // given to a function that writes its parameter's fields (`p3.v = p2.v`, a store plain own refuses and the flag
        // counts): the write releases the field's old value - the hold's count, given back again at the exit
        // (mm_fuzz --own-fallback --classes 1410210: the element freed while its array still held it). Plain own keeps
        // such a record off a field write (a write through a borrowing record keeps it); with the store counted no
        // caller learns of it. A function that only reads the field (own_err_object_literal_counted_read) leaves the
        // hold sound. A call through a value is not known: as a write.
        auto writesParamFields = [&](mlir::Operation *call, unsigned argIndex) {
            auto callOp = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(call);
            auto funcOp = callOp ? mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::FuncOp>(call, callOp.getCalleeAttr())
                                 : mlir_ts::FuncOp();
            if (!funcOp || funcOp.getBody().empty() || argIndex >= funcOp.getBody().front().getNumArguments())
            {
                return true;
            }

            auto writes = false;
            llvm::SmallVector<mlir::Value> work{funcOp.getBody().front().getArgument(argIndex)};
            llvm::SmallPtrSet<mlir::Value, 8> seen;
            while (!work.empty() && !writes)
            {
                auto next = work.pop_back_val();
                if (!seen.insert(next).second)
                {
                    continue;
                }

                for (auto *user : next.getUsers())
                {
                    if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
                    {
                        work.push_back(varOp.getResult());
                    }
                    else if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user); loadOp && loadOp.getReference() == next)
                    {
                        work.push_back(loadOp.getResult());
                    }
                    else if (mlir::isa<mlir_ts::InterfaceSymbolRefOp, mlir_ts::PropertyRefOp>(user))
                    {
                        for (auto *fieldUser : user->getResult(0).getUsers())
                        {
                            auto fieldStore = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                            writes = writes || mlir::isa<mlir_ts::ReleaseSlotOp>(fieldUser) ||
                                     (fieldStore && fieldStore.getReference() == user->getResult(0));
                        }
                    }
                }
            }

            return writes;
        };
        auto intoBorrowedField = [&](mlir_ts::StoreOp storeOp) {
            auto propertyRefOp = storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
            auto aggregate = propertyRefOp ? propertyRefOp.getObjectRef().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!aggregate)
            {
                return false;
            }

            auto position = static_cast<int32_t>(propertyRefOp.getPosition());
            auto borrows = [&](mlir::Operation *op) {
                auto attr = op ? op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME) : mlir::DenseI32ArrayAttr();
                return attr && llvm::is_contained(attr.asArrayRef(), position);
            };
            auto written = false;
            auto givenToWriter = [&](mlir::Value record) {
                forEachUse(record, [&](mlir::Operation *user, mlir::Value used) {
                    if (!isCall(user))
                    {
                        return;
                    }

                    auto args = callArgs(user);
                    for (auto index = 0u; index < args.size(); index++)
                    {
                        written = written || (args[index] == used && writesParamFields(user, index));
                    }
                });
            };
            for (auto *aggregateUser : aggregate->getUsers())
            {
                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(aggregateUser);
                if (!loadOp || loadOp.getReference() != aggregate.getResult())
                {
                    continue;
                }

                // the box the literal is stored into (`ts.New`), and each record made of it (`ts.NewInterface`)
                forEachUse(loadOp.getResult(), [&](mlir::Operation *user, mlir::Value) {
                    auto record = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                    auto *box = record ? record.getReference().getDefiningOp() : nullptr;
                    if (!borrows(box))
                    {
                        return;
                    }

                    givenToWriter(box->getResult(0));
                    forEachUse(box->getResult(0), [&](mlir::Operation *boxUser, mlir::Value) {
                        if (borrows(boxUser) && boxUser->getNumResults() == 1)
                        {
                            givenToWriter(boxUser->getResult(0));
                        }
                    });
                });
            }

            return written;
        };
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            handsOnLet = handsOnLet || (countsFallback && storeOp && storeOp.getValue() == used && intoBorrowedField(storeOp));
        });

        if (handsOnLet)
        {
            return false;
        }

        // The local gives back what it held when the read runs again. In a loop that is sound only while nothing
        // carries the last round's value into this one: a variable given it does (`const p = q; q = q.next; p.next =
        // null` - `p` is the node the read's last run made, used after this run let it go), and so does a block's
        // argument. Such a read stays an error; a value used where it is read, or stored into a field or an array
        // (rc's count for that stays), is dead before the read runs again.
        auto inLoop = [&]() {
            llvm::SmallPtrSet<mlir::Block *, 16> seen;
            llvm::SmallVector<mlir::Block *> pending(read->getBlock()->succ_begin(), read->getBlock()->succ_end());
            while (!pending.empty())
            {
                auto *block = pending.pop_back_val();
                if (block == read->getBlock())
                {
                    return true;
                }

                if (seen.insert(block).second)
                {
                    pending.append(block->succ_begin(), block->succ_end());
                }
            }

            return false;
        };

        auto carried = [&]() {
            auto unit = countedUnitOf(value);
            llvm::SmallVector<mlir::Value> values{value};
            llvm::SmallPtrSet<mlir::Operation *, 16> seen;
            while (!values.empty())
            {
                auto current = values.pop_back_val();
                for (auto &use : current.getUses())
                {
                    auto *user = use.getOwner();
                    // (a call in a `try`, `ts.Invoke`, ends its block: given the value as an argument, it carries it
                    // nowhere - only what it passes on to a successor is, #1395)
                    auto givenToInvoke = false;
                    if (isCall(user) && user->hasTrait<mlir::OpTrait::IsTerminator>() &&
                        llvm::is_contained(callArgs(user), current))
                    {
                        givenToInvoke = true;
                        if (auto branch = mlir::dyn_cast<mlir::BranchOpInterface>(user))
                        {
                            for (unsigned next = 0; next < user->getNumSuccessors(); ++next)
                            {
                                givenToInvoke = givenToInvoke &&
                                                !llvm::is_contained(branch.getSuccessorOperands(next).getForwardedOperands(), current);
                            }
                        }
                    }

                    if (givenToInvoke)
                    {
                        continue;
                    }

                    if (mlir::isa<mlir_ts::VariableOp>(user) || user->hasTrait<mlir::OpTrait::IsTerminator>())
                    {
                        return true;
                    }

                    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                        storeOp && storeOp.getValue() == current && storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>())
                    {
                        return true;
                    }

                    // (the same block under another type: a cast, the value of an optional)
                    if (seen.insert(user).second)
                    {
                        for (auto result : user->getResults())
                        {
                            if (countedUnitOf(result) == unit)
                            {
                                values.push_back(result);
                            }
                        }
                    }
                }
            }

            return false;
        };

        if (inLoop() && carried())
        {
            return false;
        }

        auto location = read->getLoc();
        auto refType = mlir_ts::RefType::get(type);
        mlir::OpBuilder builder(&getContext());
        builder.setInsertionPointToStart(&getFunction().getFunctionBody().front());
        auto empty = builder.create<mlir_ts::DefaultOp>(location, type);
        auto holder = builder.create<mlir_ts::VariableOp>(location, refType, empty, builder.getBoolAttr(false),
                                                          mlir::IntegerAttr());
        holder->setAttr(OWNED_LOCAL_ATTR_NAME, builder.getUnitAttr());

        // the count, then what the local held from the read's last run (a loop round the read), then the local
        setInsertionPointAfterOp(builder, read);
        fn.holdRetains.insert(builder.create<mlir_ts::RetainOp>(location, value).getOperation());
        fn.heldUnits.insert(countedUnitOf(value));
        builder.create<mlir_ts::ReleaseSlotOp>(location, holder);
        builder.create<mlir_ts::StoreOp>(location, value, holder);
        fn.countedValues.insert(countedUnitOf(value));

        for (auto exit : exits)
        {
            builder.setInsertionPoint(exit);
            builder.create<mlir_ts::ReleaseSlotOp>(location, holder);
        }

        if (!warn)
        {
            // (the report that led here is its warning's note: warnCounted)
            return true;
        }

        // (said once the function is known to be built: warnCounted - never beside the errors of one that fails)
        fn.heldWarnings.push_back(location);
        return true;
    }

    // A copyable read on one way into a block that joins it with others giving `undefined` (`u.tags?.[0]`: the element
    // read when `tags` is there): the joining block's argument, whose uses are past the join, where the read's own block
    // does not dominate them and a copy of the read could not be given back (#2043). It is copied at the start of the
    // joining block instead - a copy of the read, or of nothing - and that copy is the read counted. Every other way in
    // gives `undefined`, which owns nothing.
    mlir::Operation *OwnershipInferencePass::copyJoinedBranchRead(mlir::Operation *read)
    {
        if (read->getNumResults() != 1 || !isCopyableValueAt(read, read->getResult(0).getType()))
        {
            return nullptr;
        }

        mlir::Value given = read->getResult(0);
        if (given.hasOneUse())
        {
            if (auto optionalValueOp = mlir::dyn_cast<mlir_ts::OptionalValueOp>(*given.getUsers().begin());
                optionalValueOp && optionalValueOp->getBlock() == read->getBlock())
            {
                given = optionalValueOp->getResult(0);
            }
        }

        auto *terminator = read->getBlock()->getTerminator();
        auto branch = mlir::dyn_cast_or_null<mlir::BranchOpInterface>(terminator);
        if (!branch || terminator->getNumSuccessors() != 1 || !given.hasOneUse() || *given.getUsers().begin() != terminator)
        {
            return nullptr;
        }

        auto forwarded = branch.getSuccessorOperands(0).getForwardedOperands();
        auto found = llvm::find(forwarded, given);
        if (found == forwarded.end())
        {
            return nullptr;
        }

        auto *join = terminator->getSuccessor(0);
        auto argIndex = branch.getSuccessorOperands(0).getProducedOperandCount() + (found - forwarded.begin());
        if (join == read->getBlock() || argIndex >= join->getNumArguments() ||
            !isCopyableValueAt(read, join->getArgument(argIndex).getType()))
        {
            return nullptr;
        }

        for (auto *predecessor : join->getPredecessors())
        {
            if (predecessor == read->getBlock())
            {
                continue;
            }

            auto *other = predecessor->getTerminator();
            auto otherBranch = mlir::dyn_cast<mlir::BranchOpInterface>(other);
            if (!otherBranch)
            {
                return nullptr;
            }

            for (unsigned index = 0; index < other->getNumSuccessors(); ++index)
            {
                if (other->getSuccessor(index) != join)
                {
                    continue;
                }

                auto operands = otherBranch.getSuccessorOperands(index);
                auto produced = operands.getProducedOperandCount();
                auto otherForwarded = operands.getForwardedOperands();
                if (argIndex < produced || argIndex - produced >= otherForwarded.size())
                {
                    return nullptr;
                }

                auto *giving = otherForwarded[argIndex - produced].getDefiningOp();
                if (!giving || !mlir::isa<mlir_ts::OptionalUndefOp, mlir_ts::UndefOp>(giving))
                {
                    return nullptr;
                }
            }
        }

        auto joined = join->getArgument(argIndex);
        mlir::OpBuilder builder(read->getContext());
        builder.setInsertionPointToStart(join);
        auto copy = builder.create<mlir_ts::StringCopyOp>(read->getLoc(), joined.getType(), joined);
        joined.replaceAllUsesExcept(copy, copy);
        return copy;
    }

    void OwnershipInferencePass::countFoldedConstRead(mlir::Operation *read)
    {
        // (a read copied where its way joins others, copyJoinedBranchRead: that copy is the reference held)
        mlir::Operation *joinedCopy = nullptr;
        if (auto *copy = copyJoinedBranchRead(read))
        {
            joinedCopy = copy;
            read = copy;
        }

        auto value = read->getResult(0);
        auto type = value.getType();
        auto copied = isCopyableValueAt(read, type);
        // (not counted after all: the joined copy is taken out again, its uses given the joined value back)
        auto dropJoinedCopy = [&]() {
            if (joinedCopy)
            {
                joinedCopy->getResult(0).replaceAllUsesWith(joinedCopy->getOperand(0));
                joinedCopy->erase();
            }
        };
        // (a closure: an extra owner of its capture box - OwnershipRoutineLogic::retainClosureBoxExtraOwner)
        // (#1252: an interface, or an object that may be missing - `G: I`, `G: C | null` - whose method may give the
        // global a new value, `G.m()`, `G?.m()`: counted as the object is)
        auto objectOrMissing = [](mlir::Type type) {
            auto isObject = [](mlir::Type member) {
                return mlir::isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::NullType, mlir_ts::UndefinedType>(member);
            };
            if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
            {
                type = optionalType.getElementType();
            }

            if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
            {
                return llvm::all_of(unionType.getTypes(), isObject) &&
                       llvm::any_of(unionType.getTypes(), [](mlir::Type member) {
                           return mlir::isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(member);
                       });
            }

            return mlir::isa<mlir_ts::InterfaceType>(type);
        };
        // (an object type's object is counted as a class's is, #2851)
        auto isObjectTypes = mlir::isa<mlir_ts::ObjectType>(type) && !mayHoldDescriptorField(type);
        if (!copied && !isObjectTypes &&
            !mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType, mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(type) &&
            !(fn.globalMethodReads.contains(read) && objectOrMissing(type)))
        {
            dropJoinedCopy();
            return;
        }

        if (fn.countedValues.contains(countedUnitOf(value)))
        {
            dropJoinedCopy();
            return;
        }

        // Where the reference is given back: as liveness over the blocks of the read's region says, for the read and
        // the values seen through it (views). A block it is live into, or the read's own, gives it back after its last
        // use there when it is live out of none of its successors; one it is live out of gives it back on each edge
        // into a successor it is not live into - a `continue` or a `break` past its last use, an early `return`
        // joining the function's exit, the loop's way back to the read. A return or a throw nested in an op before
        // then gives it back right before it. A loop round the read releases it before the read runs again.
        auto *region = read->getParentRegion();
        auto *block = read->getBlock();
        llvm::DenseMap<mlir::Block *, mlir::Operation *> lastUseIn;
        auto usable = true;
        mlir::DominanceInfo dominance(getFunction());
        // the value and what is chosen from it: a select's result, a block's argument it is passed on to
        llvm::SetVector<mlir::Value> chosen;
        llvm::DenseSet<mlir::Value> derived;
        chosen.insert(value);
        for (size_t index = 0; index < chosen.size() && usable; ++index)
        {
            forEachUse(chosen[index], [&](mlir::Operation *user, mlir::Value used) {
                auto *ancestor = region->findAncestorOpInRegion(*user);
                if (!ancestor)
                {
                    usable = false;
                    return;
                }

                // (#1252: a global's read whose method is called - through an interface, a virtual method - is used
                // until the call: the method bound to it, and `this` and the function taken out of that)
                if (fn.globalMethodReads.contains(read) &&
                    mlir::isa<mlir_ts::InterfaceSymbolRefOp, mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp,
                              mlir_ts::GetThisOp, mlir_ts::GetMethodOp>(user) &&
                    user->getNumResults() == 1)
                {
                    chosen.insert(user->getResult(0));
                    return;
                }

                // an interface or a class view of it: the same block, used through the view
                if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
                    castOp && mlir::isa<mlir_ts::InterfaceType, mlir_ts::ClassType>(castOp.getType()))
                {
                    chosen.insert(castOp.getResult());
                    return;
                }

                // Only a use that borrows it: given to another holder (`x = t` of a `let x` read in the next round,
                // a push, a capture, a call's kept argument), its uses there are not read here, so the count can't
                // be given back after them, and a folded `const` has no rc op to give that holder its own
                auto kept = isCall(user) && llvm::any_of(ownedParams(user), [&](int32_t position) {
                    auto args = callArgs(user);
                    return static_cast<size_t>(position) < args.size() && args[position] == used;
                });
                // (what is derived from it - a field's place, a method - is read, written or called through freely;
                // only the derived value itself given to a holder is the block kept)
                auto borrows = (isCall(user) && !kept) || isBorrow(user, used) || derivesFrom(user) ||
                               mlir::isa<mlir::arith::SelectOp>(user) || user->hasTrait<mlir::OpTrait::IsTerminator>();
                if (derived.contains(used))
                {
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                    borrows = !(storeOp && storeOp.getValue() == used) && !mlir::isa<mlir_ts::VariableOp>(user);
                }
                // ...nor stored into a place, a record's borrowing field among them (`f({ v: g.items[0] })`): the uses
                // through what holds it are not read here
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == used)
                {
                    borrows = false;
                }

                // rc's release of a call's result that borrows an argument: not run under own - the result is lent,
                // and the counted read's release is erased (checkPlaceReads' counted reads)
                if (mlir::isa<mlir_ts::ReleaseOp>(user) && used == value && isCall(read) && borrowingCall(value) == read)
                {
                    return;
                }

                // ...and of a call's result that borrows it (`const r = g(h, h.n)`, chosen below): lent, as above
                if (auto *lender = used.getDefiningOp(); mlir::isa<mlir_ts::ReleaseOp>(user) && used != value && lender &&
                                                         isCall(lender) && borrowingCall(used) == lender)
                {
                    return;
                }

                if (!borrows)
                {
                    usable = false;
                    return;
                }

                if (auto selectOp = mlir::dyn_cast<mlir::arith::SelectOp>(user); selectOp && selectOp.getCondition() != used)
                {
                    chosen.insert(selectOp.getResult());
                    return;
                }

                // a branch passing it on: its block's argument, used where the read's block dominates (each path
                // into it then holds the reference), is live into that block
                // (a call in a `try`, `ts.Invoke`, ends its block: the count would go back after it on its successors,
                // which are not placed here - not counted, the error stands)
                if (user->hasTrait<mlir::OpTrait::IsTerminator>() && isCall(user))
                {
                    usable = false;
                    return;
                }

                if (user->hasTrait<mlir::OpTrait::IsTerminator>())
                {
                    auto branch = mlir::dyn_cast<mlir::BranchOpInterface>(user);
                    if (!branch || user != ancestor)
                    {
                        usable = false;
                        return;
                    }

                    for (unsigned next = 0; next < user->getNumSuccessors(); ++next)
                    {
                        auto forwarded = branch.getSuccessorOperands(next).getForwardedOperands();
                        for (auto [position, operand] : llvm::enumerate(forwarded))
                        {
                            if (operand != used)
                            {
                                continue;
                            }

                            auto *successor = user->getSuccessor(next);
                            auto argIndex = branch.getSuccessorOperands(next).getProducedOperandCount() + position;
                            if (successor == block || !dominance.dominates(block, successor) ||
                                argIndex >= successor->getNumArguments())
                            {
                                usable = false;
                                return;
                            }

                            chosen.insert(successor->getArgument(argIndex));
                        }
                    }

                    return;
                }

                auto &last = lastUseIn[ancestor->getBlock()];
                if (!last || last->isBeforeInBlock(ancestor))
                {
                    last = ancestor;
                }

                // a block read out of a place in it (`const c = e.child`, `e.name`, `e.items`): under it, freed with
                // it, so its uses hold it too - and it is kept by no other holder, as it is
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                    loadOp && derived.contains(used) && ownsHeap(loadOp.getResult()))
                {
                    chosen.insert(loadOp.getResult());
                }

                // a call's result its facts say borrows it (`const r = g(h, h.n)` of a `g` returning its argument): the
                // same block, lent back - its uses hold it too, the count given back after them, not after the call
                if (isCall(user) && user->getNumResults() == 1)
                {
                    auto args = callArgs(user);
                    if (llvm::any_of(resultBorrowsAll(user), [&](int index) {
                            return static_cast<size_t>(index) < args.size() && args[index] == used;
                        }))
                    {
                        chosen.insert(user->getResult(0));
                    }
                }

                // a place in it, a method of it, its `this`: what is read or called through that uses it too
                // (`e.v` is a PropertyRef, then the Load through it)
                if (derivesFrom(user))
                {
                    for (auto result : user->getResults())
                    {
                        chosen.insert(result);
                        derived.insert(result);
                    }
                }
            });
        }

        if (!usable || lastUseIn.empty())
        {
            dropJoinedCopy();
            // --own-fallback=count: where the real run still refuses the function, the read is held (holdRefusedBorrows).
            // Not here: the real run may accept it as it is, and then the flag changes nothing
            if (!copied && countsFallback)
            {
                fn.foldedReadsLeft.push_back(read);
            }

            return;
        }

        // the blocks a path from the read reaches
        llvm::SetVector<mlir::Block *> reached;
        reached.insert(block);
        for (size_t index = 0; index < reached.size(); ++index)
        {
            for (auto *next : reached[index]->getSuccessors())
            {
                reached.insert(next);
            }
        }

        llvm::DenseSet<mlir::Block *> liveIn;
        auto liveOut = [&](mlir::Block *from) {
            return llvm::any_of(from->getSuccessors(), [&](mlir::Block *next) { return liveIn.contains(next); });
        };
        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto *candidate : reached)
            {
                // the read's own block starts with a new reference each time it runs
                if (candidate == block || liveIn.contains(candidate))
                {
                    continue;
                }

                if (lastUseIn.count(candidate) || liveOut(candidate))
                {
                    liveIn.insert(candidate);
                    changed = true;
                }
            }
        }

        struct Place
        {
            mlir::Operation *op;
            bool after;
        };
        llvm::SmallVector<Place> places;
        llvm::SmallVector<std::pair<mlir::Block *, unsigned>> edges;
        auto leaves = false;
        for (auto *holding : reached)
        {
            if (holding != block && !liveIn.contains(holding))
            {
                continue;
            }

            auto out = liveOut(holding);
            auto found = lastUseIn.find(holding);
            auto *last = found != lastUseIn.end() ? found->second : nullptr;
            if (!out && !last)
            {
                // the read's block with no use after it: its successors are all it is live into, or it is dead
                if (holding == block)
                {
                    places.push_back({read, true});
                }

                continue;
            }

            // a return or a throw nested before where the reference goes back, and a top-level throw there
            auto *from = holding == block ? read->getNextNode() : &holding->front();
            auto *to = out ? holding->getTerminator() : last;
            for (auto *op = from; op && op != to; op = op->getNextNode())
            {
                op->walk([&](mlir::Operation *nested) {
                    if (mlir::isa<mlir_ts::ReturnOp, mlir_ts::ReturnValOp, mlir_ts::ReturnInternalOp, mlir_ts::ThrowOp>(nested))
                    {
                        places.push_back({nested, false});
                    }
                    else if (mlir::isa<mlir_ts::BreakOp, mlir_ts::ContinueOp>(nested))
                    {
                        // (none is left: the affine lowering, which runs first, makes a loop's break and continue
                        // branches, which the edges below follow. One here would be a structured loop's, whose way out
                        // is not read: refused, in case)
                        leaves = true;
                    }
                });
            }

            if (!out)
            {
                places.push_back({last, true});
                continue;
            }

            auto *terminator = holding->getTerminator();
            if (!mlir::isa<mlir::BranchOpInterface>(terminator) && terminator->getNumSuccessors() > 0)
            {
                leaves = true;
                continue;
            }

            for (unsigned index = 0; index < terminator->getNumSuccessors(); ++index)
            {
                // a call's way out by an exception (#1266): its unwind block begins with the landing pad, and a
                // block of releases put before it is refused at lowering ("first operation in unwind destination
                // should be a llvm.landingpad"). The release there is UnwindReleasePass's: it copies the normal
                // path's releases onto the call's unwind, after a landing pad of its own
                if (isUnwindEdge(terminator, index))
                {
                    continue;
                }

                if (!liveIn.contains(terminator->getSuccessor(index)))
                {
                    edges.push_back({holding, index});
                }
            }
        }

        if (leaves)
        {
            dropJoinedCopy();
            // --own-fallback=count: where the real run still refuses the function, the read is held (holdRefusedBorrows).
            // Not here: the real run may accept it as it is, and then the flag changes nothing
            if (!copied && countsFallback)
            {
                fn.foldedReadsLeft.push_back(read);
            }

            return;
        }

        mlir::OpBuilder builder(read->getContext());
        setInsertionPointAfterOp(builder, read);

        // a call's result lent by an argument, no name holding it (`k.add(k.first())`, TSLANG 240): rc's release of
        // the temporary, where its statement ends, gives back the count taken here - as rc's callee's count would be
        if (!copied && isCall(read) && borrowingCall(value) == read && rootOf(value) == value &&
            llvm::any_of(value.getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::ReleaseOp>(user); }))
        {
            builder.create<mlir_ts::RetainOp>(read->getLoc(), value)->setAttr(OWN_LENT_COUNT_ATTR_NAME, builder.getUnitAttr());
            fn.countedValues.insert(countedUnitOf(value));
            return;
        }

        mlir::Value held = value;
        mlir::Operation *acquired = nullptr;
        if (joinedCopy)
        {
            acquired = joinedCopy;
        }
        else if (copied)
        {
            auto copy = builder.create<mlir_ts::StringCopyOp>(read->getLoc(), type, value);
            value.replaceAllUsesExcept(copy, copy);
            held = copy;
            acquired = copy;
        }
        else
        {
            acquired = builder.create<mlir_ts::RetainOp>(read->getLoc(), value);
            fn.countedValues.insert(countedUnitOf(value));
        }

        for (auto &place : places)
        {
            if (place.after)
            {
                // (after the read itself is after the copy or the retain just made)
                setInsertionPointAfterOp(builder, place.op == read ? acquired : place.op);
            }
            else
            {
                builder.setInsertionPoint(place.op);
            }

            builder.create<mlir_ts::ReleaseOp>(place.op->getLoc(), held);
        }

        // an edge: before the terminator when it is the block's only way on, else in a block of its own on the edge
        for (auto [from, index] : edges)
        {
            auto *terminator = from->getTerminator();
            auto loc = terminator->getLoc();
            if (terminator->getNumSuccessors() == 1)
            {
                builder.setInsertionPoint(terminator);
                builder.create<mlir_ts::ReleaseOp>(loc, held);
                continue;
            }

            auto *join = terminator->getSuccessor(index);
            auto operands = mlir::cast<mlir::BranchOpInterface>(terminator).getSuccessorOperands(index);
            llvm::SmallVector<mlir::Value> forwarded(operands.getForwardedOperands());
            auto *split = new mlir::Block();
            split->insertAfter(from);
            builder.setInsertionPointToEnd(split);
            builder.create<mlir_ts::ReleaseOp>(loc, held);
            builder.create<mlir::cf::BranchOp>(loc, join, forwarded);
            if (!forwarded.empty())
            {
                operands.erase(0, forwarded.size());
            }

            terminator->setSuccessor(split, index);
        }
    }

    void OwnershipInferencePass::countRefusedValues(const llvm::SetVector<mlir::Operation *> &erased)
    {
        // the value each report is about (its subject, SubjectScope), and its first report
        llvm::DenseMap<mlir::Value, const RecordedDiagnostic *> reportOf;
        for (auto &[subject, recorded] : fn.dryRunCapture)
        {
            if (auto unit = countedUnitOf(subject))
            {
                reportOf.try_emplace(unit, &recorded);
            }
        }

        if (reportOf.empty())
        {
            return;
        }

        // The `let`s the repair gives another shape, which plain own accepts in that shape: its fresh
        // values into a holder (splitBorrowingLets), or each value it is given a borrow of its owner
        // (classifyLocalBorrowingLets, as the real run will, asked now with the dry run's facts). A report
        // the repair resolves is never counted, so the flag decides such a `let` as plain own does.
        // Counted and reshaped too, its rc ops would no longer be whole (the holder takes the releases
        // of its assignments, a borrower's retains go) and its block would be freed while the place it
        // was read from still holds it. Where the guess misses, the two repairs leave a counted `let`
        // alone, and one that is reshaped but still refused is reported again, about a value nobody
        // counted.
        llvm::SmallPtrSet<mlir::Operation *, 4> repairedLets;
        for (auto *candidate : splitLetCandidates)
        {
            llvm::SmallVector<mlir_ts::StoreOp> fresh;
            llvm::SmallVector<mlir::Operation *> exits;
            if (splitsLet(mlir::cast<mlir_ts::VariableOp>(candidate), fresh, exits))
            {
                repairedLets.insert(candidate);
            }
        }

        {
            // (analyze's dominance is gone with its call: this one is asked for here)
            mlir::DominanceInfo dominanceInfo(getFunction());
            dominance = &dominanceInfo;
            auto dominanceGone = llvm::make_scope_exit([&]() { dominance = nullptr; });
            classifyLocalBorrowingLets();
            repairedLets.insert(run.localBorrowingLets.begin(), run.localBorrowingLets.end());
            run.localBorrowingLets.clear();
        }

        // The retains the dry run could not erase (the set makeStringCopies walks), the reads it lent
        // to a call that may free them (callCopies), and a value reported that a call keeps (rc gives
        // a keeping call no retain: retainKeptCountedArguments makes one for each). A string gets its
        // copy first, as today; one copyForRetain refuses is refused.
        llvm::SetVector<mlir::Value> refused;
        llvm::SmallVector<mlir::Operation *> retains;
        // (not the share a call's lent result has of a merge, which own itself made: noteMergedCalls)
        auto isLentShare = [](mlir::Operation *op) {
            return op->hasAttr(OWN_MERGE_SHARE_ATTR_NAME) && op->hasAttr(OWN_LENT_COUNT_ATTR_NAME);
        };
        getFunction()->walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op) && !erased.contains(op) && !isLentShare(op) &&
                !run.captureRetains.contains(op) && !run.fieldBorrowRetains.contains(op) && !touchesHandle(op))
            {
                retains.push_back(op);
            }
        });

        for (auto *retain : retains)
        {
            auto unit = countedUnitOfOp(retain);
            if (!unit)
            {
                continue;
            }

            auto type = unit.getType();
            if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type); refType && unit.getDefiningOp<mlir_ts::VariableOp>())
            {
                type = refType.getElementType();
            }

            if (isCopyableValueAt(retain, type) && copyForRetain(retain))
            {
                continue;
            }

            refused.insert(unit);
        }

        for (auto [read, call] : run.callCopies)
        {
            if (!isCopyableValueAt(call, read->getResult(0).getType()) && !isHandle(read->getResult(0)))
            {
                refused.insert(countedUnitOf(read->getResult(0)));
                // ...and, for the result of calls that lend what they are given (`ys.push(id(xs[0]))`), what they lend:
                // the object read out of the array is the one counted, as when it is kept straight
                for (auto *lender = read; lender && isCall(lender) && lender->getNumResults() == 1;)
                {
                    auto borrows = resultBorrowsAll(lender);
                    auto args = callArgs(lender);
                    if (borrows.size() != 1 || borrows.front() < 0 || static_cast<size_t>(borrows.front()) >= args.size())
                    {
                        break;
                    }

                    auto lent = rootOf(args[borrows.front()]);
                    refused.insert(countedUnitOf(lent));
                    lender = lent.getDefiningOp();
                }
            }
        }

        getFunction()->walk([&](mlir::Operation *op) {
            if (!isCall(op))
            {
                return;
            }

            auto args = callArgs(op);
            for (auto index : ownedParams(op))
            {
                if (static_cast<size_t>(index) >= args.size() || !reportOf.count(countedUnitOf(args[index])))
                {
                    continue;
                }

                // (a value the repair copies for that call - a string, `any`: callCopies - is given its
                // copy as without the flag, never a count)
                auto copied = llvm::any_of(run.callCopies, [&](auto &copy) {
                    return copy.second == op && rootOf(copy.first->getResult(0)) == rootOf(args[index]) &&
                           isCopyableValueAt(op, copy.first->getResult(0).getType());
                });
                if (!copied)
                {
                    refused.insert(countedUnitOf(args[index]));
                }
            }
        });

        // a value used after its move: the second taker keeps rc's retain, counted (the first's was erased as the move)
        // (not a value the repair copies - a string, `any`: plain own accepts it with its copy, and a program plain
        // own accepts is never counted)
        // a `let` lent to a call and given a new value before the call takes it: counted (makeStringCopies gives the
        // value its count for the call)
        for (auto [read, call, value] : fn.reassignedArguments)
        {
            auto unit = countedUnitOf(value);
            if (unit && !isCopyableValueAt(call, value.getType()))
            {
                refused.insert(unit);
            }
        }

        for (auto subject : fn.usedAfterMoves)
        {
            auto unit = countedUnitOf(subject);
            auto *def = unit ? unit.getDefiningOp() : nullptr;
            if (!def)
            {
                continue;
            }

            auto type = unit.getType();
            if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type); refType && mlir::isa<mlir_ts::VariableOp>(def))
            {
                type = refType.getElementType();
            }

            // (a string own did not copy there - it reports the use, so it gave it no copy - counts as an object does,
            // as countable has it; `any` and `@copies` arrays stay copies)
            if (!isCopyableValueAt(def, type) || isCopyableString(type))
            {
                refused.insert(unit);
            }
        }

        for (auto unit : refused)
        {
            // (a borrowing record's box is counted as a record or not at all: countRefusedRecords)
            auto recordLocal = unit ? unit.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!unit || fn.countedValues.contains(unit) ||
                (unit.getDefiningOp() && unit.getDefiningOp()->hasAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME)) ||
                (recordLocal && !unboxedRecordFields(recordLocal).empty()))
            {
                continue;
            }

            // counted with its group, or not at all: when a report is about one of the group;
            // warned once, with that report
            llvm::SetVector<mlir::Value> group;
            auto okGroup = countedGroup(unit, group) || countedGroupWithLentResults(unit, group);
            if (getenv("OWNDBG"))
            {
                llvm::errs() << "DBGCNT unit=" << unit << " group=" << okGroup << " size=" << group.size()
                             << " report=" << llvm::any_of(group, [&](mlir::Value m) { return reportOf.count(m) > 0; }) << "\n";
            }
            if (!okGroup)
            {
                continue;
            }

            // a `let` the repair reshapes is what plain own repairs: never counted (repairedLets)
            auto repaired = llvm::any_of(group, [&](mlir::Value member) {
                auto *def = member.getDefiningOp();
                return def && repairedLets.contains(def);
            });
            if (repaired)
            {
                continue;
            }

            const RecordedDiagnostic *report = nullptr;
            for (auto member : group)
            {
                if (auto found = reportOf.find(member); found != reportOf.end())
                {
                    report = found->second;
                    break;
                }
            }

            if (!report)
            {
                continue;
            }

            // A store of a member whose release of the place's old value (rc's, right after the
            // member's retain) the dry run erased as part of another value's move or borrow (`p.v =
            // p.v; p.v = p.v`: the first read's retain is erased with the second store's release).
            // Counted, the member keeps its retain but that release stays erased, and the release of
            // the first store - which rc's erased retain held up - frees the block the field still
            // holds. Not counted: the error stays.
            auto claimed = false;
            getFunction()->walk([&](mlir::Operation *op) {
                if (claimed || !mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op) || erased.contains(op))
                {
                    return;
                }

                // rc's store into a place: the retain of the value, the release of the place's old
                // value, the store
                auto unit = countedUnitOfOp(op);
                auto release = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(op->getNextNode());
                auto storeOp = release ? mlir::dyn_cast_or_null<mlir_ts::StoreOp>(release->getNextNode()) : mlir_ts::StoreOp();
                claimed = unit && group.contains(unit) && storeOp && storeOp.getReference() == release.getSlot() &&
                          !release.getSlot().getDefiningOp<mlir_ts::VariableOp>() && countedUnitOf(storeOp.getValue()) == unit &&
                          erased.contains(release);
            });
            if (claimed)
            {
                continue;
            }

            fn.countedValues.insert(group.begin(), group.end());
            fn.countedOrder.push_back(unit);
            fn.dryRunDiagnostics.try_emplace(unit, *report);
        }
    }

    // --own-fallback=count: a local that holds only method values - declared from one, given only method values (`let m =
    // v.get`, `m = w.get`) - is counted through its values' tags (methodValueOf; own fallback method values design)
    bool OwnershipInferencePass::holdsOnlyMethodValues(mlir::Value slot)
    {
        auto varOp = slot ? slot.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!countsFallback || !varOp || !varOp.getInitializer() || !methodValueOf(varOp.getInitializer()))
        {
            return false;
        }

        return llvm::all_of(slot.getUsers(), [&](mlir::Operation *user) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            return !storeOp || storeOp.getReference() != slot || methodValueOf(storeOp.getValue());
        });
    }

    bool OwnershipInferencePass::countedGroup(mlir::Value unit, llvm::SetVector<mlir::Value> &group)
    {
        // The values one block's rc ops pass between in this function: a local and each value it is
        // declared from or assigned, a value and each local declared from it, a field read the
        // signature pass made in place of a local's value and that value. They keep rc's ops together
        // or not at all: a local counted alone keeps a release of a value own let it borrow, a value
        // counted alone may be moved into a local own then erases the release of.
        auto add = [&](mlir::Value value) {
            // (a literal is not skipped: it is no root rc and own count alike, so its group is refused)
            // (the default value of a `let` declared without one is null: nothing to count - USER RULING 2026-11-28)
            if (value && !holdsNoBlock(value) && !value.getDefiningOp<mlir_ts::DefaultOp>())
            {
                group.insert(countedUnitOf(value));
            }
        };

        group.insert(unit);
        for (size_t i = 0; i < group.size(); ++i)
        {
            auto member = group[i];
            if (!countable(member))
            {
                return false;
            }

            // a tagged union's payload, a closure: the counted retain under own has nothing to go
            // through (OwnershipRoutineLogic::canCountRetainOf), so it stays an error here, at its place
            auto memberType = member.getType();
            if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(memberType); refType && member.getDefiningOp<mlir_ts::VariableOp>())
            {
                memberType = refType.getElementType();
            }

            // ...nor an object that may have a field of one: a counted object can reach any take of a
            // field out of it (a call's result, through any function), and a take cannot give such a
            // field's value an owner. So no counted object has one, and every take may empty it.
            if ((reachedThroughDescriptor(memberType) && !holdsOnlyMethodValues(member) && !(countsFallback && methodValueOf(member))) ||
                mayHoldDescriptorField(memberType))
            {
                return false;
            }

            if (auto varOp = member.getDefiningOp<mlir_ts::VariableOp>())
            {
                // (an array literal it is declared from is the local's: its count is the local's, nothing else has it -
                // literalDeclarationRetain)
                auto index = -1;
                if (!isParameterSlot(varOp, index) &&
                    !(varOp.getInitializer() && literalDeclarationRetain(varOp, countedUnitOf(varOp.getInitializer()))))
                {
                    add(varOp.getInitializer());
                }

                for (auto *user : member.getUsers())
                {
                    // (a value given with a share of its own, OWN_MERGE_SHARE_ATTR_NAME: the slot's from then on)
                    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                        storeOp && storeOp.getReference() == member && !isMergeShareUse(storeOp, storeOp.getValue()))
                    {
                        add(storeOp.getValue());
                    }

                    // ...and each local declared from or given a read of it (`const n16 = n15`): rc
                    // retains for that local and releases it, and own may erase the one and keep the
                    // other as a move out of the counted local, which it no longer is
                    auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                    if (!loadOp || loadOp.getReference() != member)
                    {
                        continue;
                    }

                    forEachUse(loadOp.getResult(), [&](mlir::Operation *readUser, mlir::Value used) {
                        auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(readUser);
                        if (varOp && varOp.getInitializer() == used && isOwningVariable(varOp))
                        {
                            group.insert(varOp.getResult());
                        }

                        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(readUser);
                        auto slot = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                                         : mlir_ts::VariableOp();
                        if (slot && slot.getResult() != member && isOwningVariable(slot))
                        {
                            group.insert(slot.getResult());
                        }
                    });
                }

                continue;
            }

            if (auto partner = fieldReadPartner(member))
            {
                group.insert(partner);
            }

            // A select of the member (`set ? n : m`): rc retains what it selects where it is taken and releases both
            // values where the statement ends, and own decides the select as a move of both (selectMoves). Counted, the
            // member keeps its release while the select's retain goes - the value selected and returned freed (the
            // looped own_err_select_used_after). The select and its other value are counted with it: rc's ops whole.
            if (auto selectOp = member.getDefiningOp<mlir::arith::SelectOp>())
            {
                add(selectOp.getTrueValue());
                add(selectOp.getFalseValue());
            }

            for (auto *user : member.getUsers())
            {
                if (auto selectOp = mlir::dyn_cast<mlir::arith::SelectOp>(user);
                    selectOp && selectOp.getCondition() != member)
                {
                    group.insert(selectOp.getResult());
                }
            }

            forEachUse(member, [&](mlir::Operation *user, mlir::Value used) {
                auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
                if (varOp && varOp.getInitializer() == used && isOwningVariable(varOp))
                {
                    group.insert(varOp.getResult());
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto slot = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                                 : mlir_ts::VariableOp();
                if (slot && isOwningVariable(slot))
                {
                    group.insert(slot.getResult());
                }
            });
        }

        // A value something borrows - an array literal's or a rest argument's element, a capture of a
        // closure or a literal's box, a value boxed in an `any` and cast back, a store into a borrowing
        // field, a `let` borrowing a merge (classifyClosures, classifyLiteralCaptures,
        // classifyStateBoxes, classifyBorrowingFields, classifyArgumentArrays,
        // classifyLocalBorrowingArrays, classifyBorrowingBoxes, borrowsThroughMerge): rc's retain for
        // the borrower goes, and the borrower's release is shallow or none. Counted, the retain would be
        // kept (keepCountedOps) and nothing would give it back - a leak. Its ops are not whole, so it
        // is not counted: it stays an error. (The view's report, classifyArrayViews, has no subject.)
        auto borrowed = [&](const llvm::DenseSet<mlir::Operation *> &retains) {
            return llvm::any_of(retains, [&](mlir::Operation *retain) {
                auto unit = countedUnitOfOp(retain);
                return unit && group.contains(unit);
            });
        };

        if (borrowed(run.fieldBorrowRetains) || borrowed(run.captureRetains) || borrowed(run.mergeBorrowRetains))
        {
            return false;
        }

        // A value put into a field of a record held by value (`{ v: n, items: [n] }` built in a local
        // or a box, a tuple): rc takes that field's count with a retain of the whole record when it is
        // boxed or copied, not with a retain of the value, and own erases that retain while the
        // record's release still goes through its fields. The member's ops are not whole, so it is
        // not counted: it stays an error.
        auto intoRecord = [&](mlir::Value value) {
            auto found = false;
            forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
                if (mlir::isa<mlir_ts::CreateTupleOp, mlir_ts::InsertPropertyOp>(user))
                {
                    // --own-fallback=count: a tuple literal nested in a tuple local's literal or in an object literal's
                    // field (literalTupleOperand) gives the value a count of its own where it is made (keepCountedOps)
                    found = found || !literalTupleOperand(user);
                    return;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto refOp = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                                                   : mlir_ts::PropertyRefOp();
                if (!refOp || !mlir::isa<mlir_ts::RefType, mlir_ts::ValueRefType>(refOp.getObjectRef().getType()))
                {
                    return;
                }

                // (a closure's capture box is not a record: what it captures is counted through the
                // capture's own ops, captureRetains)
                if (auto *boxDef = refOp.getObjectRef().getDefiningOp(); boxDef && boxDef->hasAttr(CAPTURE_BOX_ATTR_NAME))
                {
                    return;
                }

                // (a store with a retain of its own, as an assignment to the field after the record
                // is made has - `a.item = x` - takes its count as any field store does)
                for (auto *prev = storeOp->getPrevNode(); prev; prev = prev->getPrevNode())
                {
                    if (mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::ReleaseOp>(prev))
                    {
                        continue;
                    }

                    if (mlir::isa<mlir_ts::RetainOp>(prev) && rootOf(prev->getOperand(0)) == rootOf(used))
                    {
                        return;
                    }

                    break;
                }

                // --own-fallback=count: a field of an object literal being built in a local (`{ start: p, .. }`) is given
                // a count of its own where it is stored (countedLiteralFieldStores, keepCountedOps): the record's release
                // gives back that one, the member's own release its own
                if (literalFieldStore(storeOp))
                {
                    return;
                }

                found = true;
            });
            return found;
        };

        for (auto member : group)
        {
            if (!member.getDefiningOp<mlir_ts::VariableOp>())
            {
                if (intoRecord(member))
                {
                    return false;
                }

                continue;
            }

            for (auto *user : member.getUsers())
            {
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user); loadOp && intoRecord(loadOp.getResult()))
                {
                    return false;
                }
            }
        }

        // ...and each retain that would be kept (markCountedRetains), or made for a parameter that
        // keeps the value (retainKeptCountedArguments), is of the type the retain has, not the member's:
        // a tuple made a tagged union's payload on its way into a `T | null` field is retained as the
        // union, which under own has nothing to go through either. Refused here, it stays own's error at
        // its place, not a lowering failure.
        auto uncountable = [&](mlir::Type type) {
            if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
            {
                type = refType.getElementType();
            }

            return reachedThroughDescriptor(type) || mayHoldDescriptorField(type);
        };

        auto refusedRetain = false;
        getFunction()->walk([&](mlir::Operation *op) {
            if (refusedRetain)
            {
                return;
            }

            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op))
            {
                auto unit = countedUnitOfOp(op);
                // (a method value is counted through its object's tag, and so is a local holding only method values:
                // methodValueOf, holdsOnlyMethodValues)
                refusedRetain = unit && group.contains(unit) && uncountable(op->getOperand(0).getType()) &&
                                !(countsFallback && (methodValueOf(op->getOperand(0)) || holdsOnlyMethodValues(op->getOperand(0))));
                return;
            }

            if (!isCall(op))
            {
                return;
            }

            auto args = callArgs(op);
            for (auto index : ownedParams(op))
            {
                if (static_cast<size_t>(index) < args.size() && group.contains(countedUnitOf(args[index])) &&
                    uncountable(args[index].getType()))
                {
                    refusedRetain = true;
                    return;
                }
            }
        });

        return !refusedRetain;
    }

    void OwnershipInferencePass::retainKeptCountedArguments()
    {
        getFunction()->walk([&](mlir::Operation *op) {
            if (!isCall(op))
            {
                return;
            }

            // one count for each kept parameter a counted value is given to, less the retains made
            // right before the call already (callCopies: of the read the argument is a view of)
            auto args = callArgs(op);
            llvm::MapVector<mlir::Value, llvm::SmallVector<mlir::Value>> kept;
            for (auto index : ownedParams(op))
            {
                if (static_cast<size_t>(index) < args.size() && fn.countedValues.contains(countedUnitOf(args[index])))
                {
                    kept[rootOf(args[index])].push_back(args[index]);
                }
            }

            for (auto &[root, given] : kept)
            {
                // (not a lent call result's count, OWN_LENT_COUNT_ATTR_NAME: that one is for rc's release of the result,
                // which stays after the call, never the keeper's. A call in a `try` puts it at the top of its normal block,
                // right before the next call there: `try { k.setN(k.first()) } finally {}` gave the kept `n` no count
                // and rc's release freed `arr[0]` under the array, #1320)
                size_t retained = 0;
                for (auto *prev = op->getPrevNode(); prev && mlir::isa<mlir_ts::RetainOp>(prev); prev = prev->getPrevNode())
                {
                    retained += rootOf(prev->getOperand(0)) == root && !prev->hasAttr(OWN_LENT_COUNT_ATTR_NAME) ? 1 : 0;
                }

                // ...and the one made right after the read of a `let` given a new value before this call takes it
                // (makeStringCopies: that count is the one the callee keeps)
                if (auto found = fn.reassignedKeptCounts.find({op, root}); found != fn.reassignedKeptCounts.end())
                {
                    retained += found->second;
                }

                mlir::OpBuilder builder(op);
                for (auto i = retained; i < given.size(); ++i)
                {
                    builder.create<mlir_ts::RetainOp>(op->getLoc(), given[i]);
                }
            }
        });
    }

    void OwnershipInferencePass::addLentResultCounts(const llvm::SetVector<mlir::Operation *> &toErase)
    {
        if (fn.countedValues.empty())
        {
            return;
        }

        llvm::SmallVector<mlir::Operation *> calls;
        getFunction()->walk([&](mlir::Operation *op) {
            if (!isCall(op) || op->getNumResults() != 1)
            {
                return;
            }

            // a call in a `try` (`ts.Invoke`): the count is taken at the top of its normal block, where the result
            // arrives (on the unwind it returned nothing) - so only where that block is entered from the invoke alone.
            // Passed over, a `let` given the result of `g2(HG.n, ..)` (a `g2` handing back its argument itself) in a `try`
            // gave back at its release the count the hold had taken, and the hold's freed `HG.n` under `HG` (#1326)
            if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op);
                invokeOp && (invokeOp.getNormalDest() == invokeOp.getUnwindDest() || !invokeOp.getNormalDest()->getSinglePredecessor()))
            {
                return;
            }

            auto result = op->getResult(0);
            if (borrowingCall(result) != op || !holdable(result.getType()))
            {
                return;
            }

            // taken already (holdRefusedBorrows, countLetsUsedAfterCalls)
            auto taken = false;
            // rc's release of it that stays: the temporary's, or those of the `let` declared from it
            auto released = false;
            // (the count taken already: by the repairs, marked so. Any other retain of it is some holder's own -
            // rc's for a store, the hidden local's that holds it (holdReadUntilExit) - and that holder gives it
            // back: `k.self()` held and released as a temporary lost `k` one count each round, mm_fuzz 700204)
            for (auto *user : result.getUsers())
            {
                taken = taken || (mlir::isa<mlir_ts::RetainOp>(user) && !toErase.contains(user) &&
                                  user->hasAttr(OWN_LENT_COUNT_ATTR_NAME));
                // A release of a lent result that stays is rc's, of the count own's callee never took - whether the
                // result is in a counted value's group, or is read off a counted value and so was not looked at by
                // the check that erases the release of a borrow (`let n = k.at(i)` of a counted `k`)
                if (mlir::isa<mlir_ts::ReleaseOp>(user))
                {
                    released = released || !toErase.contains(user);
                }
                else if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user); varOp && varOp.getInitializer() == result)
                {
                    for (auto *slotUser : varOp.getResult().getUsers())
                    {
                        released = released || (mlir::isa<mlir_ts::ReleaseSlotOp>(slotUser) && !toErase.contains(slotUser));
                        taken = taken || (mlir::isa<mlir_ts::RetainSlotOp>(slotUser) && !toErase.contains(slotUser));
                    }
                }
                // ...or of the local it is assigned to (`p = g(GA[0], p.v)` of a `g` that hands back its first
                // argument: the local's releases gave back a count nothing had taken, and the element was freed
                // under the array - mm_fuzz --deep --own-fallback, 660293)
                // (not the hidden local a hold made for it: the hold took the count its releases give back - #1245, one
                // more count taken here was never given back)
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                         storeOp && storeOp.getValue() == result && storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() &&
                         !isHoldStore(storeOp))
                {
                    // (the store that declares a local of a `try`: its retain is right after it, as a declared local's above)
                    auto *declarationRetain = declarationRetainOf(user);
                    taken = taken || (declarationRetain && !toErase.contains(declarationRetain));
                    for (auto *slotUser : storeOp.getReference().getUsers())
                    {
                        released = released || (mlir::isa<mlir_ts::ReleaseSlotOp>(slotUser) && !toErase.contains(slotUser));
                    }
                }
            }

            if (released && !taken)
            {
                calls.push_back(op);
            }
        });

        for (auto *call : calls)
        {
            mlir::OpBuilder builder(&getContext());
            setInsertionPointAfterOp(builder, call);
            auto retain = builder.create<mlir_ts::RetainOp>(call->getLoc(), call->getResult(0));
            retain->setAttr(OWN_LENT_COUNT_ATTR_NAME, builder.getUnitAttr());
            // (a kept count, as a counted value's: the lowering takes it)
            retain->setAttr(OWN_COUNTED_ATTR_NAME, builder.getUnitAttr());
        }
    }

    void OwnershipInferencePass::hoistCountedNamedReads()
    {
        // (after the real run, its counts final: any run may have recorded them, readCountable; a retain the runs
        // erased is gone from the function, and moves nowhere)
        if (fn.namedReadHoists.empty())
        {
            return;
        }

        // (the read too: a run may have replaced it - a field taken out of a named object, `const v = r.value`)
        llvm::SmallPtrSet<mlir::Operation *, 32> live;
        getFunction()->walk([&](mlir::Operation *op) { live.insert(op); });
        for (auto [read, retain] : fn.namedReadHoists)
        {
            // (and still the pair it was: a freed op's memory may be another op's now)
            if (!live.contains(retain) || !live.contains(read) || !mlir::isa<mlir_ts::LoadOp>(read) ||
                !mlir::isa<mlir_ts::RetainOp>(retain) || retain->getOperand(0) != read->getResult(0))
            {
                continue;
            }

            if (fn.countedValues.contains(countedUnitOf(read->getResult(0))) &&
                retain->getBlock() == read->getBlock())
            {
                retain->moveAfter(read);
            }
        }

        fn.namedReadHoists.clear();
    }

    // --own-fallback=count: a store of a value into a field of an object literal being built in a local (`{ start: p, ..
    // }`: a ts.Variable holding the literal's tuple, before it is copied or boxed) with no retain of its own. rc gives the
    // field its count with a retain of the whole literal where it is copied or boxed; own erases that retain, the fresh
    // values in the literal moving in, while the literal's release still goes through every field. A counted value
    // stored so is given a count of its own there instead (keepCountedOps). Plain own moves it, as before.
    // --own-fallback=count: a tuple literal (`ts.CreateTuple`), possibly nested in others, whose tuple declares an owning
    // local (`const nt = [x, [x, a]]`) or is stored into a field of an object literal being built (literalFieldStore).
    // rc counts what it holds with the local's retain of the whole tuple, or the literal's, which own erases as the
    // fresh values move in, while the release still goes through every element. A counted value made an element so is
    // given a count of its own where the tuple is made instead (keepCountedOps).
    bool OwnershipInferencePass::literalTupleOperand(mlir::Operation *tuple)
    {
        while (countsFallback && tuple && mlir::isa<mlir_ts::CreateTupleOp>(tuple) && tuple->getResult(0).hasOneUse())
        {
            auto *user = *tuple->getResult(0).getUsers().begin();
            if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
            {
                return varOp.getInitializer() == tuple->getResult(0) && isOwningVariable(varOp) &&
                       !varOp.getCaptured().value_or(false);
            }

            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
            {
                return storeOp.getValue() == tuple->getResult(0) && literalFieldStore(storeOp);
            }

            tuple = user;
        }

        return false;
    }

    bool OwnershipInferencePass::literalFieldStore(mlir_ts::StoreOp storeOp)
    {
        auto refOp = countsFallback && storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        auto varOp = refOp ? refOp.getObjectRef().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        return varOp && !varOp->hasAttr(CAPTURE_BOX_ATTR_NAME) && !isOwningVariable(varOp);
    }

    void OwnershipInferencePass::keepCountedOps(llvm::SetVector<mlir::Operation *> &toErase)
    {
        // a literal counted whole: its record's count is of each string it was given, and a copy made for it would have two
        for (auto *record : fn.literalsCountedWhole)
        {
            for (auto *user : record->getUsers())
            {
                if (!mlir::isa<mlir_ts::PropertyRefOp>(user))
                {
                    continue;
                }

                for (auto *fieldUser : user->getUsers())
                {
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                    auto copyOp = storeOp ? storeOp.getValue().getDefiningOp<mlir_ts::StringCopyOp>() : mlir_ts::StringCopyOp();
                    if (copyOp && copyOp->hasOneUse())
                    {
                        storeOp->replaceUsesOfWith(copyOp->getResult(0), copyOp->getOperand(0));
                        toErase.insert(copyOp);
                    }
                }
            }
        }

        if (fn.countedValues.empty())
        {
            return;
        }

        // a method value of a counted object, or one a counted local holds: it carries the object's tag, rc's retains of
        // it are extra owners of the object (OWN_COUNTED_BOUND_ATTR_NAME; not the move into it plain own makes,
        // OWN_BOUND_OWNS_OBJECT_ATTR_NAME). Not one stored into a field of its own object: weak, as under rc
        // (BOUND_TO_OWN_OBJECT_ATTR_NAME, USER RULING 2026-11-30). (Own fallback method values design.)
        // (only --own-fallback=count: plain own counts some values too - a let used after a call, an uninitialized let -
        // and its method values stay as plain own decides them)
        getFunction()->walk([&](mlir::Operation *op) {
            if (!countsFallback ||
                !mlir::isa<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp, mlir_ts::InterfaceSymbolRefOp,
                           mlir_ts::CreateBoundFunctionOp>(op) ||
                op->hasAttr(BOUND_TO_OWN_OBJECT_ATTR_NAME) ||
                methodValueOf(op->getResult(0)) != op)
            {
                return;
            }

            auto counted = fn.countedValues.contains(countedUnitOf(op->getResult(0)));
            forEachUse(op->getResult(0), [&](mlir::Operation *user, mlir::Value used) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto slot = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                                 : mlir_ts::VariableOp();
                auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
                counted = counted || (slot && fn.countedValues.contains(slot.getResult())) ||
                          (varOp && varOp.getInitializer() == used && fn.countedValues.contains(varOp.getResult()));
            });
            if (counted)
            {
                op->removeAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME);
                op->setAttr(OWN_COUNTED_BOUND_ATTR_NAME, mlir::UnitAttr::get(op->getContext()));
            }
        });

        // a counted value stored into a field of an object literal being built: that field's count, taken there
        // (literalFieldStore)
        mlir::OpBuilder builder(&getContext());
        auto giveFieldCount = [&](mlir::Operation *user, mlir::Value used) {
            // (an element of a tuple literal a local's literal or a literal's field holds: literalTupleOperand)
            if (mlir::isa<mlir_ts::CreateTupleOp>(user) && literalTupleOperand(user))
            {
                builder.setInsertionPoint(user);
                builder.create<mlir_ts::RetainOp>(user->getLoc(), used)->setAttr(OWN_COUNTED_ATTR_NAME, builder.getUnitAttr());
                return;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (!storeOp || storeOp.getValue() != used || !literalFieldStore(storeOp) ||
                fn.literalsCountedWhole.contains(
                    storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>().getObjectRef().getDefiningOp()))
            {
                return;
            }

            builder.setInsertionPoint(storeOp);
            builder.create<mlir_ts::RetainOp>(storeOp.getLoc(), used)->setAttr(OWN_COUNTED_ATTR_NAME, builder.getUnitAttr());
        };
        for (auto unit : fn.countedValues)
        {
            // (a counted local - a `let`, a kept parameter's slot: what is read out of it, stored so)
            if (unit.getDefiningOp<mlir_ts::VariableOp>())
            {
                for (auto *user : unit.getUsers())
                {
                    if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user); loadOp && loadOp.getReference() == unit)
                    {
                        forEachUse(loadOp.getResult(), giveFieldCount);
                    }
                }

                continue;
            }

            forEachUse(unit, giveFieldCount);
        }

        auto counted = [&](mlir::Value slot) {
            return fn.countedValues.contains(slot.getDefiningOp<mlir_ts::VariableOp>() ? slot : countedUnitOf(slot));
        };

        // rc's releases stay where it placed them: none on the edges a move did not take, and no slot
        // emptied after a move
        llvm::erase_if(run.edgeReleases, [&](EdgeRelease &edge) { return counted(edge.slot); });
        llvm::erase_if(run.slotClears, [&](SlotClear &clear) { return counted(clear.slot); });
        // ...nor a release of the value a select of a counted one did not take: rc's releases stay
        run.selectMoves.remove_if([&](mlir::Operation *op) {
            auto selectOp = mlir::cast<mlir::arith::SelectOp>(op);
            return counted(selectOp.getTrueValue()) || counted(selectOp.getFalseValue());
        });
        toErase.remove_if([&](mlir::Operation *op) { return keptForCounted(op); });
        // ...but for a counted local declared from an array literal, not the retain rc gives it there: rc makes the
        // literal at zero and that retain is its first count; own's literal has its owner already, and the retain kept
        // was one count too many - every such local's array leaked
        for (auto unit : fn.countedValues)
        {
            auto varOp = unit.getDefiningOp<mlir_ts::VariableOp>();
            auto *retain = varOp && varOp.getInitializer() ? literalDeclarationRetain(varOp, countedUnitOf(varOp.getInitializer()))
                                                           : nullptr;
            if (retain)
            {
                toErase.insert(retain);
            }
        }
    }

    // An op of a counted value stays as rc placed it - but not the retain of a held value (holdReadUntilExit) given
    // to a borrowing record (an array literal of fields, a box, fieldBorrowRetains): the record takes nothing, and its
    // release, shallow, gives nothing back, so a retain kept there was never given back (`const xs = [this.a,
    // this.b]; this.a = new Pipe()` with `this.a`'s old value held: one object a call leaked). The hold keeps the
    // value to the function's exit. A value counted otherwise keeps it: it may be the only count the value has.
    // (Nor the retain rc gives a local declared from an array literal where it is declared: keepCountedOps.)
    bool OwnershipInferencePass::keptForCounted(mlir::Operation *op)
    {
        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
        {
            auto varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
            if (varOp && varOp.getInitializer() && literalDeclarationRetain(varOp, countedUnitOf(varOp.getInitializer())) == op)
            {
                return false;
            }
        }

        return touchesCounted(op) &&!(run.fieldBorrowRetains.contains(op) && fn.heldUnits.contains(countedUnitOfOp(op)));
    }

    void OwnershipInferencePass::markCountedRetains()
    {
        if (fn.countedValues.empty())
        {
            fn.namedReadHoists.clear();
            return;
        }

        hoistCountedNamedReads();

        auto unit = mlir::UnitAttr::get(&getContext());
        getFunction()->walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op) && touchesCounted(op))
            {
                op->setAttr(OWN_COUNTED_ATTR_NAME, unit);
            }
        });
    }

    mlir::Operation *OwnershipInferencePass::leftUncountedRetain()
    {
        // what LowerToLLVM refuses under own: a retain of a value (or of the value a slot holds) that is no handle,
        // with no `__own_counted`, and any retain of a cell
        mlir::Operation *found = nullptr;
        getFunction()->walk([&](mlir::Operation *op) {
            if (found)
            {
                return;
            }

            auto left = false;
            if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(op))
            {
                left = !op->hasAttr(OWN_COUNTED_ATTR_NAME) &&
                       !MLIRTypeHelper::isSharedHandleType(retainOp.getReference().getType());
            }
            else if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
            {
                auto elementType = mlir::cast<mlir_ts::RefType>(retainSlotOp.getSlot().getType()).getElementType();
                left = !op->hasAttr(OWN_COUNTED_ATTR_NAME) && !MLIRTypeHelper::isSharedHandleType(elementType);
            }
            else
            {
                left = mlir::isa<mlir_ts::RetainCellOp>(op) && !op->hasAttr(OWN_COUNTED_ATTR_NAME);
            }

            found = left ? op : nullptr;
        });
        return found;
    }

    void OwnershipInferencePass::warnCounted()
    {
        for (auto location : fn.heldWarnings)
        {
            mlir::emitWarning(location) << TSLANG_CODE(20834) << "-mm=own counts this object here and holds it until it is read again or the function "
                                        "returns (--own-fallback=count): it is read out of a place that may be released or "
                                        "overwritten while it is still used; a cycle through it is never freed";
        }

        fn.heldWarnings.clear();

        // first, in the order they were before
        warnCycles();

        for (auto unit : fn.countedOrder)
        {
            // the dry run's error, then each the real run raised there in its place (not one already said)
            llvm::SmallVector<const RecordedDiagnostic *> recorded;
            if (auto found = fn.dryRunDiagnostics.find(unit); found != fn.dryRunDiagnostics.end())
            {
                recorded.push_back(&found->second);
            }

            for (auto &[countedUnit, error] : fn.countedErrors)
            {
                auto said = llvm::any_of(recorded, [&](const RecordedDiagnostic *other) {
                    return other->loc == error.loc && other->message == error.message;
                });
                if (countedUnit == unit && !said)
                {
                    recorded.push_back(&error);
                }
            }

            auto loc = recorded.empty() ? unit.getLoc() : recorded.front()->loc;
            auto diag = mlir::emitWarning(loc) << TSLANG_CODE(20835) << ("-mm=own counts this object here" + fallbackTag().str() +
                                                   "; a cycle through it is never freed");
            for (auto *error : recorded)
            {
                diag.attachNote(error->loc) << error->message;
                for (auto &[noteLoc, message] : error->notes)
                {
                    diag.attachNote(noteLoc) << message;
                }
            }
        }
    }

    // What OwnershipInferencePass asks of the whole module, computed here, where nothing changes it,
    // and kept for the function passes after it to read (BorrowingConstructorsAnalysis, ParamWritesAnalysis, and
    // DescriptorObjectsAnalysis under --own-fallback=count). It changes nothing.
    struct OwnershipModuleFactsPass
        : public mlir::PassWrapper<OwnershipModuleFactsPass, mlir::OperationPass<mlir::ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnershipModuleFactsPass)

        explicit OwnershipModuleFactsPass(bool countsFallback) : countsFallback(countsFallback)
        {
        }

        void runOnOperation() override
        {
            getAnalysis<BorrowingConstructorsAnalysis>();
            getAnalysis<ParamWritesAnalysis>();
            // (not for plain own, even where it counts a borrow used after an overwrite: without the fact every value
            // that may hold a descriptor's field is taken to, and stays an error - plain own's repairs read it too)
            if (countsFallback)
            {
                getAnalysis<DescriptorObjectsAnalysis>();
            }

            markAllAnalysesPreserved();
        }

        bool countsFallback;
    };

} // namespace own_inference

#undef DEBUG_TYPE

std::unique_ptr<mlir::Pass> mlir_ts::createOwnershipInferencePass(bool countsFallback, bool report)
{
    return std::make_unique<own_inference::OwnershipInferencePass>(countsFallback, report);
}

std::unique_ptr<mlir::Pass> mlir_ts::createOwnershipModuleFactsPass(bool countsFallback)
{
    return std::make_unique<own_inference::OwnershipModuleFactsPass>(countsFallback);
}
