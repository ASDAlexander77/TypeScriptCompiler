// OwnershipInferencePass (see OwnershipInferencePass.h): borrowing records (spec 32).

#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

namespace own_inference
{

    bool OwnershipInferencePass::mayPointInto(mlir::Value value)
    {
        auto type = value.getType();
        return mlir::isa<mlir_ts::RefType, mlir_ts::BoundRefType, mlir_ts::ValueRefType, mlir_ts::BoundFunctionType,
                         mlir_ts::HybridFunctionType, mlir_ts::ExtensionFunctionType, mlir_ts::OpaqueType>(type) ||
               ownsHeap(value);
    }

    OwnershipInferencePass::BorrowingRecord *OwnershipInferencePass::borrowingRecordOf(mlir_ts::VariableOp varOp)
    {
        for (auto &record : run.records)
        {
            if (record->local == varOp)
            {
                return record.get();
            }
        }

        return nullptr;
    }

    void OwnershipInferencePass::classifyRecords()
    {
        getFunction().walk([&](mlir_ts::NewOp newOp) {
            auto fields = recordBorrowedFields(newOp);
            auto varOp = fields.empty() ? mlir_ts::VariableOp() : recordLocalOf(newOp.getResult());
            if (!varOp)
            {
                return;
            }

            auto record = std::make_shared<BorrowingRecord>();
            record->box = newOp;
            record->local = varOp;
            for (auto *user : varOp->getUsers())
            {
                auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
                if (!propertyRefOp)
                {
                    continue;
                }

                auto borrows = llvm::is_contained(fields, static_cast<int32_t>(propertyRefOp.getPosition()));
                for (auto *fieldUser : propertyRefOp->getUsers())
                {
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                    if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
                    {
                        continue;
                    }

                    // the `.captured` box: what it borrows is the literal's box's (classifyLiteralCaptures)
                    if (auto boxOp = storeOp.getValue().getDefiningOp<mlir_ts::VariableOp>();
                        borrows && boxOp && boxOp->hasAttr(CAPTURE_BOX_ATTR_NAME))
                    {
                        continue;
                    }

                    auto source = recordFieldSource(storeOp.getValue());
                    if (source == RecordFieldSource::NoBlock)
                    {
                        continue;
                    }

                    if (source == RecordFieldSource::Unknown || borrows != (source != RecordFieldSource::Fresh))
                    {
                        return;
                    }

                    if (borrows)
                    {
                        record->borrowed.push_back({storeOp, source});
                    }
                }
            }

            for (auto *user : newOp->getUsers())
            {
                if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user))
                {
                    // (the box seen as its object type, object-literal references: its uses are the record's)
                    // (one made into interfaces is seen through them, below)
                    if (mlir::isa<mlir_ts::ObjectType>(castOp.getType()) &&
                        llvm::none_of(castOp->getUsers(), [](mlir::Operation *castUser) {
                            return mlir::isa<mlir_ts::NewInterfaceOp>(castUser);
                        }))
                    {
                        record->interfaces.push_back(castOp.getResult());
                        continue;
                    }

                    for (auto *castUser : castOp->getUsers())
                    {
                        if (auto newInterfaceOp = mlir::dyn_cast<mlir_ts::NewInterfaceOp>(castUser))
                        {
                            record->interfaces.push_back(newInterfaceOp.getResult());
                        }
                    }
                }
            }

            // ...and a field written through the box seen as its object type after it is made (`o.v = c` of a
            // `const o = { v: ... }`): a field it borrows given another borrowed value, as a write into the literal's
            // local was (spec 36)
            for (auto view : record->interfaces)
            {
                if (!mlir::isa<mlir_ts::ObjectType>(view.getType()))
                {
                    continue;
                }

                for (auto *viewUser : view.getUsers())
                {
                    auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(viewUser);
                    if (!propertyRefOp)
                    {
                        continue;
                    }

                    auto borrows = llvm::is_contained(fields, static_cast<int32_t>(propertyRefOp.getPosition()));
                    for (auto *fieldUser : propertyRefOp->getUsers())
                    {
                        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
                        {
                            continue;
                        }

                        auto source = recordFieldSource(storeOp.getValue());
                        if (source == RecordFieldSource::NoBlock)
                        {
                            continue;
                        }

                        if (source == RecordFieldSource::Unknown || !borrows || source == RecordFieldSource::Fresh)
                        {
                            return;
                        }

                        // (rc's retain for the write goes with the borrow, as a field's does)
                        if (auto *retain = retainBefore(storeOp.getValue(), storeOp))
                        {
                            run.fieldBorrowRetains.insert(retain);
                        }

                        record->borrowed.push_back({storeOp, source});
                    }
                }
            }

            // rc's retain of the literal read whole into the box (object-literal references: the box filled by one
            // store, `const o = { v: G }`): its borrowed fields' retain, which goes with them as a field's does
            if (!record->borrowed.empty())
            {
                for (auto *user : varOp->getUsers())
                {
                    if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                    {
                        for (auto *loadUser : loadOp->getUsers())
                        {
                            // (...and the store that fills the box: the record's uses are its views', through its
                            // field stores - run.recordStoreUses)
                            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(loadUser);
                            if (mlir::isa<mlir_ts::RetainOp>(loadUser) ||
                                (storeOp && storeOp.getReference() == newOp.getResult()))
                            {
                                run.fieldBorrowRetains.insert(loadUser);
                            }
                        }
                    }
                }
            }

            // a path back to a use through the record's making is another record
            llvm::SmallVector<mlir::Operation *, 2> kills{newOp.getOperation(), varOp.getOperation()};
            walkRecord(record->interfaces, kills, record->walk);
            for (auto &field : record->borrowed)
            {
                setAttrTracked(field.store, OWN_CAPTURE_BORROW_ATTR_NAME);
                run.recordStoreUses[field.store.getOperation()] = record.get();
            }

            run.records.push_back(std::move(record));
        });

        // an unboxed record (spec 36): the tuple read out of the local it is built in is the record, and
        // every field of it that holds a block borrows
        getFunction().walk([&](mlir_ts::VariableOp varOp) {
            auto fields = unboxedRecordFields(varOp);
            if (fields.empty() || !isConstantRecordLocal(varOp))
            {
                return;
            }

            auto record = std::make_shared<BorrowingRecord>();
            record->local = varOp;
            llvm::SmallVector<mlir::Value> reads;
            for (auto *user : varOp->getUsers())
            {
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                {
                    reads.push_back(loadOp.getResult());
                    continue;
                }

                auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
                if (!propertyRefOp)
                {
                    continue;
                }

                auto borrows = llvm::is_contained(fields, static_cast<int32_t>(propertyRefOp.getPosition()));
                for (auto *fieldUser : propertyRefOp->getUsers())
                {
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                    if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
                    {
                        continue;
                    }

                    auto source = recordFieldSource(storeOp.getValue());
                    if (source == RecordFieldSource::NoBlock)
                    {
                        continue;
                    }

                    // it owns nothing: a fresh value is a temporary's it borrows (the signature pass
                    // marked only those), and a field it would own is not what it was marked for
                    if (source == RecordFieldSource::Unknown || !borrows ||
                        (source == RecordFieldSource::Fresh && !varOp->hasAttr(OWN_RECORD_TEMPORARY_ATTR_NAME)))
                    {
                        return;
                    }

                    record->borrowed.push_back({storeOp, source});
                }
            }

            record->reads = reads;
            llvm::SmallVector<mlir::Operation *, 1> kills{varOp.getOperation()};
            walkRecord(reads, kills, record->walk);
            for (auto &field : record->borrowed)
            {
                setAttrTracked(field.store, OWN_CAPTURE_BORROW_ATTR_NAME);
                run.recordStoreUses[field.store.getOperation()] = record.get();
            }

            run.records.push_back(std::move(record));
        });
    }

    OwnershipInferencePass::UnboxedFlow OwnershipInferencePass::unboxedRecordFlow(mlir::Value value)
    {
        llvm::SmallVector<mlir::Value> work{value};
        llvm::SmallPtrSet<mlir::Value, 8> seen;
        llvm::SmallPtrSet<mlir::Operation *, 4> slots;
        auto unboxed = false;
        // (an unboxed record counted as rc's: countRefusedRecords)
        auto counted = false;
        auto other = false;
        while (!work.empty())
        {
            auto next = work.pop_back_val();
            auto current = rootOf(next);
            if (!seen.insert(current).second || holdsNoBlock(next) || holdsNoBlock(current))
            {
                continue;
            }

            auto *def = current.getDefiningOp();
            if (def && isCall(def))
            {
                (isUnboxedRecordResult(def) ? unboxed : other) = true;
                continue;
            }

            if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(current))
            {
                llvm::SmallVector<mlir::Value> merged;
                if (mergedInto(argument, merged))
                {
                    work.append(merged.begin(), merged.end());
                    continue;
                }

                other = true;
                continue;
            }

            // a counted record made optional (`h.r = { .. }` into a `Rec | null` field) is the record still; any other
            // optional is what it was before the fallback counted records: a value of its own
            if (!fn.countedUnboxedLocals.empty())
            {
                auto peeled = current;
                while (auto *peeledDef = peeled.getDefiningOp())
                {
                    if (!mlir::isa<mlir_ts::CastOp, mlir_ts::OptionalValueOp>(peeledDef))
                    {
                        break;
                    }

                    peeled = peeledDef->getOperand(0);
                }

                auto peeledLoad = peeled.getDefiningOp<mlir_ts::LoadOp>();
                auto peeledVar = peeledLoad ? slotVariableOf(peeledLoad.getReference()) : mlir_ts::VariableOp();
                if (peeledVar && fn.countedUnboxedLocals.contains(peeledVar))
                {
                    counted = true;
                    continue;
                }
            }

            auto loadOp = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(def);
            auto varOp = loadOp ? slotVariableOf(loadOp.getReference()) : mlir_ts::VariableOp();
            if (varOp && !unboxedRecordFields(varOp).empty())
            {
                (fn.countedUnboxedLocals.contains(varOp) ? counted : unboxed) = true;
                continue;
            }

            // what an owning local holds: its initializer and every value stored into it
            if (varOp && isOwningVariable(varOp) && !varOp.getCaptured().value_or(false))
            {
                if (!slots.insert(varOp).second)
                {
                    continue;
                }

                if (varOp.getInitializer())
                {
                    work.push_back(varOp.getInitializer());
                }

                for (auto stored : valuesStoredInto(varOp))
                {
                    work.push_back(stored);
                }

                continue;
            }

            other = true;
        }

        if (counted)
        {
            return other || unboxed ? UnboxedFlow::Mixed : UnboxedFlow::Counted;
        }

        if (!unboxed)
        {
            return UnboxedFlow::None;
        }

        return other ? UnboxedFlow::Mixed : UnboxedFlow::Unboxed;
    }

    OwnershipInferencePass::UnboxedFlow OwnershipInferencePass::unboxedRecordSlotFlow(mlir_ts::VariableOp varOp)
    {
        if (!isOwningVariable(varOp) || varOp.getCaptured().value_or(false))
        {
            return UnboxedFlow::None;
        }

        // a read of the local, as unboxedRecordFlow follows one; a local never read is asked through a
        // load made for the question
        for (auto *user : varOp->getUsers())
        {
            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
            {
                return unboxedRecordFlow(loadOp.getResult());
            }
        }

        llvm::SmallVector<mlir::Value> values;
        if (varOp.getInitializer())
        {
            values.push_back(varOp.getInitializer());
        }

        for (auto stored : valuesStoredInto(varOp))
        {
            values.push_back(stored);
        }

        auto flow = UnboxedFlow::None;
        auto other = false;
        for (auto stored : values)
        {
            switch (auto next = unboxedRecordFlow(stored))
            {
            case UnboxedFlow::Mixed:
                return UnboxedFlow::Mixed;
            case UnboxedFlow::Unboxed:
            case UnboxedFlow::Counted:
                if (flow != UnboxedFlow::None && flow != next)
                {
                    return UnboxedFlow::Mixed;
                }

                flow = next;
                break;
            case UnboxedFlow::None:
                other = other || !holdsNoBlock(stored);
                break;
            }
        }

        return flow != UnboxedFlow::None && other ? UnboxedFlow::Mixed : flow;
    }

    void OwnershipInferencePass::dropUnboxedRecordCounts(llvm::SetVector<mlir::Operation *> &toErase)
    {
        llvm::SmallPtrSet<mlir::Operation *, 4> reported;
        auto mixed = [&](mlir::Operation *op, mlir::Operation *at) {
            if (reported.insert(at).second && reporting())
            {
                op->emitError() << TSLANG_CODE(20836) << "a value that borrows what it holds and owns nothing (a tuple that holds a borrow) meets "
                              "a value that owns a block here; -mm=own cannot release them alike";
                signalPassFailure();
            }
        };

        getFunction().walk([&](mlir::Operation *op) {
            // a handle's counts are rc's (spec 23.2)
            if (touchesHandle(op))
            {
                return;
            }

            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(op))
            {
                switch (unboxedRecordFlow(op->getOperand(0)))
                {
                case UnboxedFlow::Unboxed:
                    toErase.insert(op);
                    break;
                case UnboxedFlow::Mixed:
                    mixed(op, rootOf(op->getOperand(0)).getDefiningOp() ? rootOf(op->getOperand(0)).getDefiningOp() : op);
                    break;
                case UnboxedFlow::None:
                case UnboxedFlow::Counted:
                    break;
                }

                return;
            }

            mlir::Value slot;
            if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
            {
                slot = retainSlotOp.getSlot();
            }
            else if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                slot = releaseSlotOp.getSlot();
            }

            auto varOp = slot ? slotVariableOf(slot) : mlir_ts::VariableOp();
            if (!varOp)
            {
                return;
            }

            switch (unboxedRecordSlotFlow(varOp))
            {
            case UnboxedFlow::Unboxed:
                toErase.insert(op);
                break;
            case UnboxedFlow::Mixed:
                mixed(op, varOp);
                break;
            case UnboxedFlow::None:
            case UnboxedFlow::Counted:
                break;
            }
        });
    }

    // The fields of a record of this type (an object literal's box, `object<tuple<...>>`), when they are known
    static mlir_ts::TupleType recordStorageTuple(mlir::Type type)
    {
        if (auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(type))
        {
            return mlir::dyn_cast<mlir_ts::TupleType>(objectType.getStorageType());
        }

        if (auto valueRefType = mlir::dyn_cast<mlir_ts::ValueRefType>(type))
        {
            return mlir::dyn_cast<mlir_ts::TupleType>(valueRefType.getElementType());
        }

        return mlir_ts::TupleType();
    }

    void OwnershipInferencePass::walkRecord(llvm::ArrayRef<mlir::Value> starts, llvm::ArrayRef<mlir::Operation *> kills, RecordWalk &walk,
                                            const BorrowingObject *borrowing)
    {
        struct Pending
        {
            mlir::Value value;
            bool record;
        };

        llvm::SmallVector<Pending> work;
        llvm::SmallPtrSet<mlir::Value, 16> seen;
        auto push = [&](mlir::Value value, bool record) {
            if ((record || mayPointInto(value)) && seen.insert(value).second)
            {
                work.push_back({value, record});
            }
        };

        auto keep = [&](mlir::Operation *user) { walk.kept = walk.kept ? walk.kept : user; };

        auto followSlot = [&](mlir_ts::VariableOp varOp, bool record) {
            // the local, and the local seen as its storage tuple (a `@value` local)
            llvm::SmallVector<mlir::Value, 2> refs{varOp.getResult()};
            for (auto *slotUser : varOp->getUsers())
            {
                if (isValueStorageRefCast(slotUser))
                {
                    refs.push_back(slotUser->getResult(0));
                }
            }

            llvm::SmallVector<mlir::Operation *> slotUsers;
            for (auto ref : refs)
            {
                slotUsers.append(ref.getUsers().begin(), ref.getUsers().end());
            }

            for (auto *slotUser : slotUsers)
            {
                // its releases and its other values are the slot's own
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser))
                {
                    push(loadOp.getResult(), record);
                    continue;
                }

                // a field of a record that is a tuple, read in place out of the local that holds it
                // (spec 36): a read of the record, and what it reads is what the record borrows. A
                // write of the field would release what the record borrows.
                auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(slotUser);
                if (!record || !propertyRefOp || !llvm::is_contained(refs, propertyRefOp.getObjectRef()))
                {
                    continue;
                }

                walk.uses.push_back({propertyRefOp, {kills.begin(), kills.end()}});
                for (auto *fieldUser : propertyRefOp->getUsers())
                {
                    walk.uses.push_back({fieldUser, {kills.begin(), kills.end()}});
                    if (auto fieldLoad = mlir::dyn_cast<mlir_ts::LoadOp>(fieldUser))
                    {
                        push(fieldLoad.getResult(), mayPointInto(fieldLoad.getResult()));
                    }
                    else if (mlir::isa<mlir_ts::StoreOp, mlir_ts::ReleaseSlotOp>(fieldUser))
                    {
                        keep(fieldUser);
                    }
                    else
                    {
                        for (auto result : fieldUser->getResults())
                        {
                            push(result, false);
                        }
                    }
                }
            }
        };

        for (auto start : starts)
        {
            push(start, true);
        }

        while (!work.empty())
        {
            auto pending = work.pop_back_val();
            auto value = pending.value;
            for (auto &use : value.getUses())
            {
                auto *user = use.getOwner();
                if (mlir::isa<mlir_ts::DebugVariableOp>(user) ||
                    (pending.record && mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(user)))
                {
                    continue;
                }

                // the same value: a view, a cast, a merge
                if ((isView(user) && use.getOperandNumber() == 0) || mlir::isa<mlir_ts::CastOp>(user))
                {
                    push(user->getResult(0), pending.record);
                    continue;
                }

                // (not a call in a `try`, a `ts.Invoke`: a branch too, but its operands are the call's)
                if (auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>(user); branchOp && !isCall(user))
                {
                    if (auto argument = branchOp.getSuccessorBlockArgument(use.getOperandNumber()))
                    {
                        push(*argument, pending.record);
                    }

                    continue;
                }

                // stored into a field another borrowing record borrows (spec 32, recordStoreUses): whatever uses that
                // record reads it, and that record keeps what this one keeps (a @value's field given to an object type's
                // box: `const tl: { start: Vec } = mk(s, d)`)
                if (auto found = run.recordStoreUses.find(user); found != run.recordStoreUses.end() && found->second)
                {
                    for (auto &recordUse : found->second->walk.uses)
                    {
                        walk.uses.push_back({recordUse.op, {kills.begin(), kills.end()}, recordUse.callee});
                    }

                    if (pending.record && found->second->walk.kept)
                    {
                        keep(found->second->walk.kept);
                    }

                    if (pending.record)
                    {
                        for (auto *returned : found->second->walk.returns)
                        {
                            walk.returns.push_back(returned);
                        }
                    }

                    continue;
                }

                // a local that holds it: its reads
                auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if (varOp || (storeOp && storeOp.getValue() == value))
                {
                    auto slotOp = varOp ? varOp : storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                    if (slotOp && !slotOp.getCaptured().value_or(false))
                    {
                        followSlot(slotOp, pending.record);
                        continue;
                    }

                    // a place, a global, a captured variable: what is read out of the record is checked
                    // where it is read (checkPlaceRead)
                    walk.uses.push_back({user, {kills.begin(), kills.end()}});
                    if (pending.record)
                    {
                        keep(user);
                    }

                    continue;
                }

                walk.uses.push_back({user, {kills.begin(), kills.end()}, isCall(user) && isCalleeOperand(use)});
                if (mlir::isa<mlir_ts::ReturnInternalOp, mlir_ts::ReturnValOp>(user))
                {
                    if (pending.record)
                    {
                        walk.returns.push_back(user);
                    }

                    continue;
                }

                if (isCall(user))
                {
                    if (pending.record && isKeptArgument(user, value))
                    {
                        keep(user);
                        continue;
                    }

                    // a callee that may overwrite a field of what it is given (`p.v = ...`) gives back
                    // the old value, which may be one the record borrows - as a write of the field here
                    // would. When what its callees destroy is not known (one calls a closure, a function
                    // assigning any global), its own body says whether it writes through the parameter
                    if (pending.record && !isCalleeOperand(use) && !callNoDrops(user))
                    {
                        // (a field of a type none of the record's fields has can't hold what it borrows: what
                        // `JSON.stringify(o)` overwrites, in the JsonValue it makes, is no value `o` holds, #2029)
                        auto recordFields = recordStorageTuple(value.getType());
                        auto mayBeRecordField = [&](const std::pair<int64_t, mlir::Type> &place) {
                            if (place.first == OWN_INTERFACE_FIELD_POSITION)
                            {
                                return true;
                            }

                            if (place.first < 0)
                            {
                                return false;
                            }

                            auto refType = mlir::dyn_cast_or_null<mlir_ts::RefType>(place.second);
                            // (a borrowing object's method that writes a field the object owns, or one of another object,
                            // `this.mesh.faces = []` of a borrowed `mesh`: only its borrowed fields hold a borrow, #2412)
                            if (borrowing && refType)
                            {
                                return llvm::any_of(llvm::zip(borrowing->fields, borrowing->borrowedArgs), [&](auto field) {
                                    return std::get<0>(field) == place.first && std::get<1>(field).getType() == refType.getElementType();
                                });
                            }

                            if (!recordFields || !refType)
                            {
                                return true;
                            }

                            return llvm::any_of(recordFields.getFields(), [&](mlir_ts::FieldInfo field) {
                                return field.type == refType.getElementType();
                            });
                        };
                        auto places = callDropFields(user);
                        if (!places)
                        {
                            places = placesWrittenThroughArgument(user, value);
                        }

                        if (!places || llvm::any_of(*places, mayBeRecordField))
                        {
                            keep(user);
                            continue;
                        }
                    }

                    // a result that borrows it - a plain borrow (`id(r)`), or a borrowing record that
                    // holds it - points where it points
                    auto args = callArgs(user);
                    auto given = [&](llvm::ArrayRef<int> indices) {
                        return llvm::any_of(indices, [&](int index) {
                            return static_cast<size_t>(index) < args.size() && args[index] == value;
                        });
                    };

                    if (user->getNumResults() == 1 && given(resultBorrowsAll(user)))
                    {
                        push(user->getResult(0), pending.record || isRecordResult(user));
                    }

                    // ...and a generator's state that borrows it (OWN_RESULT_BOUNDED_ATTR_NAME)
                    if (auto bounded = user->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RESULT_BOUNDED_ATTR_NAME);
                        bounded && user->getNumResults() == 1 &&
                        given(llvm::SmallVector<int>(bounded.asArrayRef().begin(), bounded.asArrayRef().end())))
                    {
                        push(user->getResult(0), false);
                    }

                    continue;
                }

                // a field read out of a record that is a tuple (spec 36): what it borrows, or nothing,
                // and its keeps are the record's
                if (pending.record && mlir::isa<mlir_ts::ExtractPropertyOp>(user))
                {
                    push(user->getResult(0), mayPointInto(user->getResult(0)));
                    continue;
                }

                if (pending.record && !isBorrow(user, value))
                {
                    keep(user);
                    continue;
                }

                // a field written through the record: its old value may be one the record borrows,
                // which the overwrite would release, and the field may be one its release leaves
                auto ownField = false;
                if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user); propertyRefOp && borrowing)
                {
                    ownField = !llvm::is_contained(borrowing->fields, static_cast<int32_t>(propertyRefOp.getPosition()));
                }

                if (pending.record && !ownField && mlir::isa<mlir_ts::InterfaceSymbolRefOp, mlir_ts::PropertyRefOp>(user))
                {
                    for (auto *fieldUser : user->getResult(0).getUsers())
                    {
                        auto fieldStore = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (mlir::isa<mlir_ts::ReleaseSlotOp>(fieldUser) ||
                            (fieldStore && fieldStore.getReference() == user->getResult(0)))
                        {
                            keep(fieldUser);
                        }
                    }
                }

                // what it produces - a field's reference, a value read out of it, a bound method - may
                // still point into what the record borrows
                for (auto result : user->getResults())
                {
                    push(result, false);
                }
            }
        }
    }

    // A call whose callees' drops are not known, given a borrowing record: does the callee write a
    // field through the parameter the record is given to (`p.v = mv(9)`), or hand the parameter on to a call that
    // may? A callee not known by name is left as before: not taken to (what the drops say of it is all there is).

    // The callee a call names, if it has a body, and the position `argument` is given at (its last), or -1
    static mlir_ts::FuncOp calleeWithBody(mlir::Operation *call, mlir::Value argument, int &index)
    {
        index = -1;
        auto symbol = directCallee(call);
        auto callee = symbol ? mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::FuncOp>(call, symbol) : mlir_ts::FuncOp();
        if (!callee || callee.isDeclaration() || callee.getBody().empty())
        {
            return {};
        }

        for (auto [i, arg] : llvm::enumerate(callArgs(call)))
        {
            if (arg == argument)
            {
                index = static_cast<int>(i);
            }
        }

        return callee;
    }

    std::optional<ParamWritesAnalysis::Places> OwnershipInferencePass::placesWrittenThroughArgument(mlir::Operation *call,
                                                                                                    mlir::Value argument)
    {
        // (the answer the module pass computed: ParamWritesAnalysis)
        int index;
        auto callee = calleeWithBody(call, argument, index);
        if (!callee)
        {
            return ParamWritesAnalysis::Places();
        }

        if (index < 0 || static_cast<unsigned>(index) >= callee.getBody().front().getNumArguments())
        {
            return std::nullopt;
        }

        auto module = getFunction()->getParentOfType<mlir::ModuleOp>();
        auto writes = module ? getCachedParentAnalysis<ParamWritesAnalysis>(module) : std::nullopt;
        assert(writes && "OwnershipModuleFactsPass must run before OwnershipInferencePass");
        return writes ? writes->get().writes(callee, static_cast<unsigned>(index)) : std::nullopt;
    }

    bool ParamWritesAnalysis::writesAny(mlir_ts::FuncOp callee, unsigned index, int depth, Places &places)
    {
        if (depth > 8)
        {
            return true;
        }

        auto &entry = callee.getBody().front();
        if (index >= entry.getNumArguments())
        {
            return true;
        }

        // the parameter, its slot and what is read out of that slot, seen through casts
        llvm::SmallVector<mlir::Value> values{entry.getArgument(index)};
        llvm::SmallPtrSet<mlir::Operation *, 8> seen;
        while (!values.empty())
        {
            auto value = values.pop_back_val();
            for (auto &use : value.getUses())
            {
                auto *user = use.getOwner();
                if (!seen.insert(user).second && !mlir::isa<mlir_ts::StoreOp>(user))
                {
                    continue;
                }

                if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
                {
                    values.push_back(varOp.getResult());
                    continue;
                }

                if (mlir::isa<mlir_ts::LoadOp, mlir_ts::CastOp>(user))
                {
                    if (!(mlir::isa<mlir_ts::LoadOp>(user) && value.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>()) &&
                        !(mlir::isa<mlir_ts::LoadOp>(user) && value.getDefiningOp<mlir_ts::PropertyRefOp>()))
                    {
                        values.push_back(user->getResult(0));
                    }

                    continue;
                }

                // a field of it: written, or its old value given back (which field, but through an interface)
                if (mlir::isa<mlir_ts::InterfaceSymbolRefOp, mlir_ts::PropertyRefOp>(user))
                {
                    for (auto *fieldUser : user->getResult(0).getUsers())
                    {
                        auto fieldStore = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (mlir::isa<mlir_ts::ReleaseSlotOp>(fieldUser) ||
                            (fieldStore && fieldStore.getReference() == user->getResult(0)))
                        {
                            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
                            if (!propertyRefOp)
                            {
                                return true;
                            }

                            places.push_back({propertyRefOp.getPosition(), propertyRefOp.getType()});
                            break;
                        }
                    }

                    continue;
                }

                // the parameter's slot given a new value, or the parameter itself stored somewhere
                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
                {
                    if (storeOp.getValue() == value)
                    {
                        return true;
                    }

                    continue;
                }

                if (mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::RetainSlotOp, mlir_ts::RetainOp, mlir_ts::ReleaseOp>(user))
                {
                    continue;
                }

                // a union parameter (`a: Fish | Bird`): its tag read, and the member it holds, as a cast is
                if (mlir::isa<mlir_ts::GetTypeInfoFromUnionOp>(user))
                {
                    continue;
                }

                if (mlir::isa<mlir_ts::GetValueFromUnionOp>(user))
                {
                    values.push_back(user->getResult(0));
                    continue;
                }

                // handed on to a call: what that call may do to it
                if (isCall(user) && !OwnershipInferencePass::isCalleeOperand(use))
                {
                    if (callNoDrops(user))
                    {
                        continue;
                    }

                    if (auto dropped = callDropFields(user))
                    {
                        // (an interface's field: its position says so)
                        llvm::copy_if(*dropped, std::back_inserter(places), [](auto &place) {
                            return place.first >= 0 || place.first == OWN_INTERFACE_FIELD_POSITION;
                        });
                    }
                    else if (writesAnyThroughArgument(user, value, depth + 1, places))
                    {
                        return true;
                    }

                    continue;
                }

                // returned, stored, anything else
                return true;
            }
        }

        return false;
    }

    bool ParamWritesAnalysis::writesAnyThroughArgument(mlir::Operation *call, mlir::Value argument, int depth, Places &places)
    {
        int index;
        auto callee = calleeWithBody(call, argument, index);
        if (!callee)
        {
            return false;
        }

        return index < 0 || writesAny(callee, static_cast<unsigned>(index), depth, places);
    }

    ParamWritesAnalysis::ParamWritesAnalysis(mlir::Operation *moduleOp)
    {
        // Run from a module pass, while no function pass changes the bodies it reads: each direct call's callee with a
        // body, at each position it is given an argument
        auto module = mlir::cast<mlir::ModuleOp>(moduleOp);
        module.walk([&](mlir::Operation *op) {
            if (!isCall(op))
            {
                return;
            }

            for (auto arg : callArgs(op))
            {
                int index;
                auto callee = calleeWithBody(op, arg, index);
                if (!callee || index < 0)
                {
                    continue;
                }

                auto key = std::make_pair(callee.getOperation(), static_cast<unsigned>(index));
                if (!answers.contains(key))
                {
                    Places places;
                    auto any = writesAny(callee, static_cast<unsigned>(index), 0, places);
                    answers[key] = any ? std::nullopt : std::optional<Places>(std::move(places));
                }
            }
        });
    }

    llvm::StringRef OwnershipInferencePass::recordName(mlir::Value value)
    {
        llvm::StringRef name = ownerName(value);
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user); varOp && varOp.getInitializer() == used)
            {
                name = varName(varOp);
            }
        });

        return name;
    }

    std::string OwnershipInferencePass::describeRecordSource(BorrowedField field)
    {
        auto value = field.store.getValue();
        auto quoted = [](llvm::StringRef name) { return "'" + name.str() + "'"; };
        switch (field.source)
        {
        case RecordFieldSource::Param:
            return quoted(paramName(borrowedParam(value)));
        case RecordFieldSource::Place:
            if (auto loadOp = rootOf(value).getDefiningOp<mlir_ts::LoadOp>(); loadOp && isPlace(loadOp.getReference()))
            {
                return describePlace(loadOp.getReference());
            }

            return describeCall(rootOf(value).getDefiningOp());
        case RecordFieldSource::Slot:
            return quoted(varName(slotLoadOf(value).getReference().getDefiningOp<mlir_ts::VariableOp>()));
        case RecordFieldSource::Cell:
            return "a captured variable";
        case RecordFieldSource::Fresh:
            return "a temporary";
        default:
            return "a value it does not own";
        }
    }

    void OwnershipInferencePass::checkBorrowingRecords()
    {
        for (auto &record : run.records)
        {
            auto name = recordName(!record->interfaces.empty() ? record->interfaces.front()
                                   : record->box                ? record->box.getResult()
                                   : !record->reads.empty()     ? record->reads.front()
                                                                : record->local.getResult());
            // (--own-fallback=count: the report is the box's, which countRefusedRecords may count as rc's record)
            SubjectScope subject(*this, record->box ? record->box.getResult() : record->local.getResult());
            if (record->walk.kept)
            {
                reportPlaceBorrowEscapes(record->walk.kept, name,
                                         record->borrowed.empty() ? "a value it does not own"
                                                                  : describeRecordSource(record->borrowed.front()));
                continue;
            }

            auto ok = true;
            for (auto *returned : record->walk.returns)
            {
                for (auto &field : record->borrowed)
                {
                    if (!ok || field.source == RecordFieldSource::Immortal)
                    {
                        continue;
                    }

                    auto param = field.source == RecordFieldSource::Param || field.source == RecordFieldSource::Place
                                     ? borrowedParam(field.store.getValue())
                                     : -1;
                    if (param < 0 || !llvm::is_contained(run.returnsRecordOf, param))
                    {
                        // (a record returned past what it borrows is the caller's facts: never counted here)
                        SubjectScope none(*this, mlir::Value());
                        reportPlaceBorrowEscapes(returned, name, describeRecordSource(field));
                        ok = false;
                    }
                }
            }

            for (auto &field : record->borrowed)
            {
                if (!ok)
                {
                    break;
                }

                auto value = field.store.getValue();
                Chain chain;
                if (field.source == RecordFieldSource::Slot)
                {
                    chain.roots.push_back({slotLoadOf(value).getReference(), Chain::Slot});
                }
                else if (auto load = field.source == RecordFieldSource::Param ? keptParamLoadOf(value) : mlir_ts::LoadOp())
                {
                    // a parameter this function keeps is its own to move away, as a local's value is
                    chain.roots.push_back({load.getReference(), Chain::Slot});
                }
                else if (field.source == RecordFieldSource::Cell)
                {
                    chain.roots.push_back({rootOf(value), Chain::NotOwned});
                }
                else if (field.source == RecordFieldSource::Fresh)
                {
                    // a temporary's fresh value an unboxed record borrows (spec 36): its own release
                    chain.roots.push_back({rootOf(value), Chain::Owned});
                }
                else
                {
                    continue;
                }

                auto ends = rootEnds(chain);
                if (field.source == RecordFieldSource::Cell)
                {
                    for (auto *drop : run.drops)
                    {
                        if (dropsChain(drop, chain, nullptr, value))
                        {
                            ends.push_back(drop);
                        }
                    }
                }

                for (auto *end : ends)
                {
                    for (auto &use : record->walk.uses)
                    {
                        if (ok && (use.op != end || !use.callee) && reachableAfter(end, use.op, use.kills))
                        {
                            if (field.source == RecordFieldSource::Slot)
                            {
                                reportBorrowOutlives(use.op, end, name, varName(chain.roots.front().first.getDefiningOp<mlir_ts::VariableOp>()));
                            }
                            else
                            {
                                reportPlaceBorrowOutlives(use.op, end, name, describeRecordSource(field));
                            }

                            ok = false;
                        }
                    }
                }
            }
        }
    }

    void OwnershipInferencePass::checkRecordResults()
    {
        getFunction().walk([&](mlir::Operation *call) {
            if (!isCall(call) || !isRecordResult(call) || call->getNumResults() != 1)
            {
                return;
            }

            auto result = call->getResult(0);
            auto place = describeCall(call);
            auto name = recordName(result);
            RecordWalk walk;
            llvm::SmallVector<mlir::Operation *, 1> kills{call};
            walkRecord({result}, kills, walk);
            if (walk.kept)
            {
                reportPlaceBorrowEscapes(walk.kept, name, place);
                return;
            }

            auto args = callArgs(call);
            for (auto *returned : walk.returns)
            {
                for (auto index : resultBorrowsAll(call))
                {
                    if (static_cast<size_t>(index) >= args.size() || argumentHoldsNoBlock(args[index]) ||
                        isImmortalLiteral(args[index]))
                    {
                        continue;
                    }

                    auto param = borrowedParam(args[index]);
                    if (param < 0 || !llvm::is_contained(run.returnsRecordOf, param))
                    {
                        reportPlaceBorrowEscapes(returned, name, place);
                        return;
                    }
                }
            }

            auto chain = chainOf(call);
            // rc's retain of a fresh argument right before the call is no end: the box's own check
            // decides it, and the use that takes it is an end of its own
            llvm::SmallVector<mlir::Operation *> ends;
            for (auto *end : rootEnds(chain))
            {
                auto ownedRetain = mlir::isa<mlir_ts::RetainOp>(end) && llvm::any_of(chain.roots, [&](auto &root) {
                                       return root.second == Chain::Owned && rootOf(end->getOperand(0)) == root.first;
                                   });
                if (!ownedRetain)
                {
                    ends.push_back(end);
                }
            }

            for (auto *drop : run.drops)
            {
                // a store to a global frees its old value and what that owns, never a block this function made
                // (dropsChain's rule for a chain of known places, here for a record's, whose places are not known:
                // `const [a, b] = bagOf(k)` at module level, the iterator a record of the new bag)
                auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(drop);
                if (releaseSlotOp && releaseSlotOp.getSlot().getDefiningOp<mlir_ts::AddressOfOp>() && chain.owned())
                {
                    continue;
                }

                if (drop != call && dropsChain(drop, chain, call))
                {
                    ends.push_back(drop);
                }
            }

            for (auto *end : ends)
            {
                for (auto &use : walk.uses)
                {
                    if ((use.op != end || !use.callee) && reachableAfter(end, use.op, use.kills))
                    {
                        reportPlaceBorrowOutlives(use.op, end, name, place);
                        return;
                    }
                }
            }
        });
    }

    BorrowingConstructorsAnalysis::BorrowingConstructorsAnalysis(mlir::Operation *moduleOp)
    {
        // Run from a module pass, while no function pass changes the bodies it reads
        auto module = mlir::cast<mlir::ModuleOp>(moduleOp);
        module.walk([&](mlir_ts::NewOp newOp) {
            auto classType = mlir::dyn_cast<mlir_ts::ClassType>(newOp.getType());
            if (!classType)
            {
                return;
            }

            for (auto *user : newOp->getUsers())
            {
                if (!isCall(user))
                {
                    continue;
                }

                auto args = callArgs(user);
                auto name = OwnershipInferencePass::calleeName(user);
                if (args.empty() || args.front() != newOp.getResult() || !llvm::StringRef(name).ends_with(".constructor"))
                {
                    continue;
                }

                auto ctor = module.lookupSymbol<mlir_ts::FuncOp>(name);
                if (!ctor)
                {
                    continue;
                }

                for (unsigned index = 1; index < args.size(); index++)
                {
                    auto key = std::make_tuple(ctor.getOperation(), classType.getAsOpaquePointer(), index);
                    if (fields.contains(key))
                    {
                        continue;
                    }

                    auto field = borrowingConstructorField(ctor, index);
                    if (field >= 0 && fieldGivenAwayElsewhere(module, classType, field, ctor))
                    {
                        field = -1;
                    }

                    fields[key] = field;
                }
            }
        });
    }

    void OwnershipInferencePass::classifyBorrowingObjects()
    {
        auto module = getFunction()->getParentOfType<mlir::ModuleOp>();
        if (!module)
        {
            return;
        }

        // Never a read of another function's body from here (BorrowingConstructorsAnalysis): only the answers
        // OwnershipModuleFactsPass computed before the function passes started. Without them no object borrows.
        auto constructors = getCachedParentAnalysis<BorrowingConstructorsAnalysis>(module);
        assert(constructors && "OwnershipModuleFactsPass must run before OwnershipInferencePass");
        if (!constructors)
        {
            return;
        }

        getFunction().walk([&](mlir_ts::NewOp newOp) {
            auto classType = mlir::dyn_cast<mlir_ts::ClassType>(newOp.getType());
            if (!classType || newOp->hasAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME))
            {
                return;
            }

            // its constructor's call, given the object first
            mlir::Operation *ctorCall = nullptr;
            for (auto *user : newOp->getUsers())
            {
                if (!isCall(user))
                {
                    continue;
                }

                auto args = callArgs(user);
                if (!args.empty() && args.front() == newOp.getResult() && llvm::StringRef(calleeName(user)).ends_with(".constructor"))
                {
                    if (ctorCall)
                    {
                        return;
                    }

                    ctorCall = user;
                }
            }

            auto ctor = ctorCall ? module.lookupSymbol<mlir_ts::FuncOp>(calleeName(ctorCall)) : mlir_ts::FuncOp();
            if (!ctor)
            {
                return;
            }

            // the arguments it keeps that are not this function's to give: not made here, not an owning local's value
            auto object = std::make_shared<BorrowingObject>();
            object->object = newOp;
            auto args = callArgs(ctorCall);
            for (unsigned index = 1; index < args.size(); index++)
            {
                auto arg = args[index];
                if (!mayPointInto(arg) || !isKeptArgument(ctorCall, arg))
                {
                    continue;
                }

                auto root = rootOf(arg);
                auto rootLoad = root.getDefiningOp<mlir_ts::LoadOp>();
                auto rootSlot = rootLoad ? rootLoad.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                if (own_facts::isFresh(root) || (rootSlot && isOwningVariable(rootSlot)))
                {
                    continue;
                }

                auto field = constructors->get().field(ctor, classType, index);
                if (field < 0)
                {
                    return;
                }

                object->fields.push_back(field);
                object->borrowedArgs.push_back(arg);
            }

            if (object->fields.empty())
            {
                return;
            }

            llvm::SmallVector<mlir::Operation *, 1> kills{newOp.getOperation()};
            walkRecord({newOp.getResult()}, kills, object->walk, object.get());
            // kept somewhere, or returned: the borrow is what it was, an error where the constructor keeps it
            if (object->walk.kept || !object->walk.returns.empty())
            {
                return;
            }

            // the object borrows from its constructor's call on: what is done to it before (`new`'s vtable store,
            // made ahead of the arguments) reads nothing it borrows
            llvm::erase_if(object->walk.uses, [&](BorrowUse &use) {
                return use.op != ctorCall && dominance && dominance->properlyDominates(use.op, ctorCall);
            });

            for (auto arg : object->borrowedArgs)
            {
                if (auto *retain = retainBefore(arg, ctorCall))
                {
                    run.fieldBorrowRetains.insert(retain);
                }
            }

            if (!dryRun)
            {
                newOp->setAttr(OWN_BORROWED_OBJECT_FIELDS_ATTR_NAME, mlir::DenseI32ArrayAttr::get(&getContext(), object->fields));
            }

            run.borrowingObjectCalls[ctorCall] = object.get();
            run.borrowingObjects.push_back(std::move(object));
        });
    }
    void OwnershipInferencePass::countRefusedRecords()
    {
        // the dry run's first report about each record's box (checkBorrowingRecords' subject)
        llvm::DenseMap<mlir::Operation *, const RecordedDiagnostic *> reportOf;
        for (auto &[subject, recorded] : fn.dryRunCapture)
        {
            auto *def = subject ? subject.getDefiningOp() : nullptr;
            auto varOp = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(def);
            if (def && ((mlir::isa<mlir_ts::NewOp>(def) && def->hasAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME)) ||
                        (varOp && !unboxedRecordFields(varOp).empty())))
            {
                reportOf.try_emplace(def, &recorded);
            }
        }

        if (reportOf.empty())
        {
            return;
        }

        // (a `try` not yet lowered to its invokes and landing pads: no handler to ask, it stays refused)
        auto unlowered = false;
        auto tries = false;
        getFunction().walk([&](mlir::Operation *op) {
            unlowered = unlowered || mlir::isa<mlir_ts::TryOp>(op);
            tries = tries || mlir::isa<mlir_ts::InvokeOp, mlir_ts::LandingPadOp>(op);
        });
        if (unlowered)
        {
            return;
        }

        for (auto &record : run.records)
        {
            // (a record returned is its callers' facts, decided before this pass: it stays refused)
            auto *def = record->box ? record->box.getOperation() : record->local.getOperation();
            auto found = reportOf.find(def);
            if (found == reportOf.end() || !record->walk.returns.empty())
            {
                continue;
            }

            auto unit = def->getResult(0);

            // a function with a `try`: the record's counts - the box's, rc's release through each field, and the count of each
            // field it borrowed - are given back at an exception's way out as at a `return`, by the frame's releases
            // UnwindReleasePass copies to a handler's exits; not where a handler touches the record or a field, nor where
            // nothing gives them back (unwindHandlersGiveBack, as for a counted `let`'s): there the error stays
            llvm::SmallVector<mlir::Value> touched{unit};
            if (record->local && record->local.getOperation() != def)
            {
                touched.push_back(record->local.getResult());
            }

            touched.append(record->interfaces.begin(), record->interfaces.end());
            for (auto &field : record->borrowed)
            {
                touched.push_back(field.store.getValue());
            }

            if (!handlersGiveBackFor(touched))
            {
                continue;
            }

            // ...nor a record thrown in a function with a `try` (`try { throw h } catch (e) {}`): it goes with the exception,
            // which no frame's release gives back - each throw's record leaked when looped. It stays an error, as a held
            // read's throw does (holdReadUntilExit). Thrown out of a function with no `try`, it is rc's as at a `return`.
            if (tries)
            {
                auto thrown = false;
                std::function<void(mlir::Operation *, mlir::Value)> throwOf = [&](mlir::Operation *user, mlir::Value) {
                    thrown = thrown || mlir::isa<mlir_ts::ThrowOp, mlir_ts::ThrowCallOp, mlir_ts::ThrowUnwindOp>(user);
                    // (thrown as what it is cast to - `any`'s box made of it: `throw h`)
                    if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user))
                    {
                        forEachUse(castOp.getResult(), throwOf);
                    }
                };
                for (auto value : touched)
                {
                    if (!value.getDefiningOp<mlir_ts::VariableOp>())
                    {
                        forEachUse(value, throwOf);
                        continue;
                    }

                    for (auto *user : value.getUsers())
                    {
                        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user); loadOp && loadOp.getReference() == value)
                        {
                            forEachUse(loadOp.getResult(), throwOf);
                        }
                    }
                }

                if (thrown)
                {
                    continue;
                }
            }

            if (!record->box)
            {
                // an unboxed record keeps rc's counts (UnboxedFlow::Counted): nothing to add
                fn.countedUnboxedLocals.insert(def);
                fn.countedOrder.push_back(unit);
                fn.dryRunDiagnostics.try_emplace(unit, *found->second);
                continue;
            }

            fn.countedRecordBoxes.insert(record->box.getOperation());
            for (auto &field : record->borrowed)
            {
                fn.countedRecordStores.push_back(field.store);
            }

            fn.countedOrder.push_back(unit);
            fn.dryRunDiagnostics.try_emplace(unit, *found->second);
        }
    }

    // The interface a counted record is seen through takes the vtable of the object literal back, in place of the copy
    // whose tag names the routine that leaves the borrowed fields to their owners
    // (OwnershipSignaturePass::giveBorrowingRecordsTheirVTables, whose walk to the vtable's address this repeats)
    void OwnershipInferencePass::useOrdinaryVTable(mlir_ts::NewInterfaceOp newInterfaceOp)
    {
        mlir::OpOperand *sourceUse = &newInterfaceOp.getInterfaceVTableMutable();
        while (auto castOp = sourceUse->get().getDefiningOp<mlir_ts::CastOp>())
        {
            sourceUse = &castOp.getInMutable();
        }

        if (auto newOp = sourceUse->get().getDefiningOp<mlir_ts::NewOp>())
        {
            sourceUse = nullptr;
            for (auto *user : newOp->getUsers())
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto loadOp = storeOp && storeOp.getReference() == newOp.getResult()
                                  ? storeOp.getValue().getDefiningOp<mlir_ts::LoadOp>()
                                  : mlir_ts::LoadOp();
                if (loadOp)
                {
                    sourceUse = &loadOp.getReferenceMutable();
                }
            }
        }

        auto addressOfOp = sourceUse ? sourceUse->get().getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp();
        auto module = getFunction()->getParentOfType<mlir::ModuleOp>();
        if (!addressOfOp || !module)
        {
            return;
        }

        // "<literal>.r<i>.r<j>..vtbl" -> "<literal>..vtbl"
        auto attr = newInterfaceOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME);
        std::string suffix;
        for (auto index : attr ? attr.asArrayRef() : llvm::ArrayRef<int32_t>())
        {
            suffix += ".r" + std::to_string(index);
        }

        suffix += "..vtbl";
        auto name = addressOfOp.getGlobalName();
        if (!attr || !name.ends_with(suffix))
        {
            return;
        }

        auto ordinaryName = (name.drop_back(suffix.size()) + "..vtbl").str();
        auto ordinaryOp = module.lookupSymbol<mlir_ts::GlobalOp>(ordinaryName);
        if (!ordinaryOp)
        {
            return;
        }

        mlir::OpBuilder builder(addressOfOp);
        sourceUse->set(builder.create<mlir_ts::AddressOfOp>(addressOfOp.getLoc(), ordinaryOp));
        if (addressOfOp->use_empty())
        {
            addressOfOp->erase();
        }
    }

    void OwnershipInferencePass::countParamCells()
    {
        // a captured parameter that is assigned (countsParamCell): its cell's count of the caller's value, as rc's
        // owned copy of the parameter takes on entry
        mlir::OpBuilder builder(&getContext());
        for (auto varOp : fn.countedParamCells)
        {
            // ...not of a parameter this function owns (a closure that escapes keeps it, OWN_PARAMS_ATTR_NAME): its
            // callers hand it a count, which the cell holds already - a second one would never be given back
            // (the signature pass's spec 76: a parameter's cell given to a closure that is kept - a box that owns its
            // captures - is kept by the function, and its callers move the value in)
            auto kept = llvm::any_of(varOp->getUsers(), [&](mlir::Operation *user) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto propertyRefOp = storeOp && storeOp.getValue() == varOp.getResult()
                                         ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                         : mlir_ts::PropertyRefOp();
                auto boundOp = propertyRefOp ? closureOfBox(propertyRefOp.getObjectRef()) : mlir_ts::CreateBoundFunctionOp();
                return boundOp && !boundOp->hasAttr(OWN_BORROWS_CAPTURES_ATTR_NAME);
            });
            if (kept)
            {
                continue;
            }

            builder.setInsertionPointAfter(varOp);
            builder.create<mlir_ts::RetainSlotOp>(varOp.getLoc(), varOp.getResult())
                ->setAttr(OWN_COUNTED_ATTR_NAME, builder.getUnitAttr());
        }
    }

    void OwnershipInferencePass::ownCountedRecords()
    {
        // an unboxed record counted as rc's: the retains its flow kept are counts
        if (!fn.countedUnboxedLocals.empty())
        {
            auto counted = mlir::UnitAttr::get(&getContext());
            getFunction()->walk([&](mlir::Operation *op) {
                auto value = mlir::isa<mlir_ts::RetainOp>(op) ? op->getOperand(0) : mlir::Value();
                auto flow = value ? unboxedRecordFlow(value) : UnboxedFlow::None;
                if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
                {
                    auto varOp = slotVariableOf(retainSlotOp.getSlot());
                    flow = varOp ? unboxedRecordSlotFlow(varOp) : UnboxedFlow::None;
                }

                if (flow == UnboxedFlow::Counted)
                {
                    op->setAttr(OWN_COUNTED_ATTR_NAME, counted);
                }
            });
        }

        if (fn.countedRecordBoxes.empty())
        {
            return;
        }

        // each field the record borrowed: the count rc's record holds of it, taken where it is stored into the literal
        mlir::OpBuilder builder(&getContext());
        auto unit = builder.getUnitAttr();
        for (auto storeOp : fn.countedRecordStores)
        {
            builder.setInsertionPoint(storeOp);
            builder.create<mlir_ts::RetainOp>(storeOp.getLoc(), storeOp.getValue())->setAttr(OWN_COUNTED_ATTR_NAME, unit);
        }

        // the box, and every interface made of it, released as an ordinary object: each field given back
        for (auto *box : fn.countedRecordBoxes)
        {
            llvm::SmallVector<mlir::Operation *> work{box};
            llvm::SmallPtrSet<mlir::Operation *, 8> seen;
            while (!work.empty())
            {
                auto *op = work.pop_back_val();
                if (!seen.insert(op).second)
                {
                    continue;
                }

                if (auto newInterfaceOp = mlir::dyn_cast<mlir_ts::NewInterfaceOp>(op);
                    newInterfaceOp && newInterfaceOp->hasAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME))
                {
                    useOrdinaryVTable(newInterfaceOp);
                }

                op->removeAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME);
                for (auto result : op->getResults())
                {
                    for (auto *user : result.getUsers())
                    {
                        if (mlir::isa<mlir_ts::CastOp, mlir_ts::NewInterfaceOp>(user) || user->hasAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME))
                        {
                            work.push_back(user);
                        }
                    }
                }
            }
        }
    }

} // namespace own_inference
