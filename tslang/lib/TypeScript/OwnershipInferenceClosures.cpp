// OwnershipInferencePass (see OwnershipInferencePass.h): closures (spec 2.5, phase 5) - captures,
// cells, generator state boxes and the fields they borrow, and the slots a closure takes.

#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

namespace own_inference
{

    static bool fillsGeneratorField(int64_t index, mlir_ts::StoreOp fill);

    // A closure stored into a field of the object it captures (spec 70; isBackReferenceBox)
    bool OwnershipInferencePass::isBackReference(Closure &closure)
    {
        return !closure.hasCells && isBackReferenceBox(closure.box);
    }

    void OwnershipInferencePass::classifyClosures()
    {
        // a bound method of `this` stored into a field of `this` (spec 70): it borrows the object, so
        // rc's reference for it goes, as a borrowing field's does
        getFunction().walk([&](mlir_ts::StoreOp storeOp) {
            if (isFieldOfMemberThis(storeOp.getReference()) && isBoundMethodOfMemberThis(storeOp.getValue()))
            {
                if (auto *retain = retainBefore(storeOp.getValue(), storeOp))
                {
                    run.fieldBorrowRetains.insert(retain);
                }
            }
        });

        getFunction().walk([&](mlir_ts::CreateBoundFunctionOp boundOp) {
            if (!boundOp->hasAttr(OWNS_CAPTURE_ATTR_NAME) || closureOfBox(boundOp.getThisVal()) != boundOp)
            {
                return;
            }

            auto closure = std::make_shared<Closure>();
            closure->op = boundOp;
            closure->box = boundOp.getThisVal();
            for (auto *user : closure->box.getUsers())
            {
                if (user == boundOp.getOperation())
                {
                    continue;
                }

                if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user))
                {
                    for (auto *fieldUser : propertyRefOp->getUsers())
                    {
                        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
                        {
                            closure->escape = closure->escape ? closure->escape : fieldUser;
                            continue;
                        }

                        closure->fills.push_back({propertyRefOp.getPosition(), storeOp});
                        closure->hasCells = closure->hasCells || mlir::isa<mlir_ts::RefType>(storeOp.getValue().getType());
                    }

                    continue;
                }

                if (isCall(user))
                {
                    closure->uses.push_back(user);
                    closure->boxUses.push_back(user);
                    continue;
                }

                closure->escape = closure->escape ? closure->escape : user;
            }

            if (auto *escape = followClosure(boundOp.getResult(), closure->uses, closure->ends, closure->aliased);
                escape && !closure->escape)
            {
                closure->escape = escape;
            }

            // a back-reference (spec 70): the field owns the closure, and its box borrows the object -
            // its routine frees the box alone (`__own_borrows_captures`), and rc's reference for the
            // copy goes, as a borrowing field's does
            if (isBackReference(*closure))
            {
                for (auto &fill : closure->fills)
                {
                    if (auto *retain = retainBefore(fill.second.getValue(), fill.second))
                    {
                        run.fieldBorrowRetains.insert(retain);
                    }

                    setAttrTracked(fill.second, OWN_CAPTURE_BORROW_ATTR_NAME);
                }

                setAttrTracked(boundOp, OWN_BORROWS_CAPTURES_ATTR_NAME);
                return;
            }

            // copies only: the box owns them (phase 4); only an alias needs deciding - unless the box
            // is given to a generator's maker whose result borrows from it
            if (!closure->hasCells)
            {
                // ...and only when every copy has an owner of its own: the box frees itself alone, so a
                // value made for it (a callback that captures, `a.filter((x) => x > n)`) would be
                // nobody's
                // ...or when it holds the member's `this` (a copy, spec 70) or another parameter's copy,
                // the caller's, as a closure that does not escape borrowed the cell it held before
                // ...a value a named `const` owns (`const B = new Back()`, kept as its value: OWNED_RESULT_NAMED_ATTR_NAME)
                // is no value made for the closure: the const releases it where its scope ends, and a closure that does
                // not escape borrows it as it borrows a parameter (TSLANG 238; it moved into the first box)
                auto ownedByNamedConst = [&](mlir::Value value) {
                    auto root = rootOf(value);
                    if (!root.getDefiningOp() || !isFresh(root))
                    {
                        return false;
                    }

                    // (a call made direct keeps it as OWNED_RESULT_NAMED_CALL_ATTR_NAME: `const B = mk()`, TSLANG 246)
                    // ...on the value or a cast on the way to it: `const k: K = new KS()` names the upcast, not the
                    // `new` (mm_fuzz --deep 1235187r: taken for a value made for the box, the closure went unchecked,
                    // and a call through its box after `let c14 = c13; c14 = ...` read the freed box)
                    for (auto current = value;;)
                    {
                        auto *def = current.getDefiningOp();
                        if (def && (def->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) || def->hasAttr(OWNED_RESULT_NAMED_CALL_ATTR_NAME)))
                        {
                            return true;
                        }

                        auto castOp = mlir::dyn_cast_or_null<mlir_ts::CastOp>(def);
                        if (!castOp || current == root)
                        {
                            return false;
                        }

                        current = castOp.getIn();
                    }
                };
                // ...and another closure that does not escape (cabLimb's `cap` calling its `ring`): its own frees it
                auto noneFresh = llvm::none_of(closure->fills, [&](auto &fill) {
                    auto value = fill.second.getValue();
                    return !holdsNoBlock(value) && isFresh(rootOf(value)) && !ownedByNamedConst(value) &&
                           !isNonEscapingClosureValue(value);
                });
                auto holdsParam = llvm::any_of(closure->fills, [&](auto &fill) {
                    return isBorrowableCapture(fill.second.getValue()) || ownedByNamedConst(fill.second.getValue()) ||
                           isNonEscapingClosureValue(fill.second.getValue());
                });
                closure->borrowsCopies =
                    !closure->escape && noneFresh &&
                    (holdsParam || llvm::any_of(closure->boxUses, [](mlir::Operation *use) {
                         return use->hasAttr(OWN_RESULT_BOUNDED_ATTR_NAME);
                     }));
                if (!closure->borrowsCopies)
                {
                    // what a closure that escapes took a copy of is the closure's: nothing uses it after
                    if (closure->escape)
                    {
                        checkEscapingCopies(*closure);
                    }

                    if (!closure->escape && closure->aliased)
                    {
                        run.closures.push_back(std::move(closure));
                    }

                    return;
                }
            }

            for (auto &fill : closure->fills)
            {
                auto storeOp = fill.second;
                auto isCell = mlir::isa<mlir_ts::RefType>(storeOp.getValue().getType());
                // an escaping closure's copies move into its box as in phase 4, rc's retain with them
                if (closure->escape && !isCell)
                {
                    continue;
                }

                if (auto *retain = retainBefore(storeOp.getValue(), storeOp))
                {
                    closure->retains.push_back(retain);
                    run.captureRetains.insert(retain);
                }

                if (!closure->escape && !isCell)
                {
                    setAttrTracked(storeOp, OWN_CAPTURE_BORROW_ATTR_NAME);
                    run.captureStores[storeOp] = closure.get();
                }
            }

            if (!closure->escape)
            {
                setAttrTracked(boundOp, OWN_BORROWS_CAPTURES_ATTR_NAME);
            }

            run.closureOf[boundOp.getOperation()] = closure.get();
            run.closures.push_back(std::move(closure));
        });
    }

    void OwnershipInferencePass::classifyLiteralCaptures()
    {
        getFunction().walk([&](mlir_ts::VariableOp boxOp) {
            if (!boxOp->hasAttr(CAPTURE_BOX_ATTR_NAME))
            {
                return;
            }

            // filled field by field, and stored once into a literal's `.captured`: `{ w: (x) => x * b.n }`
            // builds the literal in a local, then copies it into the object `ts.New` made
            llvm::SmallVector<mlir_ts::StoreOp> fills;
            llvm::SmallVector<mlir::Operation *> boxRetains;
            mlir_ts::VariableOp literalOp;
            int32_t capturedPosition = -1;
            for (auto &use : boxOp->getUses())
            {
                auto *user = use.getOwner();
                if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user))
                {
                    for (auto *fieldUser : propertyRefOp->getUsers())
                    {
                        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
                        {
                            return;
                        }

                        fills.push_back(storeOp);
                    }

                    continue;
                }

                // rc's count of the box, for the literal's reference
                if (mlir::isa<mlir_ts::RetainCellOp, mlir_ts::ReleaseCellOp>(user))
                {
                    if (mlir::isa<mlir_ts::RetainCellOp>(user))
                    {
                        boxRetains.push_back(user);
                    }

                    continue;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto fieldOp = storeOp && storeOp.getValue() == boxOp.getResult()
                                   ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                   : mlir_ts::PropertyRefOp();
                auto ownerOp = fieldOp ? fieldOp.getObjectRef().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                auto tupleType = ownerOp ? mlir::dyn_cast<mlir_ts::TupleType>(
                                               mlir::cast<mlir_ts::RefType>(ownerOp.getType()).getElementType())
                                         : mlir_ts::TupleType();
                auto fieldName = tupleType && fieldOp.getPosition() < tupleType.size()
                                     ? mlir::dyn_cast_or_null<mlir::StringAttr>(tupleType.getFieldInfo(fieldOp.getPosition()).id)
                                     : mlir::StringAttr();
                if (literalOp || !fieldName || fieldName.getValue() != CAPTURED_NAME)
                {
                    return;
                }

                literalOp = ownerOp;
                capturedPosition = static_cast<int32_t>(fieldOp.getPosition());
            }

            if (!literalOp)
            {
                return;
            }

            // ...read once, into the object it becomes
            llvm::SmallVector<mlir::Value> objects;
            for (auto *user : literalOp->getUsers())
            {
                if (mlir::isa<mlir_ts::PropertyRefOp>(user))
                {
                    continue;
                }

                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                if (!loadOp || !loadOp.getResult().hasOneUse())
                {
                    return;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(*loadOp.getResult().getUsers().begin());
                auto newOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::NewOp>() : mlir_ts::NewOp();
                if (!newOp)
                {
                    return;
                }

                objects.push_back(newOp.getResult());
            }

            if (objects.size() != 1)
            {
                return;
            }

            // the literal stays here: nothing stores, returns, captures or keeps it
            auto box = std::make_shared<Closure>();
            box->box = boxOp.getResult();
            llvm::SmallVector<BorrowUse> uses;
            auto newOp = objects.front().getDefiningOp<mlir_ts::NewOp>();
            if (llvm::is_contained(recordBorrowedFields(newOp), capturedPosition))
            {
                // ...or a borrowing record's box, seen only as interfaces given to calls that keep them
                // not (spec 68): their uses are the box's, and its release frees the box alone
                llvm::SmallVector<mlir::Value> interfaces;
                for (auto *user : newOp->getUsers())
                {
                    if (mlir::isa<mlir_ts::CastOp>(user))
                    {
                        for (auto *castUser : user->getUsers())
                        {
                            if (mlir::isa<mlir_ts::NewInterfaceOp>(castUser))
                            {
                                interfaces.push_back(castUser->getResult(0));
                            }
                        }
                    }
                }

                RecordWalk walk;
                llvm::SmallVector<mlir::Operation *, 2> kills{newOp.getOperation(), literalOp.getOperation()};
                walkRecord(interfaces, kills, walk);
                if (walk.kept || !walk.returns.empty())
                {
                    auto *at = walk.kept ? walk.kept : walk.returns.front();
                    at->emitError() << TSLANG_CODE(20770) << "-mm=own: an object literal that borrows what its arrows capture can't outlive this function";
                    signalPassFailure();
                    return;
                }

                uses.append(walk.uses.begin(), walk.uses.end());
            }
            // (an owned literal's own end - its release, or that of the local holding it: no use of what its box
            // borrows, which is emptied before it, OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME)
            else if (walkBorrowed(objects.front(), {}, uses, [&](mlir::Operation *user, llvm::ArrayRef<mlir::Operation *>) {
                         return mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp>(user);
                     }))
            {
                return;
            }

            llvm::erase_if(uses, [](BorrowUse &use) { return mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp>(use.op); });

            for (auto &use : uses)
            {
                box->uses.push_back(use.op);
            }

            // copies of values with an owner of their own, not one rc retained for the box
            llvm::SmallVector<mlir_ts::StoreOp> borrowed;
            for (auto storeOp : fills)
            {
                auto value = storeOp.getValue();
                // a cell of a `let` of this frame (spec 69): borrowed as a closure that does not escape
                // borrows it, the cell's own releases bounding the literal's uses (decideClosures)
                if (mlir::isa<mlir_ts::RefType>(value.getType()))
                {
                    if (!isCellVariable(value))
                    {
                        return;
                    }

                    if (auto *retain = retainBefore(value, storeOp))
                    {
                        box->retains.push_back(retain);
                    }

                    box->fills.push_back({0, storeOp});
                    box->hasCells = true;
                    continue;
                }

                if (holdsNoBlock(value))
                {
                    continue;
                }

                if (!hasOwnerOfItsOwn(value))
                {
                    return;
                }

                // rc's reference for the box goes with the borrow (decideClosures)
                if (auto *retain = retainBefore(value, storeOp))
                {
                    box->retains.push_back(retain);
                }

                borrowed.push_back(storeOp);
            }

            // ...and the box's own: no state's (classifyStateBoxes)
            box->retains.append(boxRetains.begin(), boxRetains.end());

            run.captureRetains.insert(box->retains.begin(), box->retains.end());
            if (!borrowed.empty() || !box->fills.empty())
            {
                run.borrowingLiterals.insert(objects.front());
            }

            for (auto storeOp : borrowed)
            {
                setAttrTracked(storeOp, OWN_CAPTURE_BORROW_ATTR_NAME);
                run.captureStores[storeOp] = box.get();
            }

            // a literal that is its own (owned, given back): its end gives back its box too, which must leave what it
            // borrows - each copy, and each cell of a `let` - to their owners
            if (!dryRun && llvm::any_of(newOp->getUsers(), [](mlir::Operation *user) {
                    return mlir::isa<mlir_ts::CastOp>(user) && user->hasAttr(OWNED_RESULT_ATTR_NAME);
                }))
            {
                llvm::SmallVector<int32_t> fields{capturedPosition};
                auto addField = [&](mlir_ts::StoreOp storeOp) {
                    if (auto fieldOp = storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>())
                    {
                        fields.push_back(static_cast<int32_t>(fieldOp.getPosition()));
                    }
                };
                for (auto storeOp : borrowed)
                {
                    addField(storeOp);
                }

                for (auto &fill : box->fills)
                {
                    addField(fill.second);
                }

                newOp->setAttr(OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME, mlir::DenseI32ArrayAttr::get(&getContext(), fields));
            }

            run.literalBoxes.push_back(std::move(box));
        });
    }

    llvm::SmallVector<int32_t> OwnershipInferencePass::borrowingFieldsOf(mlir::Type recordType)
    {
        llvm::SmallVector<int32_t> fields;
        if (auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(recordType))
        {
            recordType = objectType.getStorageType();
        }

        if (auto storageType = mlir::dyn_cast<mlir_ts::ObjectStorageType>(recordType))
        {
            recordType = mlir_ts::TupleType::get(&getContext(), storageType.getFields());
        }

        auto module = getFunction()->getParentOfType<mlir::ModuleOp>();
        auto entries = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_BORROWING_FIELDS_ATTR_NAME) : mlir::ArrayAttr();
        if (!entries)
        {
            return fields;
        }

        for (auto entry : entries.getAsRange<mlir::ArrayAttr>())
        {
            if (mlir::cast<mlir::TypeAttr>(entry[0]).getValue() == recordType)
            {
                auto indices = mlir::cast<mlir::DenseI32ArrayAttr>(entry[1]).asArrayRef();
                fields.append(indices.begin(), indices.end());
            }
        }

        return fields;
    }

    bool OwnershipInferencePass::ownsKeptState(mlir::Type recordType)
    {
        auto fields = borrowingFieldsOf(recordType);
        return !fields.empty() && fields.front() < 0;
    }

    bool OwnershipInferencePass::isYieldedField(mlir::Value ref)
    {
        return own_facts::isYieldedField(ref);
    }

    bool OwnershipInferencePass::isBorrowingField(mlir::Value ref)
    {
        auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
        if (!propertyRefOp)
        {
            return false;
        }

        auto fields = borrowingFieldsOf(propertyRefOp->getOperand(0).getType());
        return fields.size() > 1 && llvm::is_contained(llvm::ArrayRef<int32_t>(fields).drop_front(),
                                                       static_cast<int32_t>(propertyRefOp.getPosition()));
    }

    void OwnershipInferencePass::classifyBorrowingFields()
    {
        getFunction().walk([&](mlir::Operation *op) {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op); storeOp && isBorrowingField(storeOp.getReference()))
            {
                setAttrTracked(storeOp, OWN_CAPTURE_BORROW_ATTR_NAME);
                if (auto *retain = retainBefore(storeOp.getValue(), storeOp))
                {
                    run.fieldBorrowRetains.insert(retain);
                }
            }
            else if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op);
                     releaseSlotOp && isBorrowingField(releaseSlotOp.getSlot()))
            {
                run.fieldBorrowReleases.push_back(op);
            }
        });
    }

    void OwnershipInferencePass::classifyArgumentArrays()
    {
        getFunction().walk([&](mlir_ts::CreateArrayOp arrayOp) {
            // the array a rest parameter is given (`a.concat(b)`), made of values that are not its
            // own to take, and given to one call that borrows it (spec 49)
            auto result = arrayOp.getResult();
            if (arrayOp->getNumOperands() == 0 || !result.hasOneUse())
            {
                return;
            }

            auto *call = *result.getUsers().begin();
            if (!isCall(call) || call->hasTrait<mlir::OpTrait::IsTerminator>() || isKeptArgument(call, result) ||
                !llvm::is_contained(callArgs(call), result))
            {
                return;
            }

            // ...nor one a closure of the callee may capture (OWN_CAPTURED_ARGS_ATTR_NAME): the flag counts that capture
            // in the callee, so the array outlives the call, and owns its elements as rc's does (#1379)
            if (countsFallback && llvm::any_of(capturedArgs(call), [&](int32_t index) {
                    auto args = callArgs(call);
                    return index >= 0 && static_cast<size_t>(index) < args.size() && args[index] == result;
                }))
            {
                return;
            }

            llvm::SmallVector<mlir::Operation *> retains;
            for (auto element : arrayOp->getOperands())
            {
                if (holdsNoBlock(element))
                {
                    continue;
                }

                // a fresh value nothing else releases would be the array's alone, which a release of
                // the array alone leaks; a named one (`const a = new C()`) has its own release
                auto root = rootOf(element);
                auto releasedElsewhere = false;
                forEachUse(root, [&](mlir::Operation *user, mlir::Value) {
                    releasedElsewhere = releasedElsewhere || mlir::isa<mlir_ts::ReleaseOp>(user);
                });
                auto *retain = isFresh(root) && !releasedElsewhere ? nullptr : retainBefore(element, arrayOp);
                if (!retain)
                {
                    return;
                }

                retains.push_back(retain);
            }

            // nothing borrowed (an array of numbers), or a result that borrows the array and outlives
            // the call: the array stays the plain value it is
            auto args = callArgs(call);
            auto resultBorrowsArray = llvm::any_of(resultBorrowsAll(call), [&](int index) {
                return static_cast<size_t>(index) < args.size() && args[index] == result;
            });
            if (retains.empty() || resultBorrowsArray || (call->getNumResults() == 1 && borrowingCall(call->getResult(0))))
            {
                return;
            }

            // a callee that may overwrite an element (`p[0] = v`) gives back the old one, which is not
            // the array's to give: the borrowed value is freed under its owner, and the new one is
            // lost with the array's shallow release. So is a callee that may destroy anything
            auto elementSlot = mlir_ts::RefType::get(mlir::cast<mlir_ts::ArrayType>(result.getType()).getElementType());
            auto places = callDropFields(call);
            if (!callNoDrops(call) && (!places || llvm::any_of(*places, [&](auto &place) {
                                           return place.first == -1 && place.second == elementSlot;
                                       })))
            {
                return;
            }

            // rc's references for the elements go: the array borrows them, for as long as the call
            setAttrTracked(arrayOp, OWN_BORROWING_ARRAY_ATTR_NAME);
            run.fieldBorrowRetains.insert(retains.begin(), retains.end());

            // and the array itself is given back after the call, without what it holds
            if (!dryRun)
            {
                mlir::OpBuilder builder(call->getContext());
                builder.setInsertionPointAfter(call);
                auto releaseOp = builder.create<mlir_ts::ReleaseOp>(call->getLoc(), result);
                releaseOp->setAttr(OWN_SHALLOW_RELEASE_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
            }
        });
    }

    void OwnershipInferencePass::classifyLocalBorrowingArrays()
    {
        getFunction().walk([&](mlir_ts::CreateArrayOp arrayOp) {
            // `const pipelines = [this.a, this.b]` (TSLANG 55): an array literal in a local, made only
            // of what it does not own - each a read out of a place (a field, an element) or a
            // parameter - and only read: its length and its elements. It borrows its elements as the
            // array a rest parameter is given does (spec 49), for as long as it is used.
            auto result = arrayOp.getResult();
            if (arrayOp->getNumOperands() == 0 || hasFact(arrayOp, OWN_BORROWING_ARRAY_ATTR_NAME) || result.use_empty())
            {
                return;
            }

            // held in a local, or used as it is (`for (const p of [this.a, this.b])`)
            auto slot = result.hasOneUse() ? mlir::dyn_cast<mlir_ts::VariableOp>(*result.getUsers().begin()) : mlir_ts::VariableOp();
            if (slot && (slot.getInitializer() != result || slot.getCaptured().value_or(false)))
            {
                return;
            }

            llvm::SmallVector<mlir::Operation *> retains;
            for (auto element : arrayOp->getOperands())
            {
                if (holdsNoBlock(element))
                {
                    continue;
                }

                auto root = rootOf(element);
                auto rootLoad = root.getDefiningOp<mlir_ts::LoadOp>();
                auto paramSlot = rootLoad ? rootLoad.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                int index = -1;
                auto isParameter = paramSlot && isParameterSlot(paramSlot, index);
                auto *retain = retainBefore(element, arrayOp);
                if (!retain || (!placeReadOf(root) && !isParameter))
                {
                    return;
                }

                retains.push_back(retain);
            }

            if (retains.empty())
            {
                return;
            }

            // the local: read, and given back - never written, never passed on
            llvm::SmallVector<mlir::Operation *> releases;
            llvm::SmallVector<mlir::Value> reads;
            if (slot)
            {
                for (auto *user : slot->getUsers())
                {
                    if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                    {
                        reads.push_back(loadOp.getResult());
                    }
                    else if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
                    {
                        releases.push_back(user);
                    }
                    else if (!mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::DebugVariableOp>(user))
                    {
                        return;
                    }
                }
            }
            else
            {
                reads.push_back(result);
            }

            // each read: its length, or an element read out of it (and not written); the array used
            // as it is is given back by a `ts.Release` of its own
            for (auto read : reads)
            {
                for (auto *user : read.getUsers())
                {
                    if (mlir::isa<mlir_ts::LengthOfOp, mlir_ts::DebugVariableOp>(user))
                    {
                        continue;
                    }

                    if (!slot && mlir::isa<mlir_ts::ReleaseOp>(user))
                    {
                        releases.push_back(user);
                        continue;
                    }

                    auto elementRefOp = mlir::dyn_cast<mlir_ts::ElementRefOp>(user);
                    if (!elementRefOp || elementRefOp.getArray() != read ||
                        llvm::any_of(elementRefOp->getUsers(), [](mlir::Operation *refUser) { return !mlir::isa<mlir_ts::LoadOp>(refUser); }))
                    {
                        return;
                    }
                }
            }

            // what reads the array reads what it borrows: each use bounds every element (walkBorrowed)
            RecordWalk walk;
            walkRecord({result}, {}, walk);
            if (walk.kept || !walk.returns.empty())
            {
                return;
            }

            setAttrTracked(arrayOp, OWN_BORROWING_ARRAY_ATTR_NAME);
            run.fieldBorrowRetains.insert(retains.begin(), retains.end());
            run.arrayElementUses[arrayOp.getOperation()] = walk.uses;
            // its releases give back the array, without what it holds
            for (auto *release : releases)
            {
                setAttrTracked(release, OWN_SHALLOW_RELEASE_ATTR_NAME);
            }
        });
    }

    mlir::Operation *OwnershipInferencePass::freedWhileUsed(mlir::Operation *made, llvm::ArrayRef<mlir::Operation *> uses,
                                                            llvm::ArrayRef<mlir::Operation *> ownReleases)
    {
        // what may free a value something else owns: a call that may drop, a change of an array's
        // length, an exchange, a slot's release (an owner given a new value or ending, an element
        // overwritten), a `delete` - not the borrower's own releases
        auto frees = [&](mlir::Operation *op) {
            if (llvm::is_contained(ownReleases, op))
            {
                return false;
            }

            if (growsOnly(op))
            {
                return false;
            }

            return (isCall(op) && !callNoDrops(op)) ||
                   mlir::isa<mlir_ts::ArrayPopOp, mlir_ts::ArrayShiftOp, mlir_ts::ArraySpliceOp, mlir_ts::SetLengthOfOp,
                             mlir_ts::SwapOp, mlir_ts::ReleaseSlotOp, mlir_ts::DeleteOp>(op);
        };

        mlir::Operation *freer = nullptr;
        getFunction().walk([&](mlir::Operation *op) {
            if (freer || !frees(op) || !reachableAfter(made, op, llvm::ArrayRef<mlir::Operation *>()))
            {
                return;
            }

            // (in a loop, a use the next round reaches is of the borrower made again)
            if (llvm::any_of(uses, [&](mlir::Operation *use) { return reachableAfter(op, use, made); }))
            {
                freer = op;
            }
        });

        return freer;
    }

    void OwnershipInferencePass::classifyBorrowingBoxes()
    {
        getFunction().walk([&](mlir_ts::CastOp castOp) {
            // `(<Failed><any>s).code`, `const box = a as any; (box as number[]).push(2)` (spec 92, USER
            // RULING 2026-11-16): an `any` box made of a value it does not own - a parameter, a field, a
            // local - only to be cast back and read borrows the value: rc's reference for the box's
            // payload goes, and the box's releases free the box without what it holds. A box stored,
            // returned or kept follows the `any` rules (a copy, or a stop for an object).
            if (!mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getType()))
            {
                return;
            }

            // (a box seen as `unknown`, or back, is that box: followed from where it is made)
            auto isBox = [](mlir::Type type) { return mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(type); };
            auto in = castOp.getIn();
            if (isBox(in.getType()))
            {
                return;
            }

            auto root = rootOf(in);
            if (!ownsHeap(in) || isHandle(in) || isCopyableString(in.getType()) || isConstantData(root))
            {
                return;
            }

            auto *payloadRetain = retainBefore(in, castOp);
            if (!payloadRetain)
            {
                return;
            }

            // the `const` a value is declared into, beside rc's retain for it (a consuming `let`); `ok` is
            // false for any other use beside a `const`
            auto localOf = [](mlir::Value value, bool &ok) {
                ok = true;
                mlir_ts::VariableOp local;
                for (auto *user : value.getUsers())
                {
                    if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
                    {
                        ok = ok && !local && varOp.getInitializer() == value && !varOp.getCaptured().value_or(false);
                        local = varOp;
                    }
                }

                ok = ok && (!local || llvm::all_of(value.getUsers(), [](mlir::Operation *user) {
                                return mlir::isa<mlir_ts::VariableOp, mlir_ts::RetainOp>(user);
                            }));
                return local;
            };

            llvm::SmallVector<mlir::Operation *> releases;
            mlir::Value box = castOp.getResult();
            // `const u: unknown = x`: the box is used through its one view only
            auto onlyView = [&](mlir::Value value) {
                mlir::Value view;
                for (auto *user : value.getUsers())
                {
                    if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::DebugVariableOp>(user))
                    {
                        continue;
                    }

                    auto viewOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
                    if (view || !viewOp || !isBox(viewOp.getType()))
                    {
                        return mlir::Value();
                    }

                    view = viewOp.getResult();
                }

                return view;
            };
            while (auto view = onlyView(box))
            {
                for (auto *user : box.getUsers())
                {
                    if (mlir::isa<mlir_ts::ReleaseOp>(user))
                    {
                        releases.push_back(user);
                    }
                }

                box = view;
            }

            auto boxOk = true;
            auto slot = localOf(box, boxOk);
            if (!boxOk)
            {
                return;
            }

            llvm::SmallVector<mlir::Value> reads;
            if (slot)
            {
                for (auto *user : slot->getUsers())
                {
                    if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                    {
                        reads.push_back(loadOp.getResult());
                    }
                    else if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
                    {
                        releases.push_back(user);
                    }
                    else if (!mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::DebugVariableOp>(user))
                    {
                        return;
                    }
                }
            }
            else
            {
                reads.push_back(box);
            }

            // each read: cast back (an unbox), tested (its type, its layout), given to a call that keeps
            // nothing of it, or released
            llvm::SmallVector<mlir::Value> unboxes;
            llvm::SmallVector<mlir::Operation *> uses;
            for (size_t readIndex = 0; readIndex < reads.size(); readIndex++)
            {
                auto read = reads[readIndex];
                for (auto &use : read.getUses())
                {
                    auto *user = use.getOwner();
                    // (seen as the other of `any` and `unknown`: read there)
                    if (auto viewOp = mlir::dyn_cast<mlir_ts::CastOp>(user); viewOp && isBox(viewOp.getType()))
                    {
                        uses.push_back(user);
                        reads.push_back(viewOp.getResult());
                        continue;
                    }

                    // (the box's own counting reads nothing of what it holds: its shallow release frees
                    // the box only, wherever it is)
                    if (mlir::isa<mlir_ts::ReleaseOp>(user))
                    {
                        releases.push_back(user);
                        continue;
                    }

                    if (mlir::isa<mlir_ts::RetainOp, mlir_ts::DebugVariableOp>(user))
                    {
                        continue;
                    }

                    uses.push_back(user);
                    if (mlir::isa<mlir_ts::TypeOfOp, mlir_ts::TypeOfAnyOp, mlir_ts::IsTupleOfLayoutOp, mlir_ts::AnyCallAdapterOp, mlir_ts::AnyKeysAdapterOp, mlir_ts::ActualClassKeysOp, mlir_ts::ActualClassTextOp, mlir_ts::ActualClassValueOp, mlir_ts::ActualClassNumberOp, mlir_ts::InterfaceObjectBoxOp>(user))
                    {
                        continue;
                    }

                    // (a tuple of plain data read out of it - a number layout of an object's fields - is a copy that holds
                    // nothing of the box: not an unbox to follow)
                    if (auto unboxOp = mlir::dyn_cast<mlir_ts::CastOp>(user); unboxOp && mlir::isa<mlir_ts::TupleType>(unboxOp.getType())
                        && !ownsHeap(unboxOp.getResult()))
                    {
                        continue;
                    }

                    if (auto unboxOp = mlir::dyn_cast<mlir_ts::CastOp>(user); unboxOp && !mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(unboxOp.getType()))
                    {
                        unboxes.push_back(unboxOp.getResult());
                        continue;
                    }

                    if (isCall(user))
                    {
                        auto args = callArgs(user);
                        auto kept = ownedParams(user);
                        auto keeps = false;
                        for (auto [index, arg] : llvm::enumerate(args))
                        {
                            keeps = keeps || (arg == read && llvm::is_contained(kept, static_cast<int32_t>(index)));
                        }

                        if (!keeps && llvm::is_contained(args, read))
                        {
                            // a class cast back out of it (`___unbox<T>`): a result that borrows the box
                            auto borrowsBox = llvm::any_of(resultBorrowsAll(user), [&](int index) {
                                return static_cast<size_t>(index) < args.size() && args[index] == read;
                            });
                            if (borrowsBox && user->getNumResults() == 1)
                            {
                                unboxes.push_back(user->getResult(0));
                            }

                            continue;
                        }
                    }

                    return;
                }
            }

            if (unboxes.empty())
            {
                return;
            }

            // what is cast back, held in a `const` never assigned: the local borrows it too - rc's counting
            // of it goes
            llvm::SmallVector<mlir::Operation *> unboxRetains;
            llvm::SmallVector<mlir::Operation *> unboxReleases;
            for (auto unbox : unboxes)
            {
                auto unboxOk = true;
                auto unboxSlot = localOf(unbox, unboxOk);
                if (!unboxSlot)
                {
                    continue;
                }

                if (!unboxOk)
                {
                    return;
                }

                // rc's retain for the `const` taking it
                for (auto *user : unbox.getUsers())
                {
                    if (mlir::isa<mlir_ts::RetainOp>(user))
                    {
                        unboxRetains.push_back(user);
                    }
                }

                for (auto *user : unboxSlot->getUsers())
                {
                    if (mlir::isa<mlir_ts::RetainSlotOp>(user))
                    {
                        unboxRetains.push_back(user);
                    }
                    else if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
                    {
                        unboxReleases.push_back(user);
                    }
                    else if (mlir::isa<mlir_ts::StoreOp>(user) && mlir::cast<mlir_ts::StoreOp>(user).getReference() == unboxSlot.getResult())
                    {
                        return; // assigned
                    }
                }
            }

            RecordWalk walk;
            walkRecord(unboxes, {}, walk);
            if (walk.kept || !walk.returns.empty())
            {
                return;
            }

            for (auto &use : walk.uses)
            {
                uses.push_back(use.op);
            }

            if (freedWhileUsed(castOp, uses, releases))
            {
                return;
            }

            // a fresh value this function owns (`const b = makeBig()`): its own release may not come
            // between the box and a use of it
            if (isFresh(root))
            {
                auto released = false;
                forEachUse(root, [&](mlir::Operation *user, mlir::Value) {
                    if (!released && mlir::isa<mlir_ts::ReleaseOp>(user) && reachableAfter(castOp, user, llvm::ArrayRef<mlir::Operation *>()))
                    {
                        released = llvm::any_of(uses, [&](mlir::Operation *use) { return reachableAfter(user, use, castOp.getOperation()); });
                    }
                });

                if (released)
                {
                    return;
                }
            }

            setAttrTracked(castOp, OWN_BORROWING_BOX_ATTR_NAME);
            run.fieldBorrowRetains.insert(payloadRetain);
            run.fieldBorrowRetains.insert(unboxRetains.begin(), unboxRetains.end());
            run.fieldBorrowReleases.append(unboxReleases.begin(), unboxReleases.end());
            // what borrows the value it boxes is used wherever the box, or what is cast back out of it, is
            run.arrayElementUses[castOp.getOperation()] = walk.uses;
            for (auto *release : releases)
            {
                setAttrTracked(release, OWN_SHALLOW_RELEASE_ATTR_NAME);
            }
        });
    }

    void OwnershipInferencePass::classifyArrayViews()
    {
        getFunction().walk([&](mlir_ts::ArrayViewOp viewOp) {
            // `const w = a.view(0, 1)` (spec 91): a copy of the element pointers of a slice of `a`, which
            // under own retains none of them. A view only read - its length and its elements - borrows
            // them, as an array literal of borrowed elements does (TSLANG 55): rc's reference for the
            // local goes, and its release gives back the copy without what it holds. Any other view
            // keeps rc's reference, a second reference of each element, and is refused.
            auto result = viewOp.getResult();
            if (result.use_empty())
            {
                return;
            }

            // of an array that outlives it: not a temporary the view's statement releases
            if (isFresh(rootOf(viewOp.getOp())))
            {
                return;
            }

            auto slot = result.hasOneUse() ? mlir::dyn_cast<mlir_ts::VariableOp>(*result.getUsers().begin()) : mlir_ts::VariableOp();
            if (slot && (slot.getInitializer() != result || slot.getCaptured().value_or(false)))
            {
                return;
            }

            // the local: read, and given back - never written, never passed on
            llvm::SmallVector<mlir::Operation *> releases;
            llvm::SmallVector<mlir::Operation *> retains;
            llvm::SmallVector<mlir::Value> reads;
            if (slot)
            {
                for (auto *user : slot->getUsers())
                {
                    if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                    {
                        reads.push_back(loadOp.getResult());
                    }
                    else if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
                    {
                        releases.push_back(user);
                    }
                    else if (mlir::isa<mlir_ts::RetainSlotOp>(user))
                    {
                        retains.push_back(user);
                    }
                    else if (!mlir::isa<mlir_ts::DebugVariableOp>(user))
                    {
                        return;
                    }
                }
            }
            else
            {
                reads.push_back(result);
            }

            // each read: its length, or an element read out of it (and not written)
            for (auto read : reads)
            {
                for (auto *user : read.getUsers())
                {
                    if (mlir::isa<mlir_ts::LengthOfOp, mlir_ts::DebugVariableOp>(user))
                    {
                        continue;
                    }

                    if (!slot && mlir::isa<mlir_ts::ReleaseOp>(user))
                    {
                        releases.push_back(user);
                        continue;
                    }

                    auto elementRefOp = mlir::dyn_cast<mlir_ts::ElementRefOp>(user);
                    if (!elementRefOp || elementRefOp.getArray() != read ||
                        llvm::any_of(elementRefOp->getUsers(), [](mlir::Operation *refUser) { return !mlir::isa<mlir_ts::LoadOp>(refUser); }))
                    {
                        return;
                    }
                }
            }

            RecordWalk walk;
            walkRecord({result}, {}, walk);
            if (walk.kept || !walk.returns.empty())
            {
                return;
            }

            // nothing that may free an element of the array between the view and a use of it: a call
            // that may drop, a change of an array's length, a slot's release (the array's owner given
            // a new value or ending, an element overwritten), a `delete`
            llvm::SmallVector<mlir::Operation *> uses;
            for (auto &use : walk.uses)
            {
                uses.push_back(use.op);
            }

            for (auto read : reads)
            {
                for (auto *user : read.getUsers())
                {
                    uses.push_back(user);
                }
            }

            auto *freer = freedWhileUsed(viewOp, uses, releases);

            if (freer)
            {
                if (reporting())
                {
                    auto diag = viewOp->emitError() << TSLANG_CODE(20771) << "a view of an array borrows its elements, but something that may free "
                                                  "one runs while the view is still read; read the view first, or copy it";
                    diag.attachNote(freer->getLoc()) << "this may free an element";
                    signalPassFailure();
                }

                // (reported: rc's reference for the local is not a second error)
                run.fieldBorrowRetains.insert(retains.begin(), retains.end());
                return;
            }

            setAttrTracked(viewOp, OWN_BORROWING_ARRAY_ATTR_NAME);
            run.fieldBorrowRetains.insert(retains.begin(), retains.end());
            // what borrows the array it is a view of (a field read, a `let`) is used wherever the view is
            run.arrayElementUses[viewOp.getOperation()] = walk.uses;
            // its releases give back the copy, without what it holds
            for (auto *release : releases)
            {
                setAttrTracked(release, OWN_SHALLOW_RELEASE_ATTR_NAME);
            }
        });
    }

    bool OwnershipInferencePass::isBorrowingCell(mlir::Value ref)
    {
        auto cellLoad = ref.getDefiningOp<mlir_ts::LoadOp>();
        return cellLoad && isBorrowingBoxField(cellLoad.getReference());
    }

    bool OwnershipInferencePass::isBorrowingBoxField(mlir::Value ref)
    {
        auto cellRef = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
        auto boxLoad = cellRef ? cellRef->getOperand(0).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        auto boxRef = boxLoad ? boxLoad.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        if (!boxRef)
        {
            return false;
        }

        auto fields = borrowingFieldsOf(boxRef->getOperand(0).getType());
        return !fields.empty() && fields.front() == static_cast<int32_t>(boxRef.getPosition());
    }

    // The name of a generator's argument whose cell is read out of the state's box (isBorrowingCell): the box's field
    static std::string borrowedCellName(mlir::Value cell, llvm::StringRef fallback)
    {
        auto loadOp = cell.getDefiningOp<mlir_ts::LoadOp>();
        auto fieldOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        auto boxType = fieldOp ? mlir::dyn_cast<mlir_ts::RefType>(fieldOp->getOperand(0).getType()) : mlir_ts::RefType();
        auto tupleType = boxType ? mlir::dyn_cast<mlir_ts::TupleType>(boxType.getElementType()) : mlir_ts::TupleType();
        auto id = tupleType ? mlir::dyn_cast_or_null<mlir::StringAttr>(tupleType.getFieldInfo(fieldOp.getPosition()).id)
                            : mlir::StringAttr();
        return id ? id.getValue().str() : fallback.str();
    }

    void OwnershipInferencePass::checkBorrowedReads()
    {
        // a generator's parameter assigned in its body (`c = new S()` in `next`): its cell, in the state's box, borrows
        // the caller's value, which the assignment's release would free - and nothing would own the new one (#1358)
        auto assigned = false;
        getFunction().walk([&](mlir::Operation *op) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
            auto cell = mlir::isa<mlir_ts::ReleaseSlotOp>(op) ? op->getOperand(0)
                        : storeOp                             ? storeOp.getReference()
                                                              : mlir::Value();
            if (assigned || !cell || !isBorrowingCell(cell) || !ownsHeap(op->getLoc(), mlir::cast<mlir_ts::RefType>(cell.getType()).getElementType()))
            {
                return;
            }

            assigned = true;
            reportCapturedParamAssigned(op, borrowedCellName(cell, ownerName(cell)));
        });

        getFunction().walk([&](mlir_ts::LoadOp loadOp) {
            auto ref = loadOp.getReference();
            if (!ownsHeap(loadOp.getResult()) || !(isBorrowingCell(ref) || isBorrowingBoxField(ref) || isBorrowingField(ref)))
            {
                return;
            }

            auto reported = false;
            forEachUse(loadOp.getResult(), [&](mlir::Operation *user, mlir::Value used) {
                if (reported || isBorrow(user, used) || run.fieldBorrowRetains.contains(user))
                {
                    return;
                }

                reportPlaceBorrowEscapes(user, ownerName(loadOp.getResult()), "the generator's argument");
                reported = true;
            });
        });
    }

    void OwnershipInferencePass::checkRestTakes()
    {
        getFunction().walk([&](mlir::Operation *op) {
            if (!takenOutOfBorrowedRest(op) || !reporting())
            {
                return;
            }

            op->emitError() << TSLANG_CODE(20772) << "an element taken out of a rest parameter is the caller's: -mm=own lets a function take one "
                          "only when it keeps what it takes; read it by its index instead";
            signalPassFailure();
        });
    }

    // the callee of a call that would give an element a second owner (`arr.values()` of a class array), when it is
    // one: checkCannotShare refuses it
    static mlir_ts::FuncOp cannotShareCallee(mlir::Operation *op)
    {
        auto symbol = op->getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
        if (!symbol)
        {
            symbol = op->getAttrOfType<mlir::FlatSymbolRefAttr>("identifier");
        }

        auto callee = symbol ? mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::FuncOp>(op, symbol) : mlir_ts::FuncOp();
        return callee && callee->hasAttr(OWN_CANNOT_SHARE_ATTR_NAME) ? callee : mlir_ts::FuncOp();
    }

    bool OwnershipInferencePass::refusesCannotShare()
    {
        if (getFunction()->hasAttr(OWN_CANNOT_SHARE_ATTR_NAME))
        {
            return false;
        }

        auto found = false;
        getFunction().walk([&](mlir::Operation *op) {
            if (!found && cannotShareCallee(op))
            {
                found = true;
            }
        });
        return found;
    }

    void OwnershipInferencePass::checkCannotShare()
    {
        if (getFunction()->hasAttr(OWN_CANNOT_SHARE_ATTR_NAME))
        {
            return;
        }

        getFunction().walk([&](mlir::Operation *op) {
            auto callee = cannotShareCallee(op);
            auto elementType = callee ? callee->getAttrOfType<mlir::StringAttr>(OWN_CANNOT_SHARE_ATTR_NAME) : mlir::StringAttr();
            if (!elementType || !reporting())
            {
                return;
            }

            // the method's own name: `Array<!ts.class<Item, ...>>.slice` is `slice`
            std::string name;
            auto depth = 0;
            for (auto c : callee.getSymName())
            {
                depth += c == '<' ? 1 : c == '>' ? -1 : 0;
                if (depth == 0 && c != '>')
                {
                    name = c == '.' ? std::string() : name + c;
                }
            }

            op->emitError() << TSLANG_CODE(20773) << "'" << name << "' would give an element of type '" << elementType.getValue()
                               << "' a second owner, which -mm=own cannot do; hold the elements as 'Shared<"
                               << elementType.getValue() << ">'";
            signalPassFailure();
        });
    }

    void OwnershipInferencePass::checkBoundedResults()
    {
        getFunction().walk([&](mlir::Operation *call) {
            auto bounded = call->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RESULT_BOUNDED_ATTR_NAME);
            // a number holds nothing a bound could outlive: `return apply({ w: (x) => x + item.n })`
            // makes a state-shaped literal, not a result that borrows `item`
            if (!bounded || !isCall(call) || call->getNumResults() != 1 || !ownsHeap(call->getResult(0)))
            {
                return;
            }

            auto name = ownerName(call->getResult(0));
            auto args = callArgs(call);

            // Borrowing only immortal globals (spec 25: never given another value, never freed) it
            // outlives nothing, wherever it is kept: `const it = map.values()` at the top of a script.
            // One of them at least: a callback that holds no block says nothing of the array `.map` reads.
            auto immortals = 0;
            auto boundedByImmortals = llvm::all_of(bounded.asArrayRef(), [&](int32_t index) {
                if (static_cast<size_t>(index) >= args.size())
                {
                    return true;
                }

                auto root = rootOf(args[index]);
                if (auto object = boundThis(root))
                {
                    root = rootOf(object);
                }

                // ...or a string literal, in read-only data: `const m = /\d+/.exec("a1")` at the top of a script
                // (TSLANG 2476)
                if (isImmortalGlobalRead(root) || isImmortalLiteral(args[index]))
                {
                    immortals++;
                    return true;
                }

                return holdsNoBlock(args[index]);
            });
            if (boundedByImmortals && immortals > 0)
            {
                return;
            }

            // Bounded only by what this generator's own state borrows (`yield* this.range()` in a generator
            // method's step: the delegate borrows `this`, as the state does), it may be kept in a field of that
            // state - the state does not outlive what it borrows, so neither does the field (TSLANG 159).
            mlir::Value boundingState;
            auto boundedByState = llvm::all_of(bounded.asArrayRef(), [&](int32_t index) {
                if (static_cast<size_t>(index) >= args.size() || holdsNoBlock(args[index]))
                {
                    return true;
                }

                auto root = rootOf(args[index]);
                if (auto object = boundThis(root))
                {
                    root = rootOf(object);
                }

                auto slot = borrowedStateSlotOf(root);
                if (!slot || (boundingState && boundingState != slot))
                {
                    return false;
                }

                boundingState = slot;
                return true;
            }) && boundingState;
            auto storedInState = [&](mlir_ts::StoreOp storeOp) {
                return boundedByState && stateSlotOfField(storeOp.getReference()) == boundingState;
            };

            llvm::SmallVector<mlir::Operation *> uses;
            if (auto *kept = boundedUses(call->getResult(0), uses, storedInState))
            {
                // an object of a class is no generator: one a function made that reads its argument (TSLANG 2476)
                std::function<bool(mlir::Type)> isObject = [&](mlir::Type type) {
                    if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
                    {
                        return isObject(optionalType.getElementType());
                    }

                    if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
                    {
                        return llvm::any_of(unionType.getTypes(), isObject);
                    }

                    return mlir::isa<mlir_ts::ClassType>(type);
                };
                reportPlaceBorrowEscapes(kept, name,
                                         isObject(call->getResult(0).getType()) ? "the arguments it was made from"
                                                                                : "its generator's arguments");
                return;
            }
            for (auto index : bounded.asArrayRef())
            {
                if (static_cast<size_t>(index) >= args.size())
                {
                    continue;
                }

                // a closure's box (`.map(f)` calls its maker with it): it lives while the closures on
                // it do, and what it holds while their owners do. A reference to storage, so first.
                auto root = rootOf(args[index]);
                // the object a method is called on (`w.iter()` of a class that is not `@final`)
                if (auto object = boundThis(root))
                {
                    root = rootOf(object);
                }

                if (auto boxOp = root.getDefiningOp<mlir_ts::VariableOp>(); boxOp && boxOp->hasAttr(CAPTURE_BOX_ATTR_NAME))
                {
                    if (!checkBoundedByBox(call, root, uses, name))
                    {
                        return;
                    }

                    continue;
                }

                if (holdsNoBlock(args[index]) || isImmortalLiteral(args[index]))
                {
                    continue;
                }

                if (borrowedParam(root) >= 0)
                {
                    continue; // the caller's caller's: alive for all of this function
                }

                Chain chain;
                auto *read = placeReadOf(root);
                if (read)
                {
                    chain = chainOf(read);
                }
                else if (auto slotLoad = slotLoadOf(root))
                {
                    chain.roots.push_back({slotLoad.getReference(), Chain::Slot});
                }
                else if (isFresh(root))
                {
                    chain.roots.push_back({root, Chain::Owned});
                }
                else
                {
                    chain.roots.push_back({root, Chain::NotOwned});
                }

                // the root's own ends; and, for a read out of a place, whatever may destroy what the
                // place holds (a local or a made value is not destroyed by a call it is given)
                auto ends = rootEnds(chain);
                for (auto *drop : read ? llvm::ArrayRef<mlir::Operation *>(run.drops) : llvm::ArrayRef<mlir::Operation *>())
                {
                    if (drop != call && dropsChain(drop, chain, read))
                    {
                        ends.push_back(drop);
                    }
                }

                auto owner = ownerName(root);
                for (auto *end : ends)
                {
                    if (end == call)
                    {
                        continue;
                    }

                    for (auto *use : uses)
                    {
                        if (use != end && reachableAfter(end, use, call))
                        {
                            reportBorrowOutlives(use, end, name, owner);
                            return;
                        }
                    }
                }
            }
        });
    }

    bool OwnershipInferencePass::checkBoundedByBox(mlir::Operation *call, mlir::Value box, llvm::ArrayRef<mlir::Operation *> uses,
                           llvm::StringRef name)
    {
        llvm::SmallVector<mlir::Operation *> ends;
        for (auto *user : box.getUsers())
        {
            if (auto boundOp = mlir::dyn_cast<mlir_ts::CreateBoundFunctionOp>(user); boundOp && boundOp.getThisVal() == box)
            {
                llvm::SmallVector<mlir::Operation *> closureUses;
                auto aliased = false;
                if (followClosure(boundOp.getResult(), closureUses, ends, aliased))
                {
                    reportPlaceBorrowEscapes(call, name, "a closure that escapes"); // the box may go anywhere
                    return false;
                }

                continue;
            }

            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            if (!propertyRefOp)
            {
                continue;
            }

            for (auto *fieldUser : propertyRefOp->getUsers())
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                if (!storeOp || storeOp.getReference() != propertyRefOp.getResult() || holdsNoBlock(storeOp.getValue()))
                {
                    continue;
                }

                auto root = rootOf(storeOp.getValue());
                Chain chain;
                if (auto slotLoad = slotLoadOf(root))
                {
                    chain.roots.push_back({slotLoad.getReference(), Chain::Slot});
                }
                else if (borrowedParam(root) >= 0 || isImmortalLiteral(root))
                {
                    continue;
                }
                else if (isFresh(root))
                {
                    chain.roots.push_back({root, Chain::Owned});
                }
                else
                {
                    reportPlaceBorrowEscapes(call, name, "a value this function cannot bound");
                    return false;
                }

                auto rootEndsOf = rootEnds(chain);
                ends.append(rootEndsOf.begin(), rootEndsOf.end());
            }
        }

        for (auto *end : ends)
        {
            for (auto *use : uses)
            {
                if (end != call && use != end && reachableAfter(end, use, call))
                {
                    reportBorrowOutlives(use, end, name, "the generator's source");
                    return false;
                }
            }
        }

        return true;
    }

    mlir::Value OwnershipInferencePass::stateSlotOfField(mlir::Value fieldRef)
    {
        auto propertyRefOp = fieldRef.getDefiningOp<mlir_ts::PropertyRefOp>();
        auto stateLoad = propertyRefOp ? propertyRefOp->getOperand(0).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        if (!stateLoad || borrowingFieldsOf(propertyRefOp->getOperand(0).getType()).empty())
        {
            return mlir::Value();
        }

        // the step's parameter: its slot, given the state once and never assigned
        auto slot = stateLoad.getReference();
        auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>();
        auto argument = varOp && varOp.getInitializer() ? mlir::dyn_cast<mlir::BlockArgument>(varOp.getInitializer())
                                                        : mlir::BlockArgument();
        auto isParam = slot.getDefiningOp<mlir_ts::ParamOp>() ||
                       (argument && argument.getOwner()->isEntryBlock() && !varOp.getCaptured().value_or(false));
        if (!isParam || llvm::any_of(slot.getUsers(), [&](mlir::Operation *user) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                return storeOp && storeOp.getReference() == slot;
            }))
        {
            return mlir::Value();
        }

        return slot;
    }

    mlir::Value OwnershipInferencePass::borrowedStateSlotOf(mlir::Value value)
    {
        // up the reads to the field of the state that borrows: `.this` of the box, a cell of the box, or a
        // field of the state given only what they hold
        auto loadOp = rootOf(value).getDefiningOp<mlir_ts::LoadOp>();
        for (auto depth = 0; loadOp && depth < 4; ++depth)
        {
            auto ref = loadOp.getReference();
            if (isBorrowingCell(ref) || isBorrowingBoxField(ref) || isBorrowingField(ref))
            {
                // the state the field is of: the box's field of it, or the field itself
                mlir::Value fieldRef = ref;
                for (auto climb = 0; climb < 3; ++climb)
                {
                    if (auto slot = stateSlotOfField(fieldRef))
                    {
                        return slot;
                    }

                    auto refOp = fieldRef.getDefiningOp<mlir_ts::PropertyRefOp>();
                    auto objectLoad = refOp ? refOp->getOperand(0).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
                    auto cellLoad = !refOp ? fieldRef.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
                    if (objectLoad)
                    {
                        fieldRef = objectLoad.getReference();
                    }
                    else if (cellLoad)
                    {
                        fieldRef = cellLoad.getReference();
                    }
                    else
                    {
                        break;
                    }
                }

                return mlir::Value();
            }

            auto refOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
            loadOp = refOp ? refOp->getOperand(0).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        }

        return mlir::Value();
    }

    mlir::Operation *OwnershipInferencePass::boundedUses(mlir::Value result, llvm::SmallVectorImpl<mlir::Operation *> &uses,
                                                         llvm::function_ref<bool(mlir_ts::StoreOp)> storedIn)
    {
        llvm::SmallVector<mlir::Value> values{result};
        llvm::SmallPtrSet<mlir::Value, 8> seen;
        mlir::Operation *kept = nullptr;
        while (!values.empty() && !kept)
        {
            auto value = values.pop_back_val();
            if (!seen.insert(value).second)
            {
                continue;
            }

            // a number read out of the result (`v.length` of an object that reads its argument, TSLANG 2476) is
            // a copy: it borrows nothing, wherever it goes
            if (auto type = value.getType();
                type.isIntOrIndexOrFloat() || mlir::isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::CharType>(type))
            {
                continue;
            }

            forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
                if (kept || mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::DebugVariableOp>(user))
                {
                    return;
                }

                mlir::Value slot;
                if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
                {
                    slot = varOp.getResult();
                }
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == used)
                {
                    slot = storeOp.getReference();
                }

                if (slot)
                {
                    auto slotVar = slot.getDefiningOp<mlir_ts::VariableOp>();
                    if (!slotVar || slotVar.getCaptured().value_or(false))
                    {
                        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storedIn && storedIn(storeOp))
                        {
                            uses.push_back(user);
                            return;
                        }

                        kept = user;
                        return;
                    }

                    for (auto *slotUser : slot.getUsers())
                    {
                        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser))
                        {
                            values.push_back(loadOp.getResult());
                        }
                    }

                    return;
                }

                // returned by a function that says so (`@borrows`): its callers hold the result to
                // the same bound, and the signature pass checked the arguments are its own
                if (mlir::isa<mlir_ts::ReturnInternalOp>(user) && getFunction()->hasAttr(OWN_DECLARED_BORROWS_ATTR_NAME))
                {
                    return;
                }

                uses.push_back(user);
                if (isCall(user))
                {
                    if (isKeptArgument(user, used))
                    {
                        // given to a generator that says `@keeps` (`s.values().take(2)`): its state
                        // owns the result, so is bounded by the same arguments - its uses are this
                        // result's (spec 38)
                        if (user->getNumResults() == 1 && ownsKeptState(user->getResult(0).getType()))
                        {
                            values.push_back(user->getResult(0));
                            return;
                        }

                        kept = user;
                    }

                    return;
                }

                // `it.next()`: the field read, the bound function, its `this`
                if (mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::LoadOp, mlir_ts::GetThisOp, mlir_ts::GetMethodOp>(user))
                {
                    for (auto partResult : user->getResults())
                    {
                        values.push_back(partResult);
                    }

                    return;
                }

                if (!isBorrow(user, used))
                {
                    kept = user;
                }
            });
        }

        return kept;
    }

    void OwnershipInferencePass::classifyStateBoxes()
    {
        getFunction().walk([&](mlir_ts::VariableOp boxOp) {
            auto box = boxOp.getResult();
            if (!boxOp->hasAttr(CAPTURE_BOX_ATTR_NAME) || closureOfBox(box))
            {
                return;
            }

            // an object literal's box that borrows (classifyLiteralCaptures): no state's
            if (llvm::any_of(run.literalBoxes, [&](auto &literalBox) { return literalBox->box == box; }))
            {
                return;
            }

            auto closure = std::make_shared<Closure>();
            closure->box = box;
            llvm::SmallVector<mlir::Operation *> boxRetains;
            for (auto *user : box.getUsers())
            {
                if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user))
                {
                    for (auto *fieldUser : propertyRefOp->getUsers())
                    {
                        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
                        {
                            return;
                        }

                        closure->fills.push_back({propertyRefOp.getPosition(), storeOp});
                        closure->hasCells = closure->hasCells || mlir::isa<mlir_ts::RefType>(storeOp.getValue().getType());
                    }

                    continue;
                }

                if (mlir::isa<mlir_ts::RetainCellOp>(user))
                {
                    boxRetains.push_back(user);
                    continue;
                }

                if (!closure->escape && isStoreIntoState(user, box))
                {
                    closure->escape = user;
                    continue;
                }

                return;
            }

            if (!closure->escape)
            {
                return;
            }

            auto stateRef = mlir::cast<mlir_ts::StoreOp>(closure->escape).getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
            auto stateType = mlir::cast<mlir_ts::RefType>(stateRef->getOperand(0).getType()).getElementType();
            auto borrowing = borrowingFieldsOf(stateType);
            closure->borrowsValues = !borrowing.empty() && borrowing.front() == stateRef.getPosition();
            // `.map`'s maker copies what its parameter box holds into the generator's box: a borrow
            if (closure->borrowsValues)
            {
                for (auto &fill : closure->fills)
                {
                    if (!mlir::isa<mlir_ts::RefType>(fill.second.getValue().getType()))
                    {
                        setAttrTracked(fill.second, OWN_CAPTURE_BORROW_ATTR_NAME);
                    }
                }
            }

            for (auto &fill : closure->fills)
            {
                // a parameter this function does not own, in a box that does not borrow: the box
                // cannot take rc's reference for it, the caller's still holds it; left to the
                // second-reference error, which says the callers would have to give it up
                auto param = borrowedParam(fill.second.getValue());
                if (!closure->borrowsValues && param >= 0 && !llvm::is_contained(ownedParams(getFunction()), param))
                {
                    continue;
                }

                if (auto *retain = retainBefore(fill.second.getValue(), fill.second))
                {
                    closure->retains.push_back(retain);
                    run.captureRetains.insert(retain);
                }
            }

            for (auto *retain : boxRetains)
            {
                closure->retains.push_back(retain);
                run.captureRetains.insert(retain);
            }

            run.stateBoxes[box] = closure.get();
            run.closures.push_back(std::move(closure));
        });
    }

    bool OwnershipInferencePass::isStoreIntoState(mlir::Operation *user, mlir::Value box)
    {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
        auto propertyRefOp = storeOp && storeOp.getValue() == box
                                 ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                 : mlir_ts::PropertyRefOp();
        auto stateOp = propertyRefOp ? propertyRefOp->getOperand(0).getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!stateOp || !isConstantRecordLocal(stateOp))
        {
            return false;
        }

        auto reads = 0;
        for (auto *stateUser : stateOp->getUsers())
        {
            auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(stateUser);
            if (!loadOp)
            {
                continue;
            }

            ++reads;
            for (auto *readUser : loadOp->getUsers())
            {
                // rc's retain of the initial state, for fields that own (holdsConstantsOrMoves)
                if (mlir::isa<mlir_ts::RetainOp>(readUser))
                {
                    continue;
                }

                auto fillOp = mlir::dyn_cast<mlir_ts::StoreOp>(readUser);
                if (!fillOp || fillOp.getValue() != loadOp.getResult() || !fillOp.getReference().getDefiningOp<mlir_ts::NewOp>())
                {
                    return false;
                }
            }
        }

        return reads > 0;
    }

    mlir::Operation *OwnershipInferencePass::retainBefore(mlir::Value value, mlir::Operation *store)
    {
        // rc's retain of an earlier read of the same place (twinReadAfter)
        if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
        {
            for (auto *user : loadOp.getReference().getUsers())
            {
                auto earlier = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                auto *retain = earlier ? soleUser(earlier.getResult()) : nullptr;
                if (retain && mlir::isa<mlir_ts::RetainOp>(retain) && !run.captureRetains.contains(retain) &&
                    !fn.holdRetains.contains(retain) &&
                    twinReadAfter(retain, earlier.getResult()) == value && retain->getBlock() == store->getBlock() &&
                    retain->isBeforeInBlock(store))
                {
                    return retain;
                }
            }
        }

        mlir::Operation *found = nullptr;
        for (auto *user : value.getUsers())
        {
            if (!mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainCellOp>(user) || user->getBlock() != store->getBlock() ||
                !user->isBeforeInBlock(store) || run.captureRetains.contains(user) || fn.holdRetains.contains(user))
            {
                continue;
            }

            if (!found || found->isBeforeInBlock(user))
            {
                found = user;
            }
        }

        return found;
    }

    mlir::Operation *OwnershipInferencePass::followClosure(mlir::Value closure, llvm::SmallVectorImpl<mlir::Operation *> &uses,
                                   llvm::SmallVectorImpl<mlir::Operation *> &ends, bool &aliased)
    {
        llvm::SmallVector<mlir::Value> values{closure};
        llvm::SmallPtrSet<mlir::Value, 8> seen;
        mlir::Operation *escape = nullptr;
        auto followSlot = [&](mlir::Value slot) {
            for (auto *slotUser : slot.getUsers())
            {
                if (mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::DebugVariableOp>(slotUser))
                {
                    continue;
                }

                if (mlir::isa<mlir_ts::ReleaseSlotOp>(slotUser))
                {
                    ends.push_back(slotUser);
                }
                else if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser))
                {
                    values.push_back(loadOp.getResult());
                }
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(slotUser); !storeOp || storeOp.getReference() != slot)
                {
                    escape = escape ? escape : slotUser;
                }
            }
        };
        // the closure's field of an unboxed record: the record's reads, and that field's
        llvm::SmallVector<std::pair<mlir::Value, int64_t>> records;
        auto followUnboxedRecord = [&](mlir_ts::VariableOp recordOp, int64_t position) {
            for (auto *recordUser : recordOp->getUsers())
            {
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(recordUser))
                {
                    records.push_back({loadOp.getResult(), position});
                    values.push_back(loadOp.getResult());
                }
                else if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(recordUser))
                {
                    // its fields, filled and read in place
                    for (auto *fieldUser : propertyRefOp->getUsers())
                    {
                        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(fieldUser);
                            loadOp && propertyRefOp.getPosition() != position)
                        {
                            continue;
                        }

                        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(fieldUser))
                        {
                            values.push_back(loadOp.getResult());
                        }
                        else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                                 !storeOp || storeOp.getReference() != propertyRefOp.getResult())
                        {
                            escape = escape ? escape : fieldUser;
                        }
                    }
                }
                else if (!mlir::isa<mlir_ts::DebugVariableOp>(recordUser))
                {
                    escape = escape ? escape : recordUser;
                }
            }
        };

        while (!values.empty() && !escape)
        {
            auto value = values.pop_back_val();
            if (!seen.insert(value).second)
            {
                continue;
            }

            forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
                if (escape || mlir::isa<mlir_ts::RetainOp, mlir_ts::DebugVariableOp>(user))
                {
                    return;
                }

                if (mlir::isa<mlir_ts::ReleaseOp>(user))
                {
                    ends.push_back(user);
                    return;
                }

                // kept for good (a keeper's): the box, its cells and its copies are immortal from
                // here, so the frame's releases of them free nothing, and whatever is done with the
                // immortal value - pushed, stored, run later - outlives nothing it relies on
                if (mlir::isa<mlir_ts::MakeImmortalOp>(user))
                {
                    uses.push_back(user);
                    return;
                }

                if (isCall(user))
                {
                    if (isKeptArgument(user, used))
                    {
                        escape = user;
                    }
                    else
                    {
                        uses.push_back(user);
                    }

                    return;
                }

                // the function and the box a call through the closure is made with
                if (mlir::isa<mlir_ts::GetThisOp, mlir_ts::GetMethodOp>(user))
                {
                    for (auto *partUser : user->getResult(0).getUsers())
                    {
                        if (isCall(partUser) && !isKeptArgument(partUser, user->getResult(0)))
                        {
                            uses.push_back(partUser);
                        }
                        else
                        {
                            escape = escape ? escape : partUser;
                        }
                    }

                    return;
                }

                mlir::Value slot;
                if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
                {
                    slot = varOp.getResult();
                }
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == used)
                {
                    slot = storeOp.getReference();
                }

                // a local, owning or not (`let f: () => number;` owns nothing): its reads are the
                // closure; a function's result slot is a local too, and its read is returned
                auto slotVar = slot ? slot.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                if (slotVar && !slotVar.getCaptured().value_or(false))
                {
                    aliased = aliased || !isOwningVariable(slotVar);
                    followSlot(slot);
                    return;
                }

                // a field of an unboxed record (spec 36), which owns nothing: `apply({ w: (x) => x + d.n })`
                // - whatever the record is given to, and whatever is read out of it, may run the closure
                if (auto fieldOp = slot ? slot.getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp())
                {
                    auto recordOp = fieldOp.getObjectRef().getDefiningOp<mlir_ts::VariableOp>();
                    if (recordOp && !recordOp.getCaptured().value_or(false) && !unboxedRecordFields(recordOp).empty())
                    {
                        followUnboxedRecord(recordOp, fieldOp.getPosition());
                        return;
                    }
                }

                // captured by another closure that does not escape (`const cap = (t) => { ring(t); }` of a local
                // closure `ring`, golden_line_cab's cabLimb): what may run it is what may run that closure
                if (auto fieldOp = slot ? slot.getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
                    fieldOp && followClosureDepth < 8)
                {
                    if (auto outer = closureOfBox(fieldOp.getObjectRef()))
                    {
                        llvm::SmallVector<mlir::Operation *> outerUses;
                        llvm::SmallVector<mlir::Operation *> outerEnds;
                        auto outerAliased = false;
                        ++followClosureDepth;
                        auto *outerEscape = followClosure(outer.getResult(), outerUses, outerEnds, outerAliased);
                        --followClosureDepth;
                        if (!outerEscape && !outerAliased)
                        {
                            uses.append(outerUses.begin(), outerUses.end());
                            return;
                        }
                    }
                }

                // ...and a record read out of one: the closure's field read, not the others
                if (auto extractOp = mlir::dyn_cast<mlir_ts::ExtractPropertyOp>(user))
                {
                    auto record = llvm::find_if(records, [&](auto &entry) { return entry.first == used; });
                    if (record != records.end())
                    {
                        auto position = extractOp.getPosition();
                        if (position.size() == 1 && position.front() == record->second)
                        {
                            values.push_back(extractOp.getResult());
                        }

                        return;
                    }
                }

                escape = user;
            });
        }

        return escape;
    }

    bool OwnershipInferencePass::isNonEscapingClosureValue(mlir::Value value)
    {
        auto *def = rootOf(value).getDefiningOp();
        auto found = def && mlir::isa<mlir_ts::CreateBoundFunctionOp>(def) ? run.closureOf.find(def) : run.closureOf.end();
        return found != run.closureOf.end() && found->second && !found->second->escape;
    }

    bool OwnershipInferencePass::holdsCaptures(mlir::Value value)
    {
        if (mlir::isa<mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(value.getType()))
        {
            return true;
        }

        auto root = rootOf(value);
        if (auto varOp = root.getDefiningOp<mlir_ts::VariableOp>())
        {
            return varOp->hasAttr(CAPTURE_BOX_ATTR_NAME);
        }

        // a closure's `this` is its box, a reference; a bound method's is the object
        auto getThisOp = root.getDefiningOp<mlir_ts::GetThisOp>();
        return getThisOp && mlir::isa<mlir_ts::RefType>(getThisOp.getType());
    }

    void OwnershipInferencePass::decideClosures(llvm::SetVector<mlir::Operation *> &toErase)
    {
        checkGeneratorBorrowers();

        for (auto &box : run.literalBoxes)
        {
            toErase.insert(box->retains.begin(), box->retains.end());

            // the cells a literal borrows (spec 69): nothing that uses it after one is given back
            auto ok = true;
            for (auto &fill : box->fills)
            {
                auto cell = fill.second.getValue();
                auto name = varName(cell.getDefiningOp<mlir_ts::VariableOp>());
                for (auto *end : cell.getUsers())
                {
                    if (!mlir::isa<mlir_ts::ReleaseCellOp>(end) && !movesCellAway(end))
                    {
                        continue;
                    }

                    for (auto *use : box->uses)
                    {
                        if (ok && reachableAfter(end, use, box->box.getDefiningOp()))
                        {
                            reportClosureOutlives(use, end, "the object literal", name);
                            ok = false;
                        }
                    }
                }
            }
        }

        for (auto &closure : run.closures)
        {
            if (!closure->op)
            {
                decideEscaping(*closure, toErase); // a generator's box
                continue;
            }

            auto *boundOp = closure->op.getOperation();
            auto name = ownerName(closure->op.getResult());
            auto ok = true;
            // Held by a local that owns nothing: rc's birth reference reads to the move logic as the
            // store's, which would leave the box with no owner. The closure keeps its releases, and
            // nothing may run it after them.
            auto keepAliasedReleases = [&]() {
                for (auto *end : closure->ends)
                {
                    if (!mlir::isa<mlir_ts::ReleaseOp>(end))
                    {
                        continue;
                    }

                    toErase.remove(end);
                    for (auto *use : closure->uses)
                    {
                        if (ok && reachableAfter(end, use, boundOp))
                        {
                            reportClosureOutlives(use, end, name, name);
                            ok = false;
                        }
                    }
                }
            };

            // what a closure that escapes took a copy of is the closure's: nothing uses it after
            if (closure->escape && !checkEscapingCopies(*closure))
            {
                continue;
            }

            if (!closure->hasCells && !closure->borrowsCopies)
            {
                keepAliasedReleases();
                continue;
            }

            if (closure->escape)
            {
                decideEscaping(*closure, toErase);
                continue;
            }

            for (auto &fill : closure->fills)
            {
                auto value = fill.second.getValue();
                llvm::SmallVector<mlir::Operation *> ends;
                llvm::StringRef captured = "this value";
                // a `for (let ...)` variable own leaves the loop's one, which a closure made in the loop passes on to a
                // closure that leaves it (OWN_PASSES_ON_CAPTURES_ATTR_NAME): every such closure would see the last
                // value - refused, as one capturing it directly is
                if (auto cellVarOp = isCellVariable(value) ? value.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                    cellVarOp && cellVarOp->hasAttr(OWN_LOOP_SHARED_BINDING_ATTR_NAME) && takerLoops(fill.second, cellVarOp))
                {
                    auto passedOn = boundOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_PASSES_ON_CAPTURES_ATTR_NAME);
                    if (passedOn && llvm::is_contained(passedOn.asArrayRef(), static_cast<int32_t>(fill.first)))
                    {
                        reportMovedInLoop(fill.second, varName(cellVarOp));
                        ok = false;
                        break;
                    }
                }

                if (mlir::isa<mlir_ts::RefType>(value.getType()))
                {
                    if (isCellVariable(value))
                    {
                        captured = varName(value.getDefiningOp<mlir_ts::VariableOp>());
                        for (auto *user : value.getUsers())
                        {
                            if (mlir::isa<mlir_ts::ReleaseCellOp>(user) || movesCellAway(user))
                            {
                                ends.push_back(user);
                            }
                        }
                    }
                    else if (fillsGeneratorField(fill.first, fill.second))
                    {
                        continue;
                    }
                    else if (!isLoadedCell(value))
                    {
                        // a local of this frame, or storage a parameter refers to (`this` of a @value
                        // constructor, the slot its `new` made), that holds no block - its fields are
                        // numbers: the closure, which does not escape, reads storage that lives as
                        // long as this call, and nothing in it can be freed
                        auto elementType = mlir::cast<mlir_ts::RefType>(value.getType()).getElementType();
                        auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
                        auto frameStorage = value.getDefiningOp<mlir_ts::VariableOp>() ||
                                            (argument && argument.getOwner()->isEntryBlock() &&
                                             mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()));
                        if (frameStorage && !ownsHeap(value.getLoc(), elementType))
                        {
                            continue;
                        }

                        reportCaptureNotOwned(fill.second, captured);
                        ok = false;
                        continue;
                    }
                }
                else
                {
                    auto root = rootOf(value);
                    captured = ownerName(root);
                    Chain chain;
                    // a parameter the function owns (kept: given to a call or a place that keeps it) is its slot's, as
                    // an owning local's: the move ends it, and the closure must not run after (`const f = () =>
                    // p.x; g(p); f()` of a `g` that keeps `p` read the node `g` freed, mm_fuzz --classes 775138)
                    auto rootLoad = root.getDefiningOp<mlir_ts::LoadOp>();
                    auto readsSlotItself = rootLoad && rootLoad.getReference().getDefiningOp<mlir_ts::VariableOp>();
                    auto paramIndex = mlir::isa<mlir::BlockArgument>(root) || readsSlotItself ? borrowedParam(root) : -1;
                    auto paramSlot = paramIndex >= 0 && llvm::is_contained(ownedParams(getFunction()), paramIndex)
                                         ? parameterSlot(paramIndex)
                                         : mlir_ts::VariableOp();
                    if (paramSlot)
                    {
                        chain.roots.push_back({paramSlot.getResult(), Chain::Slot});
                        captured = varName(paramSlot);
                    }
                    else if (holdsNoBlock(value) || placeReadOf(root) || borrowedParam(root) >= 0 ||
                        (isHandle(root) && !hasFact(fill.second, OWN_CAPTURE_BORROW_ATTR_NAME)))
                    {
                        // nothing to own, a read the read's check bounds, a parameter, or a handle,
                        // whose copy in the box is counted (spec 23.2) - unless the box borrows it
                    }
                    else if (auto slotLoad = slotLoadOf(root))
                    {
                        chain.roots.push_back({slotLoad.getReference(), Chain::Slot});
                    }
                    else if (isFresh(root))
                    {
                        chain.roots.push_back({root, Chain::Owned});
                    }
                    else
                    {
                        reportCaptureNotOwned(fill.second, captured);
                        ok = false;
                        continue;
                    }

                    ends = rootEnds(chain);
                }

                // --own-fallback=count: the value read for the box is held with a count of its own until it is read again
                // or the function returns (holdReadUntilExit), so what the closure borrows outlives the release; where
                // it cannot be held (a function with a `try`, a value a loop carries on), the error
                // stays (USER RULING 2026-12-09: what own refuses, the flag leaves to counting)
                auto held = false;
                for (auto *end : ends)
                {
                    if (held || run.captureRetains.contains(end) || run.captureStores.count(end))
                    {
                        continue; // a box's own copy, this one's or another borrowing closure's
                    }

                    for (auto *use : closure->uses)
                    {
                        if (ok && !held && reachableAfter(end, use, boundOp))
                        {
                            auto *read = mlir::isa<mlir_ts::RefType>(value.getType()) ? nullptr : value.getDefiningOp();
                            if (countsFallback && !dryRun && read &&
                                holdReadUntilExit(read, /*warn=*/true))
                            {
                                // (rc's retain of a slot's read for the box's copy, which a counted value keeps, has no
                                // release under own, whose box only borrows: the hidden local's count is the one that holds
                                // it. A fresh value's is its move into the box, and stays)
                                auto unit = countedUnitOf(value);
                                llvm::erase_if(closure->retains, [&](mlir::Operation *retain) {
                                    if (!mlir::isa<mlir_ts::LoadOp>(read) || countedUnitOfOp(retain) != unit)
                                    {
                                        return false;
                                    }

                                    run.captureRetains.erase(retain);
                                    toErase.remove(retain);
                                    retain->erase();
                                    return true;
                                });
                                held = true;
                                continue;
                            }

                            reportClosureOutlives(use, end, name, captured);
                            ok = false;
                        }
                    }
                }
            }

            if (closure->aliased)
            {
                keepAliasedReleases();
            }

            // a call through the box, after the closure value that owns the box is given back
            for (auto *end : closure->ends)
            {
                for (auto *use : closure->boxUses)
                {
                    if (ok && reachableAfter(end, use, boundOp))
                    {
                        reportClosureOutlives(use, end, name, name);
                        ok = false;
                    }
                }
            }

            toErase.insert(closure->retains.begin(), closure->retains.end());
        }
    }

    bool OwnershipInferencePass::movesCellAway(mlir::Operation *op)
    {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
        auto propertyRefOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        if (!propertyRefOp || !mlir::isa<mlir_ts::RefType>(storeOp.getValue().getType()))
        {
            return false;
        }

        if (run.stateBoxes.count(propertyRefOp.getObjectRef()))
        {
            return true;
        }

        auto boundOp = closureOfBox(propertyRefOp.getObjectRef());
        auto found = boundOp ? run.closureOf.find(boundOp.getOperation()) : run.closureOf.end();
        if (found == run.closureOf.end() || !found->second->escape)
        {
            return false;
        }

        // (--own-fallback=count: a cell the escaping closure shares with its function is counted there, decideEscaping,
        // and stays the function's too)
        return !escapingCellCounted(*found->second, storeOp.getValue(), op);
    }

    // decideEscaping counts this cell (--own-fallback=count): it is captured from an enclosing function, taken in a loop,
    // or used after the escaping closure took it, other than by a release that follows the capture on every path
    bool OwnershipInferencePass::escapingCellCounted(Closure &closure, mlir::Value cell, mlir::Operation *move)
    {
        if (!countsFallback)
        {
            return false;
        }

        if (isLoadedCell(cell))
        {
            return true;
        }

        auto varOp = isCellVariable(cell) ? cell.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!varOp || varOp->hasAttr(OWN_LOOP_SHARED_BINDING_ATTR_NAME))
        {
            return false;
        }

        if (takerLoops(move, varOp))
        {
            return true;
        }

        auto usedAfter = llvm::any_of(cell.getUsers(), [&](mlir::Operation *user) {
            if (user == move || llvm::is_contained(closure.retains, user) || !reachableAfter(move, user, varOp))
            {
                return false;
            }

            return !mlir::isa<mlir_ts::ReleaseCellOp>(user) || !dominance->properlyDominates(move, user);
        });
        if (usedAfter)
        {
            return true;
        }

        // ...or a closure that does not escape and borrows it runs after (`const inc = () => ++m; keep(() => m); inc()`)
        return llvm::any_of(run.closures, [&](auto &other) {
            if (other.get() == &closure || other->escape ||
                llvm::none_of(other->fills, [&](auto &fill) { return fill.second.getValue() == cell; }))
            {
                return false;
            }

            return llvm::any_of(other->uses, [&](mlir::Operation *use) { return reachableAfter(move, use, varOp); }) ||
                   llvm::any_of(other->boxUses, [&](mlir::Operation *use) { return reachableAfter(move, use, varOp); });
        });
    }

    // The box field a store fills holds the address of a generator's variable (`<variable>.gen`,
    // GENERATOR_FIELD_CAPTURE_SUFFIX): the box borrows it, whether the closure escapes into the generator or
    // not (checkGeneratorBorrowers keeps it there).
    static bool fillsGeneratorField(int64_t index, mlir_ts::StoreOp fill)
    {
        auto field = fill.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
        auto boxType = field ? mlir::dyn_cast<mlir_ts::RefType>(field.getObjectRef().getType()) : mlir_ts::RefType();
        auto tupleType = boxType ? mlir::dyn_cast<mlir_ts::TupleType>(boxType.getElementType()) : mlir_ts::TupleType();
        return tupleType && index >= 0 && static_cast<size_t>(index) < tupleType.getFields().size() &&
               MLIRTypeHelper::isGeneratorFieldCapture(tupleType.getFields()[index].id, fill.getValue().getType());
    }

    // Does a value of this type borrow a generator's variable: a closure whose box holds one's address, or an
    // object (an object literal with methods, a generator's state) whose `.captured` box does?
    static bool borrowsGeneratorField(mlir::Type type)
    {
        auto boxBorrows = [](mlir::Type boxType) {
            auto refType = mlir::dyn_cast_or_null<mlir_ts::RefType>(boxType);
            auto tupleType = refType ? mlir::dyn_cast<mlir_ts::TupleType>(refType.getElementType()) : mlir_ts::TupleType();
            return tupleType && llvm::any_of(tupleType.getFields(), [](const mlir_ts::FieldInfo &field) {
                return MLIRTypeHelper::isGeneratorFieldCapture(field.id, field.type);
            });
        };

        if (auto boundType = mlir::dyn_cast_or_null<mlir_ts::BoundFunctionType>(type))
        {
            return boundType.getNumInputs() > 0 && boxBorrows(boundType.getInput(0));
        }

        if (auto objectType = mlir::dyn_cast_or_null<mlir_ts::ObjectType>(type))
        {
            type = objectType.getStorageType();
        }

        llvm::ArrayRef<mlir_ts::FieldInfo> fields;
        if (auto storageType = mlir::dyn_cast_or_null<mlir_ts::ObjectStorageType>(type))
        {
            fields = storageType.getFields();
        }
        else if (auto tupleType = mlir::dyn_cast_or_null<mlir_ts::TupleType>(type))
        {
            fields = tupleType.getFields();
        }

        return llvm::any_of(fields, [&](const mlir_ts::FieldInfo &field) {
            auto id = mlir::dyn_cast_or_null<mlir::StringAttr>(field.id);
            return id && id.getValue() == CAPTURED_NAME && boxBorrows(field.type);
        });
    }

    mlir::Operation *OwnershipInferencePass::leavesGenerator(mlir::Value value)
    {
        llvm::SmallVector<mlir::Value> values{value};
        llvm::SmallPtrSet<mlir::Value, 8> seen;
        mlir::Operation *leaves = nullptr;
        auto followSlot = [&](mlir::Value slot) {
            for (auto *slotUser : slot.getUsers())
            {
                if (mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp, mlir_ts::DebugVariableOp>(slotUser))
                {
                    continue;
                }

                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser))
                {
                    values.push_back(loadOp.getResult());
                }
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(slotUser); !storeOp || storeOp.getReference() != slot)
                {
                    leaves = leaves ? leaves : slotUser;
                }
            }
        };

        while (!values.empty() && !leaves)
        {
            auto used = values.pop_back_val();
            if (!seen.insert(used).second)
            {
                continue;
            }

            for (auto &use : used.getUses())
            {
                auto *user = use.getOwner();
                if (leaves)
                {
                    break;
                }

                if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::DebugVariableOp>(user))
                {
                    continue;
                }

                // seen as another type, the same value
                if (mlir::isa<mlir_ts::CastOp>(user))
                {
                    values.push_back(user->getResult(0));
                    continue;
                }

                // called, or given to a call that does not keep it
                if (isCall(user))
                {
                    if (!isCalleeOperand(use) && isKeptArgument(user, used))
                    {
                        leaves = user;
                    }

                    continue;
                }

                // the function and the box of a call through a closure; a member of an object read or called
                if (mlir::isa<mlir_ts::GetThisOp, mlir_ts::GetMethodOp, mlir_ts::ThisSymbolRefOp, mlir_ts::PropertyRefOp,
                              mlir_ts::ExtractPropertyOp>(user))
                {
                    for (auto *partUser : user->getResult(0).getUsers())
                    {
                        if (mlir::isa<mlir_ts::GetThisOp, mlir_ts::GetMethodOp, mlir_ts::LoadOp>(partUser))
                        {
                            // (what is read out of it is a value of its own: a closure among it is checked as one)
                            for (auto *callUser : partUser->getResult(0).getUsers())
                            {
                                if (isCall(callUser) && isKeptArgument(callUser, partUser->getResult(0)) &&
                                    borrowsGeneratorField(partUser->getResult(0).getType()))
                                {
                                    leaves = leaves ? leaves : callUser;
                                }
                            }

                            continue;
                        }

                        if (isCall(partUser) && isKeptArgument(partUser, user->getResult(0)))
                        {
                            leaves = leaves ? leaves : partUser;
                        }
                    }

                    continue;
                }

                // the block an object is built in (`ts.New`), written and read as storage
                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == used)
                {
                    continue;
                }

                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user); loadOp && loadOp.getReference() == used)
                {
                    continue;
                }

                // returned as what it is: the caller sees a value of this type, and is checked for it. (A generator's
                // next() returns a { value, done } made of what it yields, which is no such return.)
                if (mlir::isa<mlir_ts::ReturnValOp, mlir_ts::ReturnInternalOp>(user) && borrowsGeneratorField(used.getType()))
                {
                    continue;
                }

                mlir::Value slot;
                if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
                {
                    slot = varOp.getResult();
                }
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == used)
                {
                    slot = storeOp.getReference();
                }

                // a local of this turn: its reads are the value
                auto slotVar = slot ? slot.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                if (slotVar && !slotVar.getCaptured().value_or(false))
                {
                    followSlot(slot);
                    continue;
                }

                // the block of the object it is a part of: the object is the value from there
                if (slot && slot.getDefiningOp<mlir_ts::NewOp>())
                {
                    values.push_back(slot);
                    continue;
                }

                // a variable of the generator: it goes when the generator does
                if (auto fieldOp = slot ? slot.getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
                    fieldOp && isRunningGeneratorStateField(fieldOp))
                {
                    continue;
                }

                leaves = user;
            }
        }

        return leaves;
    }

    void OwnershipInferencePass::checkGeneratorBorrowers()
    {
        llvm::SmallVector<mlir::Operation *> made;
        getOperation()->walk([&](mlir::Operation *op) {
            // (a cast is the value it casts; what is read out of the generator's variable is the value again)
            if (!mlir::isa<mlir_ts::CastOp>(op) &&
                llvm::any_of(op->getResultTypes(), [](mlir::Type type) { return borrowsGeneratorField(type); }))
            {
                made.push_back(op);
            }
        });

        for (auto *op : made)
        {
            for (auto result : op->getResults())
            {
                if (!borrowsGeneratorField(result.getType()))
                {
                    continue;
                }

                if (auto *leaves = leavesGenerator(result))
                {
                    reportLeavesGenerator(op, leaves);
                    return;
                }
            }
        }
    }

    void OwnershipInferencePass::decideEscaping(Closure &closure, llvm::SetVector<mlir::Operation *> &toErase)
    {
        auto ok = true;
        // --own-fallback=count: a cell the closure cannot take over is counted as rc counts it - the box keeps rc's
        // retain of the cell (an extra owner its release gives back), the frame keeps its releases, and the cell's last
        // owner gives back what it holds (own fallback closures design, PR 2)
        llvm::SmallVector<mlir::Operation *> countedCellRetains;
        auto countCell = [&](mlir::Value cell, mlir::Operation *move) {
            auto cellVarOp = cell.getDefiningOp<mlir_ts::VariableOp>();
            if (!countsFallback || (cellVarOp && cellVarOp->hasAttr(OWN_LOOP_SHARED_BINDING_ATTR_NAME)))
            {
                return false;
            }

            for (auto *retain : closure.retains)
            {
                if (mlir::isa<mlir_ts::RetainCellOp>(retain) && retain->getOperand(0) == cell)
                {
                    countedCellRetains.push_back(retain);
                }
            }

            if (!dryRun)
            {
                mlir::emitWarning(move->getLoc()) << TSLANG_CODE(20774) << "-mm=own counts this object here (--own-fallback=count): the cell of a "
                                                  "variable a closure that escapes shares with the function that declared it";
            }

            return true;
        };
        for (auto &fill : closure.fills)
        {
            auto value = fill.second.getValue();
            mlir::Operation *move = fill.second;
            if (!mlir::isa<mlir_ts::RefType>(value.getType()))
            {
                continue;
            }

            if (fillsGeneratorField(fill.first, fill.second))
            {
                continue;
            }

            if (isLoadedCell(value))
            {
                // a generator's argument's cell that the closure assigns: the cell borrows the caller's value, which the
                // assignment would free - counted as this function's own cell or not (#1358)
                auto assigned = closure.op ? closure.op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_ASSIGNS_CAPTURES_ATTR_NAME)
                                           : mlir::DenseI32ArrayAttr();
                if (isBorrowingCell(value) && assigned && llvm::is_contained(assigned.asArrayRef(), static_cast<int32_t>(fill.first)) &&
                    ownsHeap(move->getLoc(), mlir::cast<mlir_ts::RefType>(value.getType()).getElementType()))
                {
                    reportCapturedParamAssigned(closure.op, borrowedCellName(value, "this value"));
                    ok = false;
                    continue;
                }

                if (countCell(value, move))
                {
                    continue;
                }

                reportEscapingCellNotOwned(move, closure.escape, "it is captured from an enclosing function");
                ok = false;
                continue;
            }

            auto varOp = isCellVariable(value) ? value.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!varOp)
            {
                reportCaptureNotOwned(move, "this value");
                ok = false;
                continue;
            }

            auto name = varName(varOp);
            auto elementType = mlir::cast<mlir_ts::RefType>(value.getType()).getElementType();
            // the cell of a parameter this function keeps: its callers gave the value up, so it moves
            // in like an owning local's (a `@keeps` generator's state, spec 38)
            auto init = varOp.getInitializer();
            auto argument = init ? mlir::dyn_cast<mlir::BlockArgument>(init) : mlir::BlockArgument();
            auto keptParam = argument && argument.getOwner()->isEntryBlock() &&
                             argument.getOwner()->getParentOp() == getFunction().getOperation() &&
                             llvm::is_contained(ownedParams(getFunction()), static_cast<int32_t>(argument.getArgNumber()));
            // a handle's cell holds a count of its own, whoever's the value was (spec 23.2)
            if (!isOwningVariable(varOp) && !keptParam && !closure.borrowsValues && ownsHeap(varOp.getLoc(), elementType) &&
                !MLIRTypeHelper::isSharedHandleType(elementType))
            {
                reportEscapingCellNotOwned(move, closure.escape, "its value is the caller's");
                ok = false;
                continue;
            }

            if (escapingCellCounted(closure, value, move) && countCell(value, move))
            {
                continue;
            }

            if (takerLoops(move, varOp))
            {
                reportMovedInLoop(move, name);
                ok = false;
                continue;
            }

            llvm::SmallVector<mlir::Operation *> moved;
            auto counted = false;
            for (auto *user : value.getUsers())
            {
                if (user == move || llvm::is_contained(closure.retains, user) || !reachableAfter(move, user, varOp))
                {
                    continue;
                }

                if (!mlir::isa<mlir_ts::ReleaseCellOp>(user))
                {
                    if (countCell(value, move))
                    {
                        counted = true;
                        break;
                    }

                    reportUsedAfterEscapingCapture(user, move, name);
                    ok = false;
                    break;
                }

                if (!dominance->properlyDominates(move, user))
                {
                    if (countCell(value, move))
                    {
                        counted = true;
                        break;
                    }

                    reportMovedOnSomePaths(move, user, name);
                    ok = false;
                    break;
                }

                moved.push_back(user);
            }

            if (!counted)
            {
                toErase.insert(moved.begin(), moved.end());
            }
        }

        // A call through the box itself after the closure was given away or given back. followClosure
        // stops at the escape, so `ends` may miss releases past it; that is enough while the only
        // calls through a box are those of a folded `const f`, whose release ends its block. A
        // generator's box has no closure value and no such call.
        auto eraseRetains = [&]() {
            for (auto *retain : closure.retains)
            {
                if (llvm::is_contained(countedCellRetains, retain))
                {
                    setAttrTracked(retain, OWN_COUNTED_ATTR_NAME);
                    continue;
                }

                toErase.insert(retain);
            }
        };
        if (!closure.op)
        {
            eraseRetains();
            return;
        }

        auto name = ownerName(closure.op.getResult());
        llvm::SmallVector<mlir::Operation *> gone(closure.ends.begin(), closure.ends.end());
        gone.push_back(closure.escape);
        for (auto *end : gone)
        {
            for (auto *use : closure.boxUses)
            {
                if (ok && use != end && reachableAfter(end, use, closure.op.getOperation()))
                {
                    reportUseAfterMove(use, end, name);
                    ok = false;
                }
            }
        }

        eraseRetains();
    }

    bool OwnershipInferencePass::checkEscapingCopies(Closure &closure)
    {
        if (closure.borrowsValues || closure.borrowsCopies)
        {
            return true;
        }

        for (auto &fill : closure.fills)
        {
            auto value = fill.second.getValue();
            mlir::Operation *move = fill.second;
            if (mlir::isa<mlir_ts::RefType>(value.getType()))
            {
                continue; // a cell: decideEscaping
            }

            auto root = rootOf(value);
            if (holdsNoBlock(value) || !ownsHeap(root) || isHandle(root) || isConstantData(root) ||
                isImmortalGlobalRead(root) || isKeptForGood(root))
            {
                continue;
            }

            mlir::Operation *usedAfter = nullptr;
            if (auto slotLoad = slotLoadOf(root))
            {
                // a `let`: every later read of it, until it is given a new value
                auto slot = slotLoad.getReference();
                auto assignments = slotAssignments(slot);
                llvm::SmallVector<mlir::Operation *> kills(assignments.begin(), assignments.end());
                for (auto *user : slot.getUsers())
                {
                    if (!usedAfter && user != slotLoad.getOperation() && mlir::isa<mlir_ts::LoadOp>(user) &&
                        reachableAfter(move, user, kills))
                    {
                        usedAfter = user;
                    }
                }
            }
            else if (isFresh(root))
            {
                forEachUse(root, [&](mlir::Operation *user, mlir::Value) {
                    auto isUse = user != move && !llvm::is_contained(closure.retains, user) &&
                                 !mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp, mlir_ts::RetainOp, mlir_ts::DebugVariableOp>(user);
                    if (!usedAfter && isUse && reachableAfter(move, user, root.getDefiningOp()))
                    {
                        usedAfter = user;
                    }
                });
            }

            if (usedAfter)
            {
                // (--own-fallback=count: offered to the count - the box keeps rc's retain at the capture, an extra owner
                // of the value, and the local its own; own fallback closures design, PR 1)
                SubjectScope subjectScope(*this, countsFallback ? root : mlir::Value());
                reportUsedAfterEscapingCapture(usedAfter, move, ownerName(root), /*counted=*/countsFallback);
                return false;
            }
        }

        return true;
    }

    bool OwnershipInferencePass::countsParamCell(mlir_ts::VariableOp varOp)
    {
        if (!countsFallback || !varOp)
        {
            return false;
        }

        auto cell = varOp.getResult();
        if (!isCellVariable(cell) || isOwningVariable(varOp))
        {
            return false;
        }

        auto elementType = mlir::cast<mlir_ts::RefType>(cell.getType()).getElementType();
        if (!ownsHeap(varOp.getLoc(), elementType) || MLIRTypeHelper::isSharedHandleType(elementType))
        {
            return false;
        }

        auto init = varOp.getInitializer();
        auto argument = init ? mlir::dyn_cast<mlir::BlockArgument>(init) : mlir::BlockArgument();
        if (!argument || !argument.getOwner()->isEntryBlock() || !mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()))
        {
            return false;
        }

        // ...captured by closures only: not by a method of an object literal, whose box the literal borrows and
        // empties before the literal is kept (a copy would call through a null cell)
        auto intoOtherBox = llvm::any_of(cell.getUsers(), [&](mlir::Operation *user) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto propertyRefOp = storeOp && storeOp.getValue() == cell
                                     ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                     : mlir_ts::PropertyRefOp();
            return propertyRefOp && !closureOfBox(propertyRefOp.getObjectRef());
        });
        if (intoOtherBox)
        {
            return false;
        }

        // ...each assignment here with rc's ops: the release of what the cell held, right before the store (and a
        // retain of a value that is not fresh). An assignment before the closure captures the cell is a parameter's
        // plain store - neither - so the cell would free what it was given without a count of it, and hold the
        // caller's count for good (`p = k.arr[0]; const g = () => p.x`: freed twice, #1366)
        auto bareStore = llvm::any_of(cell.getUsers(), [&](mlir::Operation *user) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (!storeOp || storeOp.getReference() != cell)
            {
                return false;
            }

            auto release = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(storeOp->getPrevNode());
            return !release || release->getOperand(0) != cell;
        });
        if (bareStore)
        {
            return false;
        }

        // assigned: here (a store into the cell, with its ts.ReleaseSlot), or by a closure that captures it
        return llvm::any_of(cell.getUsers(), [&](mlir::Operation *user) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (mlir::isa<mlir_ts::ReleaseSlotOp>(user) || (storeOp && storeOp.getReference() == cell))
            {
                return true;
            }

            auto propertyRefOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
            auto boundOp = propertyRefOp ? closureOfBox(propertyRefOp.getObjectRef()) : mlir_ts::CreateBoundFunctionOp();
            auto assigned = boundOp ? boundOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_ASSIGNS_CAPTURES_ATTR_NAME)
                                    : mlir::DenseI32ArrayAttr();
            return assigned && llvm::is_contained(assigned.asArrayRef(), static_cast<int32_t>(propertyRefOp.getPosition()));
        });
    }

    void OwnershipInferencePass::decideCells()
    {
        getFunction().walk([&](mlir_ts::VariableOp varOp) {
            auto cell = varOp.getResult();
            if (!isCellVariable(cell) || isOwningVariable(varOp))
            {
                return;
            }

            auto elementType = mlir::cast<mlir_ts::RefType>(cell.getType()).getElementType();
            if (!ownsHeap(varOp.getLoc(), elementType))
            {
                return;
            }

            // A handle's cell holds a count of its own, taken where it is made (spec 23.2): its
            // release gives that back, as under rc, and an assignment is a counted copy.
            if (MLIRTypeHelper::isSharedHandleType(elementType))
            {
                return;
            }

            auto name = varName(varOp);
            auto init = varOp.getInitializer();
            auto argument = init ? mlir::dyn_cast<mlir::BlockArgument>(init) : mlir::BlockArgument();
            if (!argument || !argument.getOwner()->isEntryBlock() ||
                !mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()))
            {
                reportCaptureNotOwned(varOp, name);
                return;
            }

            // --own-fallback=count: a captured parameter that is assigned keeps rc's count in its cell - a count of the
            // caller's value taken on entry (countParamCells, after the real run), given back where it is assigned, and
            // a cell released as an owning one: its last release frees what it then holds
            if (countsParamCell(varOp))
            {
                if (!dryRun)
                {
                    fn.countedParamCells.insert(varOp);
                    mlir::emitWarning(varOp->getLoc()) << TSLANG_CODE(20775) << "-mm=own counts this object here (--own-fallback=count): a "
                                                       "captured parameter that is assigned holds a count of its value";
                }

                return;
            }

            for (auto *user : cell.getUsers())
            {
                if (mlir::isa<mlir_ts::ReleaseCellOp>(user))
                {
                    setAttrTracked(user, OWN_CELL_BORROWS_ATTR_NAME);
                    continue;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if (mlir::isa<mlir_ts::ReleaseSlotOp>(user) || (storeOp && storeOp.getReference() == cell))
                {
                    reportCapturedParamAssigned(user, name);
                    return;
                }

                // captured: the closure's body must not assign it either
                auto propertyRefOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                             : mlir_ts::PropertyRefOp();
                auto boundOp = propertyRefOp ? closureOfBox(propertyRefOp.getObjectRef()) : mlir_ts::CreateBoundFunctionOp();
                if (!boundOp)
                {
                    continue;
                }

                auto assigned = boundOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_ASSIGNS_CAPTURES_ATTR_NAME);
                if (assigned && llvm::is_contained(assigned.asArrayRef(), static_cast<int32_t>(propertyRefOp.getPosition())))
                {
                    reportCapturedParamAssigned(boundOp, name);
                    return;
                }
            }
        });
    }

    void OwnershipInferencePass::decideSlot(mlir::Value slot, llvm::ArrayRef<SlotReceiver> receivers, llvm::SetVector<mlir::Operation *> &toErase)
    {
        auto owner = varName(slot.getDefiningOp<mlir_ts::VariableOp>());

        // a `let` read into a field of a record that owns it (recordSlotLoads) moves, or is refused:
        // the record's owner cannot borrow it instead, since its release frees the record's other
        // fields too
        if (llvm::any_of(receivers, [&](const SlotReceiver &receiver) { return recordStoreOf(receiver.retain, receiver.value); }))
        {
            for (auto &receiver : receivers)
            {
                if (!checkSlotMove(receiver.retain, receiver.value, receiver.load, toErase, receivers.size() == 1))
                {
                    return;
                }

                if (!isCall(receiver.retain))
                {
                    toErase.insert(receiver.retain);
                }
            }

            return;
        }

        // a `let` declared from a merge of this and other locals borrows it, so nothing moves it (TSLANG 58)
        auto merged = llvm::any_of(receivers, [&](const SlotReceiver &receiver) { return run.mergedSlotRetains.contains(receiver.retain); });
        if (!merged && (receivers.size() == 1 || takeValuesOfTheirOwn(slot, receivers)))
        {
            // a move on some paths only is placed beside the other moves of the local, each of a value of its own:
            // `rows.push(row); row = [];` in a loop, then `if (row.length) rows.push(row);` (spec 30, #2861)
            for (auto &receiver : receivers)
            {
                otherMoves.clear();
                for (auto &other : receivers)
                {
                    if (other.retain != receiver.retain)
                    {
                        otherMoves.push_back(other.retain);
                    }
                }

                decideSlotReceiver(slot, receiver, owner, toErase, true);
            }

            otherMoves.clear();

            return;
        }

        decideSlotReceivers(slot, receivers, owner, toErase);
    }

    void OwnershipInferencePass::decideSlotReceiver(mlir::Value slot, const SlotReceiver &receiver, llvm::StringRef owner,
                            llvm::SetVector<mlir::Operation *> &toErase, bool sole)
    {
        // given to a `let` that only borrows (`let b = q; ... b = r`): never a move
        mlir::Operation *from = nullptr;
        if (auto borrower = localBorrowerOf(receiver.retain, from))
        {
            borrowWith(borrower, receiver.retain, slotEnds(slot), owner, toErase, from);
            return;
        }

        if (quietly([&] { return checkSlotMove(receiver.retain, receiver.value, receiver.load, toErase, sole); }))
        {
            // rc's retain goes with the move; a call that keeps the argument is the move itself
            if (!isCall(receiver.retain))
            {
                toErase.insert(receiver.retain);
            }

            return;
        }

        if (auto borrower = borrowerOf(receiver.retain))
        {
            borrowWith(borrower, receiver.retain, slotEnds(slot), owner, toErase);
            return;
        }

        checkSlotMove(receiver.retain, receiver.value, receiver.load, toErase, sole); // reports
    }

    bool OwnershipInferencePass::takeValuesOfTheirOwn(mlir::Value slot, llvm::ArrayRef<SlotReceiver> receivers)
    {
        auto assignments = slotAssignments(slot);
        llvm::SmallVector<mlir::Operation *> kills(assignments.begin(), assignments.end());
        if (auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>())
        {
            kills.push_back(varOp);
        }

        for (auto &from : receivers)
        {
            for (auto &to : receivers)
            {
                if (&from != &to && reachableAfter(from.load, to.load, kills))
                {
                    return false;
                }
            }
        }

        return true;
    }

} // namespace own_inference
