// OwnershipSignaturePass (see OwnershipSignaturePass.h): borrowing records (spec 32) - the boxes an
// object literal is made into, and the parameters a record result borrows.

#include "OwnershipSignaturePass.h"
#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

namespace own_signature
{

    // Is the value a way to its function's result: the return, a store into the slot only returned,
    // or the value an owning local starts with or is given, read again only into those?
    bool reachesResult(mlir::Value value, int depth)
    {
        auto isResultUse = [](mlir::Operation *user, mlir::Value used) {
            if (mlir::isa<mlir_ts::ReturnInternalOp>(user))
            {
                return true;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto slot = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                              : mlir_ts::VariableOp();
            return slot && !isOwningVariable(slot) && !slot.getInitializer() && !slot.getCaptured().value_or(false) &&
                   llvm::all_of(slot->getUsers(), [&](mlir::Operation *slotUser) {
                       if (auto otherStore = mlir::dyn_cast<mlir_ts::StoreOp>(slotUser))
                       {
                           return otherStore.getReference() == slot.getResult();
                       }

                       auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser);
                       return loadOp && llvm::all_of(loadOp->getUsers(), [](mlir::Operation *loadUser) {
                                  return mlir::isa<mlir_ts::ReturnInternalOp>(loadUser);
                              });
                   });
        };

        auto reaches = false;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            if (reaches || isResultUse(user, used))
            {
                reaches = true;
                return;
            }

            // `const o = { node }; return o;`: the owning local it starts with or is given
            auto ownerOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
            if (!ownerOp)
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                ownerOp = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                                : mlir_ts::VariableOp();
            }

            if (!ownerOp || !isOwningVariable(ownerOp) || ownerOp.getCaptured().value_or(false) || depth > 0)
            {
                return;
            }

            for (auto *ownerUser : ownerOp->getUsers())
            {
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(ownerUser); loadOp && reachesResult(loadOp.getResult(), depth + 1))
                {
                    reaches = true;
                    return;
                }
            }
        });

        return reaches;
    }

    bool OwnershipSignaturePass::isKeptByLiteral(mlir::Value value)
    {
        auto root = rootOf(value);
        auto funcOp = root.getParentRegion()->getParentOfType<mlir_ts::FuncOp>();
        if (!funcOp || isMemberThis(value))
        {
            return false;
        }

        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(root))
        {
            return argument.getOwner()->isEntryBlock() && literalKeeps.contains({funcOp, static_cast<int32_t>(argument.getArgNumber())});
        }

        auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
        auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        int index = -1;
        return varOp && isParameterSlot(varOp, index) && literalKeeps.contains({funcOp, index}) &&
               llvm::none_of(varOp->getUsers(), [&](mlir::Operation *user) {
                   auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                   return storeOp && storeOp.getReference() == varOp.getResult();
               });
    }

    bool OwnershipSignaturePass::findLiteralKeeps()
    {
        // one local, or one field by its name, or an element: a result that borrows is an error in any of them
        auto samePlace = [](mlir::Value read, mlir::Value written) {
            if (read == written)
            {
                return mlir::isa_and_nonnull<mlir_ts::VariableOp>(read.getDefiningOp());
            }

            auto name = placeIdName(read);
            return !name.empty() && name == placeIdName(written) && read.getType() == written.getType();
        };

        auto found = false;
        auto lendsNoRecord = [&](mlir::Operation *op) {
            auto funcOp = op->getParentOfType<mlir_ts::FuncOp>();
            auto facts = funcOp ? factsLocal.find(funcOp) : factsLocal.end();
            return facts != factsLocal.end() && !facts->second.record && !declaresCallerFacts(funcOp);
        };
        for (auto &[boxOp, box] : recordBoxes)
        {
            if (box.params.empty() || box.unboxed || !lendsNoRecord(boxOp) ||
                llvm::none_of(boxOp->getUsers(), [&](mlir::Operation *user) {
                    return mlir::isa<mlir_ts::CastOp>(user) && llvm::any_of(user->getUsers(), [&](mlir::Operation *viewUser) {
                               return mlir::isa<mlir_ts::NewInterfaceOp>(viewUser) && reachesResult(viewUser->getResult(0));
                           });
                }))
            {
                continue;
            }

            for (auto param : box.params)
            {
                found |= literalKeeps.insert({boxOp->getParentOfType<mlir_ts::FuncOp>(), param}).second;
            }
        }

        for (auto &call : calls)
        {
            if (!call.callees.known || call.callees.imported || !isRecordResult(call.op) || call.op->getNumResults() != 1)
            {
                continue;
            }

            // ...or gives it a parameter its own caller gave up (`cons2(v, next) { return cons(v, cons(v + 1, next)); }`)
            auto args = callArgs(call.op);
            auto borrowed = resultBorrowsAll(call.op);
            for (auto index : borrowed)
            {
                if (static_cast<size_t>(index) >= args.size() || holdsNoBlock(args[index]))
                {
                    continue;
                }

                auto loadOp = rootOf(args[index]).getDefiningOp<mlir_ts::LoadOp>();
                auto refilled = isKeptByLiteral(args[index]) ||
                                (lendsNoRecord(call.op) && reachesResult(call.op->getResult(0)));
                if (loadOp && !refilled)
                {
                    forEachUse(call.op->getResult(0), [&](mlir::Operation *user, mlir::Value used) {
                        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                        refilled |= storeOp && storeOp.getValue() == used && samePlace(loadOp.getReference(), storeOp.getReference());
                    });
                }

                if (!refilled)
                {
                    continue;
                }

                // every parameter the literal holds: one that owned some of its fields and lent others could not be returned
                for (auto [position, funcOp] : llvm::enumerate(call.callees.funcs))
                {
                    auto shift = call.callees.viaCallback && position < call.callees.shifts.size() ? call.callees.shifts[position] : 0;
                    for (auto each : borrowed)
                    {
                        found |= literalKeeps.insert({funcOp, each + shift}).second;
                    }
                }
            }
        }

        return found;
    }

    void OwnershipSignaturePass::classifyRecordBoxes()
    {
        recordBoxes.clear();
        getOperation().walk([&](mlir_ts::NewOp newOp) {
            newOp->removeAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME);
            for (auto *user : newOp->getUsers())
            {
                // (the box seen as its object type)
                if (mlir::isa<mlir_ts::CastOp>(user))
                {
                    user->removeAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME);
                }

                for (auto *viewUser : user->getUsers())
                {
                    if (mlir::isa<mlir_ts::NewInterfaceOp>(viewUser))
                    {
                        viewUser->removeAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME);
                    }
                }
            }

            classifyRecordBox(newOp);
        });

        getOperation().walk([&](mlir_ts::VariableOp varOp) {
            varOp->removeAttr(OWN_RECORD_UNBOXED_FIELDS_ATTR_NAME);
            varOp->removeAttr(OWN_RECORD_TEMPORARY_ATTR_NAME);
            classifyUnboxedRecord(varOp);
        });
    }

    void OwnershipSignaturePass::classifyUnboxedRecord(mlir_ts::VariableOp varOp)
    {
        // an object literal's local whose read is never boxed: the tuple is the value
        if (!isConstantRecordLocal(varOp) || recordBoxOfLocal(varOp))
        {
            return;
        }

        // the record is its read, the whole tuple; a literal whose fields are read out one by one (to be
        // re-made as another tuple) is not one
        auto read = false;
        for (auto *user : varOp->getUsers())
        {
            if (mlir::isa<mlir_ts::LoadOp>(user))
            {
                read = true;
            }
            else if (llvm::any_of(user->getUsers(), [](mlir::Operation *fieldUser) {
                         return mlir::isa<mlir_ts::LoadOp>(fieldUser) && !fieldUser->use_empty();
                     }))
            {
                return;
            }
        }

        if (!read)
        {
            return;
        }

        // a literal no one takes - its read is only given to calls that do not keep it, and read - is
        // a temporary (a call's argument): what it holds keeps its own owner, a fresh value too, whose
        // release (the temporary's) bounds the record
        auto temporary = true;
        for (auto *user : varOp->getUsers())
        {
            auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
            if (!loadOp)
            {
                continue;
            }

            forEachUse(loadOp.getResult(), [&](mlir::Operation *readUser, mlir::Value used) {
                if ((!isCall(readUser) && !mlir::isa<mlir_ts::ExtractPropertyOp, mlir_ts::DebugVariableOp>(readUser)) ||
                    keeps(readUser, used))
                {
                    temporary = false;
                }
            });
        }

        // a record that reaches the result (`return { node }`): an owning `let` read into it moves
        // in, as a fresh value does, instead of being borrowed by what could not be returned
        auto returned = false;
        for (auto *user : varOp->getUsers())
        {
            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
            {
                returned = returned || reachesResult(loadOp.getResult());
            }
        }

        RecordBox info;
        info.unboxed = true;
        llvm::SmallVector<int32_t> borrowed;
        auto mth = typeHelper(&getContext());
        for (auto *user : varOp->getUsers())
        {
            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            if (!propertyRefOp)
            {
                continue;
            }

            auto field = propertyRefOp.getResult();
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(field.getType());
            if (!refType || !mth.ownsHeapMemory(field.getLoc(), refType.getElementType()))
            {
                continue;
            }

            auto borrows = false;
            for (auto *fieldUser : field.getUsers())
            {
                if (mlir::isa<mlir_ts::LoadOp>(fieldUser))
                {
                    continue;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                if (!storeOp || storeOp.getReference() != field)
                {
                    return;
                }

                // a handle is counted, never borrowed (spec 23.2)
                auto value = storeOp.getValue();
                if (isHandle(value))
                {
                    return;
                }

                // a field of a generator's state, read into the record a yield or `next()` makes: the
                // generator's rules decide whether that read moves the value out (findYieldedFields,
                // after the facts) or borrows it, not this one
                auto stateRead = rootOf(value).getDefiningOp<mlir_ts::LoadOp>();
                auto stateField = stateRead ? stateRead.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
                if (auto stateType = stateField ? storageTupleOf(stateField.getObjectRef().getType()) : mlir_ts::TupleType();
                    stateType && fieldIndex(stateType, ".step") >= 0)
                {
                    return;
                }

                switch (recordFieldSource(value))
                {
                case RecordFieldSource::NoBlock:
                    continue;
                // a fresh value the temporary borrows: its own release bounds the record, which
                // cannot be returned
                case RecordFieldSource::Fresh:
                    if (!temporary)
                    {
                        // a field it would own: the tuple is no borrow (an owning tuple, #679), and
                        // its release would free the field
                        return;
                    }

                    info.returnable = false;
                    borrows = true;
                    continue;
                case RecordFieldSource::Unknown:
                    return;
                case RecordFieldSource::Immortal:
                    borrows = true;
                    continue;
                case RecordFieldSource::Param:
                case RecordFieldSource::Place:
                    if (auto param = borrowedParam(value); param >= 0)
                    {
                        info.params.push_back(param);
                    }
                    else
                    {
                        info.returnable = false;
                    }

                    borrows = true;
                    continue;
                case RecordFieldSource::Slot:
                    if (returned && slotLoadOf(value))
                    {
                        // an owning tuple: the `let` moves into it (OwnershipInferencePass's
                        // recordSlotLoads)
                        return;
                    }

                    info.returnable = false;
                    borrows = true;
                    continue;
                case RecordFieldSource::Cell:
                    info.returnable = false;
                    borrows = true;
                    continue;
                }
            }

            // a string is copied, not borrowed (spec 22)
            if (borrows && isCopyableString(refType.getElementType()))
            {
                return;
            }

            if (borrows)
            {
                borrowed.push_back(propertyRefOp.getPosition());
            }
        }

        if (borrowed.empty())
        {
            return;
        }

        llvm::sort(borrowed);
        borrowed.erase(std::unique(borrowed.begin(), borrowed.end()), borrowed.end());
        llvm::sort(info.params);
        info.params.erase(std::unique(info.params.begin(), info.params.end()), info.params.end());

        varOp->setAttr(OWN_RECORD_UNBOXED_FIELDS_ATTR_NAME, mlir::DenseI32ArrayAttr::get(&getContext(), borrowed));
        if (temporary)
        {
            varOp->setAttr(OWN_RECORD_TEMPORARY_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
        }
        for (auto *user : varOp->getUsers())
        {
            if (mlir::isa<mlir_ts::LoadOp>(user))
            {
                recordBoxes[user] = info;
            }
        }
    }

    bool OwnershipSignaturePass::capturedBoxBorrows(mlir::Value field, llvm::ArrayRef<mlir::Operation *> interfaces)
    {
        // the box, stored once
        mlir_ts::VariableOp boxOp;
        for (auto *user : field.getUsers())
        {
            if (mlir::isa<mlir_ts::LoadOp>(user))
            {
                continue;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto varOp = storeOp && storeOp.getReference() == field ? storeOp.getValue().getDefiningOp<mlir_ts::VariableOp>()
                                                                    : mlir_ts::VariableOp();
            if (!varOp || !varOp->hasAttr(CAPTURE_BOX_ATTR_NAME) || boxOp)
            {
                return false;
            }

            boxOp = varOp;
        }

        if (!boxOp)
        {
            return false;
        }

        // ...filled with copies of values that have owners of their own
        for (auto *user : boxOp->getUsers())
        {
            if (mlir::isa<mlir_ts::RetainCellOp, mlir_ts::ReleaseCellOp>(user))
            {
                continue;
            }

            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == field)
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
                auto fillOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                if (!fillOp || fillOp.getReference() != propertyRefOp.getResult())
                {
                    return false;
                }

                auto value = fillOp.getValue();
                // a cell of a `let` of this frame, which frees it (spec 69), or a copy
                if (mlir::isa<mlir_ts::RefType>(value.getType()) ? !isCellVariable(value)
                                                                  : !holdsNoBlock(value) && !hasOwnerOfItsOwn(value))
                {
                    return false;
                }
            }
        }

        // ...and nothing keeps the record: its retains and releases, and calls that only borrow it
        for (auto *newInterfaceOp : interfaces)
        {
            auto stays = true;
            forEachUse(newInterfaceOp->getResult(0), [&](mlir::Operation *use, mlir::Value used) {
                stays = stays && (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(use) ||
                                  (isCall(use) && !keeps(use, used) && resultBorrows(use) < 0));
            });
            if (!stays)
            {
                return false;
            }
        }

        return true;
    }

    // Does an object reach a return of its function or a field, through views and locals it is declared into? With
    // `anyPlace` also an array it is pushed into, and through the union it is made a member of.
    static bool objectLeavesFunction(mlir::Value object, bool anyPlace = false)
    {
        llvm::SmallVector<mlir::Value> work{object};
        llvm::SmallPtrSet<mlir::Value, 8> seen;
        while (!work.empty())
        {
            auto value = work.pop_back_val();
            if (!seen.insert(value).second)
            {
                continue;
            }

            for (auto *user : value.getUsers())
            {
                if (mlir::isa<mlir_ts::ReturnOp, mlir_ts::ReturnValOp, mlir_ts::ReturnInternalOp, mlir_ts::YieldReturnValOp>(user))
                {
                    return true;
                }

                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == value)
                {
                    if (auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>())
                    {
                        work.push_back(varOp.getResult());
                        continue;
                    }

                    // stored anywhere else (a result slot, a field): as leaving
                    return true;
                }

                if (auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(user); anyPlace && pushOp && llvm::is_contained(pushOp.getItems(), value))
                {
                    return true;
                }

                if (mlir::isa<mlir_ts::CastOp, mlir_ts::VariableOp>(user) ||
                    (anyPlace && mlir::isa<mlir_ts::CreateUnionInstanceOp, mlir_ts::OptionalValueOp>(user)) ||
                    (mlir::isa<mlir_ts::LoadOp>(user) && mlir::isa<mlir_ts::VariableOp>(value.getDefiningOp())))
                {
                    for (auto result : user->getResults())
                    {
                        work.push_back(result);
                    }
                }
            }
        }

        return false;
    }

    // Is the value read out of a local variable that owns what it holds (not a captured cell, a generator's argument)?
    static bool isOwningLocalRead(mlir::Value value)
    {
        auto load = slotLoadOf(value);
        auto varOp = load ? load.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        return varOp && isOwningVariable(varOp) && !varOp.getCaptured().value_or(false);
    }

    // `h = { v: i, next: h }`: a local's value given to a field of the record the local is then given, nothing else read
    // of the local in between. The record takes the value (TypeScriptCompiler#2072): it is moved, as `h = new N(i, h)`
    // moves it into the object it makes. Taken for a borrow, the local was assigned while the record borrowed it.
    static bool slotMovedIntoItsRecord(mlir::Value value, mlir_ts::NewOp newOp)
    {
        auto load = slotLoadOf(value);
        auto varOp = load ? load.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!varOp || varOp.getCaptured().value_or(false) || load->getBlock() != newOp->getBlock())
        {
            return false;
        }

        // the store into the local of what the record is made into, after it, in the same block
        mlir_ts::StoreOp given;
        for (auto *user : varOp->getUsers())
        {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (!storeOp || storeOp.getReference() != varOp.getResult() || storeOp->getBlock() != newOp->getBlock() ||
                !newOp->isBeforeInBlock(storeOp))
            {
                continue;
            }

            auto stored = storeOp.getValue();
            for (auto step = 0; step < 8 && stored != newOp.getResult(); step++)
            {
                auto *def = stored.getDefiningOp();
                if (auto newInterfaceOp = mlir::dyn_cast_or_null<mlir_ts::NewInterfaceOp>(def))
                {
                    stored = newInterfaceOp.getThisVal();
                }
                else if (def && mlir::isa<mlir_ts::CastOp, mlir_ts::OptionalValueOp, mlir_ts::CreateUnionInstanceOp>(def))
                {
                    // (the member of a union it is: `l = { kind: "bin", left: l, right }`, #2871)
                    stored = def->getOperand(0);
                }
                else
                {
                    break;
                }
            }

            if (stored == newOp.getResult() && (!given || storeOp->isBeforeInBlock(given)))
            {
                given = storeOp;
            }
        }

        if (!given || !load->isBeforeInBlock(given))
        {
            return false;
        }

        // nothing else of the local between the read and that store: its old value is released there, which the move
        // takes over
        for (auto *user : varOp->getUsers())
        {
            if (user == load || user == given || user->getBlock() != load->getBlock())
            {
                continue;
            }

            if (load->isBeforeInBlock(user) && user->isBeforeInBlock(given) && !mlir::isa<mlir_ts::ReleaseSlotOp>(user))
            {
                return false;
            }
        }

        return true;
    }

    void OwnershipSignaturePass::classifyRecordBox(mlir_ts::NewOp newOp)
    {
        auto boxOp = recordBoxOf(newOp.getResult());
        auto varOp = boxOp == newOp ? recordLocalOf(newOp.getResult()) : mlir_ts::VariableOp();
        if (!varOp)
        {
            return;
        }

        // the record read once, and only into its box (rc's retain of it beside)
        mlir_ts::LoadOp read;
        for (auto *user : varOp->getUsers())
        {
            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
            {
                if (read)
                {
                    return;
                }

                read = loadOp;
            }
        }

        for (auto *user : read->getUsers())
        {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (!mlir::isa<mlir_ts::RetainOp>(user) && !(storeOp && storeOp.getReference() == newOp.getResult()))
            {
                return;
            }
        }

        // the box seen only as interfaces: every release of it reads their tag
        llvm::SmallVector<mlir::Operation *> interfaces;
        for (auto &use : newOp->getUses())
        {
            auto *user = use.getOwner();
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == newOp.getResult())
            {
                continue;
            }

            auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
            if (!castOp || !isView(castOp))
            {
                return;
            }

            // ...or as the object type it is (object-literal references): each release of it names the box's routine
            // (OWN_RECORD_BORROWED_FIELDS_ATTR_NAME on this cast, ReleaseOpLowering)
            // Not one that leaves the function: a caller's release of a returned object knows no routine but its type's,
            // which would free the borrowed fields too (an interface's vtable tag carries the routine; an object's
            // nothing - `[Symbol.iterator]() { return { owner: this, next() {...} } }`, whose caller's release freed the
            // bag it still owned)
            // (an object cast made into interfaces is the interface form below: their vtable carries the record's
            // routine - `hit(ray) { return { thing: this, ray }; }` as a `Hit`)
            auto madeIntoInterface = llvm::any_of(castOp->getUsers(), [](mlir::Operation *castUser) {
                return mlir::isa<mlir_ts::NewInterfaceOp>(castUser);
            });
            if (mlir::isa<mlir_ts::ObjectType>(castOp.getType()) && !madeIntoInterface)
            {
                if (objectLeavesFunction(castOp.getResult()))
                {
                    return;
                }

                interfaces.push_back(castOp);
                continue;
            }

            for (auto *castUser : castOp->getUsers())
            {
                auto newInterfaceOp = mlir::dyn_cast<mlir_ts::NewInterfaceOp>(castUser);
                if (!newInterfaceOp || newInterfaceOp.getThisVal() != castOp.getResult())
                {
                    return;
                }

                interfaces.push_back(castUser);
            }
        }

        if (interfaces.empty())
        {
            return;
        }

        // each field that holds a block: owned (made here, or nothing) or borrowed, never both
        RecordBox info;
        llvm::SmallVector<int32_t> borrowed;
        auto mth = typeHelper(&getContext());
        for (auto *user : varOp->getUsers())
        {
            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            if (!propertyRefOp)
            {
                continue;
            }

            auto field = propertyRefOp.getResult();
            if (capturedBoxBorrows(field, interfaces))
            {
                // never returned: what the box borrows is this function's
                info.returnable = false;
                borrowed.push_back(propertyRefOp.getPosition());
                continue;
            }

            auto refType = mlir::dyn_cast<mlir_ts::RefType>(field.getType());
            if (!refType || !mth.ownsHeapMemory(field.getLoc(), refType.getElementType()))
            {
                continue;
            }

            auto owns = false;
            auto borrows = false;
            for (auto *fieldUser : field.getUsers())
            {
                if (mlir::isa<mlir_ts::LoadOp>(fieldUser))
                {
                    continue;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                if (!storeOp || storeOp.getReference() != field)
                {
                    return;
                }

                auto value = storeOp.getValue();
                switch (recordFieldSource(value))
                {
                case RecordFieldSource::NoBlock:
                    continue;
                case RecordFieldSource::Fresh:
                    owns = true;
                    continue;
                case RecordFieldSource::Unknown:
                    return;
                case RecordFieldSource::Immortal:
                    borrows = true;
                    continue;
                case RecordFieldSource::Param:
                case RecordFieldSource::Place:
                    // (`this.head = { v, next: this.head }`: moved out of the field, takeFieldsIntoLiterals)
                    if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
                        loadOp && own_inference::OwnershipInferencePass::literalRefillOf(loadOp))
                    {
                        owns = true;
                        continue;
                    }

                    if (isKeptByLiteral(value))
                    {
                        owns = true;
                        continue;
                    }

                    if (auto param = borrowedParam(value); param >= 0)
                    {
                        info.params.push_back(param);
                    }
                    else
                    {
                        info.returnable = false;
                    }

                    borrows = true;
                    continue;
                case RecordFieldSource::Slot:
                    // ...or one that leaves the function, or goes into a place: it could not borrow the local (`let l = mk();
                    // return { v: 1, l };`, #2871), so it takes what the local owns, and the check of that move decides
                    if (slotMovedIntoItsRecord(value, newOp) ||
                        (isOwningLocalRead(value) && llvm::any_of(interfaces, [](mlir::Operation *seen) {
                             return objectLeavesFunction(seen->getResult(0), true);
                         })))
                    {
                        owns = true;
                        continue;
                    }

                    info.returnable = false;
                    borrows = true;
                    continue;
                case RecordFieldSource::Cell:
                    info.returnable = false;
                    borrows = true;
                    continue;
                }
            }

            // a string is copied, not borrowed (spec 22)
            if ((owns && borrows) || (borrows && isCopyableString(refType.getElementType())))
            {
                return;
            }

            if (borrows)
            {
                borrowed.push_back(propertyRefOp.getPosition());
            }
        }

        if (borrowed.empty())
        {
            return;
        }

        llvm::sort(borrowed);
        borrowed.erase(std::unique(borrowed.begin(), borrowed.end()), borrowed.end());
        llvm::sort(info.params);
        info.params.erase(std::unique(info.params.begin(), info.params.end()), info.params.end());

        auto attr = mlir::DenseI32ArrayAttr::get(&getContext(), borrowed);
        newOp->setAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME, attr);
        for (auto *newInterfaceOp : interfaces)
        {
            newInterfaceOp->setAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME, attr);
        }

        recordBoxes[newOp.getOperation()] = std::move(info);
    }

    // A borrowing record's box is released by a routine of its own, which leaves the fields it
    // borrows to their owners (spec 32) - through the type tag of the vtable it is seen through as an
    // interface (INTERFACE_VTABLE_TYPE_SLOT). That vtable is the object literal's, which every record
    // of its shape shares, so a box that borrows is seen through a copy of it whose tag names the
    // borrowing routine (TypeDescriptorOpLowering), one copy per set of fields borrowed.
    void OwnershipSignaturePass::giveBorrowingRecordsTheirVTables(mlir::ModuleOp module)
    {
        mlir::OpBuilder builder(&getContext());
        module.walk([&](mlir_ts::NewInterfaceOp newInterfaceOp) {
            auto attr = newInterfaceOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME);
            if (!attr)
            {
                return;
            }

            // where the vtable's address is taken: straight (through casts), or for the copy an object
            // literal's absent members are patched in, the load it is copied from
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
            auto globalOp = addressOfOp ? module.lookupSymbol<mlir_ts::GlobalOp>(addressOfOp.getGlobalName()) : mlir_ts::GlobalOp();
            if (!globalOp || !globalOp.getSymName().ends_with("..vtbl"))
            {
                newInterfaceOp.emitError() << TSLANG_CODE(20864) << "-mm=own: the vtable of a record that borrows its fields can't be given the box's own type tag";
                signalPassFailure();
                return;
            }

            std::string variantName = globalOp.getSymName().drop_back(llvm::StringRef("..vtbl").size()).str();
            for (auto index : attr.asArrayRef())
            {
                variantName += ".r" + std::to_string(index);
            }

            variantName += "..vtbl";

            auto variantOp = module.lookupSymbol<mlir_ts::GlobalOp>(variantName);
            if (!variantOp)
            {
                builder.setInsertionPointAfter(globalOp);
                variantOp = mlir::cast<mlir_ts::GlobalOp>(builder.clone(*globalOp));
                variantOp.setSymName(variantName);
                variantOp.getInitializerRegion().walk([&](mlir_ts::TypeDescriptorOp descriptorOp) {
                    descriptorOp->setAttr(OWN_RECORD_BORROWED_FIELDS_ATTR_NAME, attr);
                });
            }

            builder.setInsertionPoint(addressOfOp);
            auto variantAddressOfOp = builder.create<mlir_ts::AddressOfOp>(addressOfOp.getLoc(), variantOp);
            sourceUse->set(variantAddressOfOp);
        });
    }

    OwnershipSignaturePass::RecordFlow OwnershipSignaturePass::recordParamsOf(mlir::Value value, llvm::SmallVectorImpl<int32_t> &params,
                                                                              bool *unboxed)
    {
        llvm::SmallVector<mlir::Value> work{value};
        llvm::SmallPtrSet<mlir::Value, 8> seen;
        auto record = false;
        auto other = false;
        // boxes and unboxed records met in one value: their releases differ
        auto boxes = false;
        auto tuples = false;
        while (!work.empty())
        {
            // what holds no block, by its own type (a box's `value_ref` owns nothing by type, but
            // the object its view shows does)
            auto next = work.pop_back_val();
            auto current = rootOf(next);
            if (!seen.insert(current).second || holdsNoBlock(next))
            {
                continue;
            }

            auto *def = current.getDefiningOp();
            if (auto found = def ? recordBoxes.find(def) : recordBoxes.end(); found != recordBoxes.end())
            {
                if (!found->second.returnable)
                {
                    return RecordFlow::Bad;
                }

                params.append(found->second.params.begin(), found->second.params.end());
                record = true;
                (found->second.unboxed ? tuples : boxes) = true;
                continue;
            }

            if (def && isCall(def) && isRecordResult(def))
            {
                (isUnboxedRecordResult(def) ? tuples : boxes) = true;
                auto args = callArgs(def);
                for (auto index : resultBorrowsAll(def))
                {
                    if (static_cast<size_t>(index) >= args.size())
                    {
                        return RecordFlow::Bad;
                    }

                    auto arg = args[index];
                    if (argumentHoldsNoBlock(arg) || isImmortalGlobalRead(arg))
                    {
                        continue;
                    }

                    auto param = borrowedParam(arg);
                    if (param < 0)
                    {
                        return RecordFlow::Bad;
                    }

                    params.push_back(param);
                }

                record = true;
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

            // what an owning local holds: its initializer and every value stored into it
            auto loadOp = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(def);
            auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (varOp && isOwningVariable(varOp) && !varOp.getCaptured().value_or(false))
            {
                if (varOp.getInitializer())
                {
                    work.push_back(varOp.getInitializer());
                }

                for (auto *user : varOp->getUsers())
                {
                    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == varOp.getResult())
                    {
                        work.push_back(storeOp.getValue());
                    }
                }

                continue;
            }

            other = true;
        }

        if (!record)
        {
            return RecordFlow::None;
        }

        if (unboxed)
        {
            *unboxed = tuples;
        }

        return other || (boxes && tuples) ? RecordFlow::Bad : RecordFlow::Record;
    }

} // namespace own_signature
