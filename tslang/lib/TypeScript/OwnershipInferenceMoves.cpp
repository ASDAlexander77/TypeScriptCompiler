// OwnershipInferencePass (see OwnershipInferencePass.h): moves - the one taker of a fresh value,
// the retains that are its bookkeeping, and the paths that use it after the move.

#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

namespace own_inference
{

    bool OwnershipInferencePass::slotHoldsInitializerAt(mlir::Operation *op)
    {
        auto slot = mlir::cast<mlir_ts::RetainSlotOp>(op).getSlot();
        auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>();
        if (!varOp || !varOp.getInitializer() || varOp->getBlock() != op->getBlock())
        {
            return false;
        }

        for (auto *between = varOp->getNextNode(); between; between = between->getNextNode())
        {
            if (between == op)
            {
                return true;
            }

            if (llvm::is_contained(between->getOperands(), slot) || isCall(between) || between->getNumRegions() > 0)
            {
                return false;
            }
        }

        return false;
    }

    mlir::Value OwnershipInferencePass::retainedValue(mlir::Operation *op)
    {
        if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(op))
        {
            return rootOf(retainOp.getReference());
        }

        auto varOp = mlir::cast<mlir_ts::RetainSlotOp>(op).getSlot().getDefiningOp<mlir_ts::VariableOp>();
        if (varOp && varOp.getInitializer())
        {
            return rootOf(varOp.getInitializer());
        }

        // a local declared in a `try` is declared without a value where the cleanup can release it,
        // and given its value by a store right before rc's `ts.RetainSlot`
        auto storeOp = varOp ? slotDeclarationStore(op) : mlir_ts::StoreOp();
        return storeOp ? rootOf(storeOp.getValue()) : mlir::Value();
    }

    mlir::Operation *OwnershipInferencePass::declarationRetainOf(mlir::Operation *store)
    {
        auto *next = mlir::isa<mlir_ts::StoreOp>(store) ? store->getNextNode() : nullptr;
        return mlir::isa_and_nonnull<mlir_ts::RetainSlotOp>(next) && slotDeclarationStore(next).getOperation() == store
                   ? next
                   : nullptr;
    }

    mlir_ts::StoreOp OwnershipInferencePass::slotDeclarationStore(mlir::Operation *retainSlot)
    {
        auto slot = mlir::cast<mlir_ts::RetainSlotOp>(retainSlot).getSlot();
        auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>();
        auto storeOp = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(retainSlot->getPrevNode());
        if (!varOp || varOp.getInitializer() || !isOwningVariable(varOp) || !storeOp || storeOp.getReference() != slot)
        {
            return {};
        }

        // the local's one acquisition: an assignment after it is rc's retain, release and store
        return onlyRetainSlotOf(varOp) == retainSlot ? storeOp : mlir_ts::StoreOp();
    }

    mlir_ts::StoreOp OwnershipInferencePass::declarationStoreOf(mlir_ts::VariableOp varOp)
    {
        auto *retainSlot = varOp.getInitializer() ? nullptr : onlyRetainSlotOf(varOp);
        return retainSlot ? slotDeclarationStore(retainSlot) : mlir_ts::StoreOp();
    }

    mlir::Operation *OwnershipInferencePass::declarationOf(mlir_ts::VariableOp varOp)
    {
        auto storeOp = declarationStoreOf(varOp);
        return storeOp ? storeOp.getOperation() : varOp.getOperation();
    }

    mlir::Value OwnershipInferencePass::declaredValueOf(mlir_ts::VariableOp varOp)
    {
        auto storeOp = declarationStoreOf(varOp);
        return storeOp ? storeOp.getValue() : varOp.getInitializer();
    }

    bool OwnershipInferencePass::ownsHeap(mlir::Value value)
    {
        // a `value_ref` points at storage it does not own, but one `ts.New` made and seen as its
        // object is the object's block: the root of a generator's state object or an object literal
        if (value.getDefiningOp<mlir_ts::NewOp>() && mlir::isa<mlir_ts::ValueRefType>(value.getType()) &&
            llvm::any_of(value.getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::CastOp>(user) && isView(user); }))
        {
            return true;
        }

        return ownsHeap(value.getLoc(), value.getType());
    }

    bool OwnershipInferencePass::ownsHeap(mlir::Location location, mlir::Type type)
    {
        return own_facts::ownsHeap(location, type);
    }

    bool OwnershipInferencePass::mergedRecordReads(mlir::BlockArgument argument, llvm::SmallVectorImpl<mlir_ts::LoadOp> &reads,
                                                   unsigned depth)
    {
        auto *block = argument.getOwner();
        if (block->isEntryBlock() || block->hasNoPredecessors() || depth > 8)
        {
            return false;
        }

        // (a loop's back edge is no `?:`)
        mlir::DominanceInfo dominanceInfo(block->getParentOp());
        for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
        {
            auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>((*predecessor)->getTerminator());
            if (!branchOp || dominanceInfo.dominates(block, *predecessor))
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
            // (null made into the union, or the optional, is no view of anything)
            auto constant = root;
            while (mlir::isa_and_nonnull<mlir_ts::CastOp, mlir_ts::OptionalValueOp>(constant.getDefiningOp()))
            {
                constant = constant.getDefiningOp()->getOperand(0);
            }

            if (constant.getDefiningOp<mlir_ts::NullOp>() || constant.getDefiningOp<mlir_ts::UndefOp>() ||
                constant.getDefiningOp<mlir_ts::OptionalUndefOp>())
            {
                continue;
            }

            if (auto nested = mlir::dyn_cast<mlir::BlockArgument>(root))
            {
                if (!nested.hasOneUse() || !mergedRecordReads(nested, reads, depth + 1))
                {
                    return false;
                }

                continue;
            }

            auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
            auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!varOp || !isConstantRecordLocal(varOp))
            {
                return false;
            }

            reads.push_back(loadOp);
        }

        return !reads.empty();
    }

    bool OwnershipInferencePass::holdsConstantsOrMoves(mlir::Value value)
    {
        // a merge of such records (`c ? { h: new H(1) } : { h: new H(2) }`), each moving into what takes it
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value))
        {
            llvm::SmallVector<mlir_ts::LoadOp> reads;
            return mergedRecordReads(argument, reads) &&
                   llvm::all_of(reads, [&](mlir_ts::LoadOp read) { return holdsConstantsOrMoves(read.getResult()); });
        }

        // a tuple made of such records and values that hold no block (`[x, [2, [3, 4]]]`: the inner literal's read put
        // into the outer tuple): its records' values move in at this retain, as a record's own fields' do
        if (auto createTupleOp = value.getDefiningOp<mlir_ts::CreateTupleOp>())
        {
            return llvm::all_of(createTupleOp->getOperands(), [&](mlir::Value operand) {
                return holdsNoBlock(operand) || holdsConstantsOrMoves(operand);
            });
        }

        auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
        auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        // a borrowing record (spec 32) takes nothing for what it borrows, and its fresh values move in
        // as an owning record's do
        if (!varOp || !isConstantRecordLocal(varOp) || !(isOwningRecord(value) || borrowingRecordOf(varOp)))
        {
            return false;
        }

        // a fresh value moved in, its move decided by its own check against this retain
        auto movesIn = llvm::any_of(varOp->getUsers(), [&](mlir::Operation *user) {
            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            if (!propertyRefOp)
            {
                return false;
            }

            // a method's field is a `!ts.bound_ref`, which holds a function, not a block
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(propertyRefOp.getType());
            if (refType && !ownsHeap(propertyRefOp.getLoc(), refType.getElementType()))
            {
                return false;
            }

            return llvm::any_of(propertyRefOp->getUsers(),
                                [](mlir::Operation *fieldUser) { return mlir::isa<mlir_ts::StoreOp>(fieldUser); });
        });

        return !movesIn || recordRetainOf(varOp) != nullptr;
    }

    llvm::SmallVector<mlir_ts::LoadOp> OwnershipInferencePass::recordSlotLoads(mlir::Value value, bool keptParams)
    {
        // not a borrowing record (spec 32, 36): it borrows the `let` instead, and its release leaves
        // that field to the `let`
        llvm::SmallVector<mlir_ts::LoadOp> loads;
        // (a tuple made of records, holdsConstantsOrMoves: the reads each of them moves in)
        if (auto createTupleOp = value.getDefiningOp<mlir_ts::CreateTupleOp>())
        {
            for (auto operand : createTupleOp->getOperands())
            {
                if (!holdsNoBlock(operand))
                {
                    auto inner = recordSlotLoads(operand, keptParams);
                    loads.append(inner.begin(), inner.end());
                }
            }

            return loads;
        }

        auto varOp = recordLocalOf(value);
        if (!varOp || borrowingRecordOf(varOp) || !isOwningRecord(value))
        {
            return loads;
        }

        for (auto *user : varOp->getUsers())
        {
            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            if (!propertyRefOp)
            {
                continue;
            }

            for (auto *fieldUser : propertyRefOp->getUsers())
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                if (!storeOp || storeOp.getReference() != propertyRefOp.getResult() ||
                    holdsNoBlock(storeOp.getValue()))
                {
                    continue;
                }

                // (and the values of a tuple made for that field, `[x, [x, a]]`: each moves in with it)
                llvm::SmallVector<mlir::Value> values{storeOp.getValue()};
                while (!values.empty())
                {
                    auto stored = values.pop_back_val();
                    if (auto createTupleOp = stored.getDefiningOp<mlir_ts::CreateTupleOp>())
                    {
                        for (auto operand : createTupleOp->getOperands())
                        {
                            if (!holdsNoBlock(operand))
                            {
                                values.push_back(operand);
                            }
                        }

                        continue;
                    }

                    auto load = keptParams ? keptParamRead(stored) : slotLoadOf(stored);
                    if (load && !isFresh(rootOf(stored)))
                    {
                        loads.push_back(load);
                    }
                }
            }
        }

        return loads;
    }

    void OwnershipInferencePass::markBoundMethodsTaking(mlir::Operation *taker, mlir::Value value)
    {
        // does `from`, through its views, reach `taker`?
        auto reaches = [&](mlir::Value from) {
            llvm::SmallVector<mlir::Value> work{from};
            while (!work.empty())
            {
                for (auto &use : work.pop_back_val().getUses())
                {
                    auto *user = use.getOwner();
                    if (user == taker)
                    {
                        return true;
                    }

                    if (isView(user) && use.getOperandNumber() == 0)
                    {
                        work.push_back(user->getResult(0));
                    }
                }
            }

            return false;
        };

        llvm::SmallVector<mlir::Value> work{value};
        while (!work.empty())
        {
            for (auto &use : work.pop_back_val().getUses())
            {
                auto *user = use.getOwner();
                if (!isView(user) || use.getOperandNumber() != 0)
                {
                    continue;
                }

                if (mlir::isa<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(user) && reaches(user->getResult(0)))
                {
                    setAttrTracked(user, OWN_BOUND_OWNS_OBJECT_ATTR_NAME);
                }

                work.push_back(user->getResult(0));
            }
        }
    }

    mlir::Operation *OwnershipInferencePass::recordStoreOf(mlir::Operation *retain, mlir::Value value)
    {
        // the value or a view of it (a union's member stored as the union)
        mlir::Operation *found = nullptr;
        auto several = false;
        std::function<void(mlir::Operation *, mlir::Value)> visit = [&](mlir::Operation *user, mlir::Value used) {
            // (put into a tuple made for a field of the record, `[x, [x, a]]`: that tuple's store is where it moves)
            if (auto createTupleOp = mlir::dyn_cast<mlir_ts::CreateTupleOp>(user))
            {
                forEachUse(createTupleOp.getResult(), visit);
                return;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            if (storeOp && storeOp.getValue() == used && recordRetainOfStore(storeOp) == retain)
            {
                several = several || found;
                found = storeOp;
            }
        };
        forEachUse(value, visit);

        return several ? nullptr : found;
    }

    mlir::Operation *OwnershipInferencePass::recordRetainOf(mlir_ts::VariableOp varOp)
    {
        if (!isConstantRecordLocal(varOp))
        {
            return nullptr;
        }

        mlir_ts::LoadOp read;
        for (auto *user : varOp->getUsers())
        {
            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
            {
                if (read)
                {
                    return nullptr;
                }

                read = loadOp;
            }
        }

        if (!read)
        {
            return nullptr;
        }

        mlir::Operation *retain = nullptr;
        auto boxed = false;
        auto other = false;
        auto bad = false;
        llvm::SmallPtrSet<mlir::Value, 4> merges;
        std::function<void(mlir::Operation *, mlir::Value)> visit;
        // the read and its views (a `@value` value seen as its tuple, or the other way round)
        visit = [&](mlir::Operation *user, mlir::Value used) {
            if (bad)
            {
                return;
            }

            // one of the values a `?:` chooses between (`c ? { h: new H(1) } : { h: new H(2) }`): what
            // takes the merge takes the record, when every value merged is such a record or null
            if (auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>(user))
            {
                for (auto index = 0u; index < user->getNumSuccessors(); ++index)
                {
                    auto operands = branchOp.getSuccessorOperands(index);
                    for (auto position = operands.getProducedOperandCount(); position < operands.size(); ++position)
                    {
                        if (operands[position] != used)
                        {
                            continue;
                        }

                        auto argument = user->getSuccessor(index)->getArgument(position);
                        llvm::SmallVector<mlir_ts::LoadOp> reads;
                        if (!mergedRecordReads(argument, reads) || !llvm::is_contained(reads, read))
                        {
                            bad = true;
                            return;
                        }

                        if (merges.insert(argument).second)
                        {
                            forEachUse(argument, visit);
                        }
                    }
                }

                return;
            }

            if (mlir::isa<mlir_ts::RetainOp>(user))
            {
                bad = retain != nullptr;
                retain = user;
                return;
            }

            // put into a tuple made of it beside values that hold no block or other such records (`[x, [2, [3, 4]]]`,
            // holdsConstantsOrMoves): what takes that tuple takes the record, and its retain is the record's
            if (auto createTupleOp = mlir::dyn_cast<mlir_ts::CreateTupleOp>(user))
            {
                forEachUse(createTupleOp.getResult(), visit);
                return;
            }

            // copied into the block it is given in as an object or an interface (spec 27): the box
            // owns what the record held, and its own check decides where the box goes
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto box = storeOp && storeOp.getValue() == used ? recordBoxOf(storeOp.getReference()) : mlir_ts::NewOp();
            if (box && box.getResult() == storeOp.getReference())
            {
                bad = boxed;
                boxed = true;
                return;
            }

            // ...or the merge copied into its box (`return c ? { h: new H(1) } : { h: new H(2) }` of an
            // interface): the box filled once, by that store (spec 95)
            if (storeOp && storeOp.getValue() == used && merges.contains(rootOf(used)))
            {
                auto newOp = storeOp.getReference().getDefiningOp<mlir_ts::NewOp>();
                auto fills = newOp ? llvm::count_if(newOp->getUsers(), [&](mlir::Operation *boxUser) {
                    auto fill = mlir::dyn_cast<mlir_ts::StoreOp>(boxUser);
                    return fill && fill.getReference() == newOp.getResult();
                }) : 0;
                if (newOp && mlir::isa<mlir_ts::ValueRefType>(newOp.getType()) && fills == 1)
                {
                    bad = boxed;
                    boxed = true;
                    return;
                }
            }

            other = true;
            if (mlir::isa<mlir_ts::ReturnInternalOp>(user))
            {
                return;
            }

            // an element of an array literal (`[{ re: /a/, order: [1, 2] }]`), or an item pushed: the
            // array owns what the record held, and rc's retain of the read is where its values move in
            auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(user);
            if (mlir::isa<mlir_ts::CreateArrayOp>(user) || (pushOp && llvm::is_contained(pushOp.getItems(), used)))
            {
                return;
            }

            // `let a = { item: new C() }`: the read is what an owning local starts with, and rc's
            // `ts.RetainSlot` of that local is the record's retain
            if (auto ownerOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
            {
                auto *slotRetain = ownerOp.getInitializer() == used && isOwningVariable(ownerOp) ? onlyRetainSlotOf(ownerOp)
                                                                                                 : nullptr;
                bad = !slotRetain || retain;
                retain = slotRetain;
                return;
            }

            // stored into a field of another record that owns it (`{ t: [i, [i]] }`), or in a tuple made for that
            // field (`[x, [x, [new C(x), 1]]]`: the read put into a ts.CreateTuple, ownedFieldValue): what that
            // record's retain is, its own as well
            auto outerField = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                                                    : mlir_ts::PropertyRefOp();
            auto outer = outerField ? outerField->getOperand(0).getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            auto wrapped = used.getDefiningOp<mlir_ts::CreateTupleOp>() && ownedFieldValue(used);
            if (outer && outer != varOp && (nestedRecordRead(used) || wrapped))
            {
                auto *outerRetain = recordRetainOf(outer);
                bad = !outerRetain || retain;
                retain = outerRetain;
                return;
            }

            // ...or into a global, which owns what it holds (`o = { s: mk(5) }`: its old value is released
            // where it is given the new one)
            if (storeOp && storeOp.getValue() == used && storeOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>())
            {
                return;
            }

            // stored into the result slot, or into an owning local (`a = { item: new C() }`)
            auto slot = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                              : mlir_ts::VariableOp();
            // ...declared with it in a `try` body (`try { const t = ["a" + i, i]; k.keep(t); }`): the local is made in
            // front of the `try` and given its value by this store, right before its `ts.RetainSlot`
            // (slotDeclarationStore) - that retain is the record's, as an initializer's is (TSLANG 208)
            if (slot && isOwningVariable(slot) && !slot.getInitializer())
            {
                auto *slotRetain = onlyRetainSlotOf(slot);
                if (slotRetain && slotDeclarationStore(slotRetain) == storeOp)
                {
                    bad = retain != nullptr;
                    retain = slotRetain;
                    return;
                }
            }

            bad = !slot || !(isResultSlot(slot) || isOwningVariable(slot));
        };
        forEachUse(read.getResult(), visit);

        if (bad)
        {
            return nullptr;
        }

        // a boxed record goes nowhere else: the box is its one owner; and a merge given to a box
        // (`const o: I = c ? { h: new H(1) } : ...` of an interface) is left to the box's own rules
        if (boxed && other)
        {
            return nullptr;
        }

        return retain;
    }

    bool OwnershipInferencePass::isBuiltArrayRead(mlir::Operation *retain, mlir::Value value)
    {
        auto read = value.getDefiningOp<mlir_ts::LoadOp>();
        auto builder = read ? read.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto owner = mlir::cast<mlir_ts::RetainSlotOp>(retain).getSlot().getDefiningOp<mlir_ts::VariableOp>();
        // the owner declared with the read, or (in a `try`) given it by the store before the retain
        auto declarationStore = slotDeclarationStore(retain);
        auto ownerGets = read && owner && (owner.getInitializer() == read.getResult() ||
                                   (declarationStore && declarationStore.getValue() == read.getResult()));
        if (!builder || isOwningVariable(builder) || builder.getCaptured().value_or(false) || !builder.getInitializer() ||
            !mlir::isa_and_nonnull<mlir_ts::CreateArrayOp, mlir_ts::NewArrayOp>(builder.getInitializer().getDefiningOp()) ||
            !ownerGets || !read->hasOneUse() || onlyRetainSlotOf(owner) != retain)
        {
            return false;
        }

        // only filled, and only before it is read
        return llvm::all_of(builder->getUses(), [&](mlir::OpOperand &use) {
            auto *user = use.getOwner();
            if (user == read)
            {
                return true;
            }

            return (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(user) || growsOnly(user)) &&
                   use.getOperandNumber() == 0 && !reachableAfter(read, user, builder);
        });
    }

    bool OwnershipInferencePass::isBuiltArrayReturned(mlir::Operation *retain, mlir::Value value)
    {
        auto read = value.getDefiningOp<mlir_ts::LoadOp>();
        auto builder = read ? read.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!builder || isOwningVariable(builder) || builder.getCaptured().value_or(false) || !builder.getInitializer() ||
            !mlir::isa_and_nonnull<mlir_ts::CreateArrayOp, mlir_ts::NewArrayOp>(builder.getInitializer().getDefiningOp()))
        {
            return false;
        }

        // the read is retained and returned - stored into the function's result slot - and nothing else
        auto returned = false;
        for (auto *user : read->getUsers())
        {
            if (user == retain)
            {
                continue;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto resultSlot = storeOp && storeOp.getValue() == read.getResult()
                                  ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                  : mlir_ts::VariableOp();
            // ...or a field, or a global (`const all = [...g()]` at a script's top level)
            auto intoField = storeOp && storeOp.getValue() == read.getResult() &&
                             (storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() ||
                              storeOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>());
            if (!((resultSlot && isResultSlot(resultSlot)) || intoField) || returned)
            {
                return false;
            }

            returned = true;
        }

        if (!returned)
        {
            return false;
        }

        // only filled, and only before it is read
        return llvm::all_of(builder->getUses(), [&](mlir::OpOperand &use) {
            auto *user = use.getOwner();
            if (user == read)
            {
                return true;
            }

            if (reachableAfter(read, user, builder))
            {
                return false;
            }

            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
            {
                return llvm::all_of(loadOp->getUsers(), [](mlir::Operation *loadUser) {
                    return mlir::isa<mlir_ts::ThisSymbolRefOp>(loadUser) && loadUser->use_empty();
                });
            }

            return (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(user) || growsOnly(user)) &&
                   use.getOperandNumber() == 0;
        });
    }

    mlir::Operation *OwnershipInferencePass::onlyRetainSlotOf(mlir_ts::VariableOp varOp)
    {
        mlir::Operation *found = nullptr;
        for (auto *user : varOp->getUsers())
        {
            if (mlir::isa<mlir_ts::RetainSlotOp>(user))
            {
                if (found)
                {
                    return nullptr;
                }

                found = user;
            }
        }

        return found;
    }

    bool OwnershipInferencePass::isResultSlot(mlir_ts::VariableOp varOp)
    {
        if (isOwningVariable(varOp) || varOp.getCaptured().value_or(false))
        {
            return false;
        }

        return llvm::all_of(varOp->getUsers(), [&](mlir::Operation *user) {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
            {
                return storeOp.getReference() == varOp.getResult();
            }

            auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
            return loadOp && llvm::all_of(loadOp->getUsers(), [](mlir::Operation *loadUser) {
                       return mlir::isa<mlir_ts::ReturnInternalOp>(loadUser);
                   });
        });
    }

    mlir::Operation *OwnershipInferencePass::recordRetainOfStore(mlir::Operation *taker)
    {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(taker);
        auto propertyRefOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        auto varOp = propertyRefOp ? propertyRefOp->getOperand(0).getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto *retain = varOp ? recordRetainOf(varOp) : nullptr;
        if (!retain)
        {
            return nullptr;
        }

        if (retain->getBlock() == taker->getBlock())
        {
            return taker->isBeforeInBlock(retain) ? retain : nullptr;
        }

        // the retain of a merge the record is one of (recordRetainOf): where the branch the record is
        // made in goes on to, through the merges of nested `?:`s
        auto *block = taker->getBlock();
        for (auto depth = 0; depth < 8; ++depth)
        {
            auto *terminator = block->getTerminator();
            if (!terminator || terminator->getNumSuccessors() != 1)
            {
                return nullptr;
            }

            block = terminator->getSuccessor(0);
            if (block == retain->getBlock())
            {
                return retain;
            }
        }

        return nullptr;
    }

    bool OwnershipInferencePass::isImmortalLiteral(mlir::Value value)
    {
        // ...or a value a keeper keeps for good, which is made immortal (ts.MakeImmortal), and a
        // keeper's element
        if (isImmortalGlobalRead(value) || isKeptForGood(value))
        {
            return true;
        }

        auto castOp = rootOf(value).getDefiningOp<mlir_ts::CastOp>();
        if (!castOp || !mlir::isa<mlir_ts::StringType>(castOp.getType()))
        {
            return false;
        }

        // (a number constant printed into a string - `{ v: 3 }` as `{ v: string }` - is a new block, not the literal)
        if (castOp.getIn().getDefiningOp<mlir_ts::ConstantOp>() && !mlir_ts::castToStringAllocates(castOp.getIn().getType()))
        {
            return true;
        }

        // ...or a read of a constant global of a string literal's type (`const PATH = "flame.dds"`,
        // TSLANG 70): it holds that literal, in read-only data, and nothing else
        auto loadOp = castOp.getIn().getDefiningOp<mlir_ts::LoadOp>();
        auto addressOfOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp();
        auto literalType = mlir::dyn_cast<mlir_ts::LiteralType>(castOp.getIn().getType());
        if (!addressOfOp || !literalType || !mlir::isa<mlir_ts::StringType>(literalType.getElementType()))
        {
            return false;
        }

        auto globalOp = mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::GlobalOp>(addressOfOp, addressOfOp.getGlobalNameAttr());
        return globalOp && globalOp.getConstant();
    }

    bool OwnershipInferencePass::isBorrow(mlir::Operation *user, mlir::Value value)
    {
        // a number or a boolean read out of what is asked about (a union's member, seen through its views) owns nothing,
        // whatever is made of it: `print(r)` of a `string | boolean` made its text, taken for a move of `r` (#2842)
        // (a literal's type too, the `1` and the `true` of `c ? "a" : d ? 1 : true`)
        auto type = value.getType();
        if (auto literalType = mlir::dyn_cast<mlir_ts::LiteralType>(type))
        {
            type = literalType.getElementType();
        }

        if (mlir::isa<mlir_ts::BooleanType, mlir_ts::NumberType>(type) || type.isIntOrIndexOrFloat())
        {
            return true;
        }

        // marking a value immortal (a keeper's) reads it; the result is another value, owned by none
        if (mlir::isa<mlir_ts::MakeImmortalOp, mlir_ts::MarkImmortalCellOp>(user))
        {
            return true;
        }

        if (mlir::isa<mlir_ts::PrintOp, mlir_ts::PropertyRefOp, mlir_ts::TakeOutOfFieldOp, mlir_ts::ElementRefOp, mlir_ts::LengthOfOp,
                      mlir_ts::ThisSymbolRefOp, mlir_ts::VirtualSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp,
                      mlir_ts::InterfaceSymbolRefOp, mlir_ts::GetThisOp, mlir_ts::GetMethodOp,
                      mlir_ts::ArithmeticBinaryOp, mlir_ts::LogicalBinaryOp, mlir_ts::StringConcatOp,
                      // `+v`, `-v`, `~v`: a new number of the one read - of a union's member as well (`+o` of a
                      // `Symbol.toPrimitive` giving `string | number` was "a value takes a second reference", #2001)
                      mlir_ts::ArithmeticUnaryOp,
                      mlir_ts::StringResizeOp, mlir_ts::StringLengthOp, mlir_ts::StringCopyOp,
                      // the builtin parseFloat/parseInt read the text into a number: `parseFloat(texts[i])` was
                      // refused under -mm=own as storing a value that borrows texts[]
                      mlir_ts::ParseFloatOp, mlir_ts::ParseIntOp>(user))
        {
            return true;
        }

        // ...and the object an `any` holds, read only to have its fields copied out (MLIRGen's ownCopyObject says so)
        if (mlir::isa<mlir_ts::CastOp>(user) && user->hasAttr(OWN_COPIED_OUT_ATTR_NAME))
        {
            return true;
        }

        // `<Opaque>x`: a raw pointer to it, which owns nothing (spec 92, USER RULING 2026-11-16: Opaque
        // borrows) - what it points at stays its owner's, and is not tracked further
        if (mlir::isa<mlir_ts::CastOp>(user) && mlir::isa<mlir_ts::OpaqueType>(user->getResult(0).getType()))
        {
            return true;
        }

        // an `any` box made of it only to be cast back and read (classifyBorrowingBoxes, spec 92)
        if (mlir::isa<mlir_ts::CastOp>(user) && hasFact(user, OWN_BORROWING_BOX_ATTR_NAME))
        {
            return true;
        }

        // `<{ code: number }>a` of an `any` holding a tuple of numbers: the value is copied out of the box, and nothing
        // of it is kept - the box stays its owner's. (The cast of a box holding `{ code: 7 }`, an s32 field, is one cast
        // for each layout it may hold: each a read so, it was "a second reference" - TSLANG 211)
        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
            castOp && castOp.getIn() == value && mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(value.getType())
            && mlir::isa<mlir_ts::TupleType>(castOp.getType()) && !own_facts::ownsHeap(castOp.getLoc(), castOp.getType()))
        {
            return true;
        }

        // an array a rest parameter is given that borrows its elements (classifyArgumentArrays)
        if (mlir::isa<mlir_ts::CreateArrayOp>(user) && hasFact(user, OWN_BORROWING_ARRAY_ATTR_NAME))
        {
            return true;
        }

        // `assert(c, message)` prints the message when it fails, and keeps it either way
        if (mlir::isa<mlir_ts::AssertOp>(user))
        {
            return true;
        }

        // `s.value`'s place and `Shared.count(s)` read the handle and keep nothing (spec 23.1)
        if (mlir::isa<mlir_ts::SharedValueRefOp, mlir_ts::SharedCountOp>(user))
        {
            return true;
        }

        // `new WeakRef(x)` counts x's header and keeps nothing of it; `w.deref()` reads the WeakRef
        // (spec 84)
        if (mlir::isa<mlir_ts::WeakRefNewOp, mlir_ts::WeakRefDerefOp>(user))
        {
            return true;
        }

        // `Shared.share(v)` sets bits in the headers of what `v` reaches, and keeps nothing
        if (mlir::isa<mlir_ts::MarkSharedOp>(user))
        {
            return true;
        }

        // `--di`'s record of a folded const's value for the debugger: names it, keeps nothing
        if (mlir::isa<mlir_ts::DebugVariableOp>(user))
        {
            return true;
        }

        // a test - `if (d)`, `d?.x`, `typeof u` - asks about the value, and keeps nothing
        if (mlir::isa<mlir_ts::HasValueOp, mlir_ts::GetTypeInfoFromUnionOp, mlir_ts::TypeOfOp,
                      mlir_ts::TypeOfAnyOp, mlir_ts::ActualClassTextOp, mlir_ts::ActualClassValueOp, mlir_ts::ActualClassNumberOp, mlir_ts::InterfaceObjectBoxOp, mlir_ts::IsTupleOfLayoutOp, mlir_ts::AnyCallAdapterOp, mlir_ts::AnyKeysAdapterOp, mlir_ts::IsTypeTagOfOp>(user))
        {
            return true;
        }

        // ...and so does `u instanceof A` (spec 61): the object as an opaque pointer, whose vtable is
        // read for its class's `.instanceOf`, which is called with the pointer as its `this`
        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
            castOp && mlir::isa<mlir_ts::ClassType>(castOp.getIn().getType()) && mlir::isa<mlir_ts::OpaqueType>(castOp.getType()))
        {
            auto pointer = castOp.getResult();
            auto readsVTable = [&](mlir::Value callee) {
                while (callee)
                {
                    auto *def = callee.getDefiningOp();
                    if (auto offsetOp = mlir::dyn_cast_or_null<mlir_ts::VTableOffsetRefOp>(def))
                    {
                        callee = offsetOp->getOperand(0);
                        if (callee == pointer)
                        {
                            return true;
                        }

                        continue;
                    }

                    callee = mlir::isa_and_nonnull<mlir_ts::CastOp>(def) ? def->getOperand(0) : mlir::Value();
                }

                return false;
            };

            auto onlyTested = !pointer.use_empty() && llvm::all_of(pointer.getUsers(), [&](mlir::Operation *pointerUser) {
                if (mlir::isa<mlir_ts::VTableOffsetRefOp>(pointerUser))
                {
                    return true;
                }

                if (!isCall(pointerUser))
                {
                    return false;
                }

                auto args = callArgs(pointerUser);
                return !args.empty() && args.front() == pointer && readsVTable(calleeValue(pointerUser));
            });

            if (onlyTested)
            {
                return true;
            }
        }

        // ...and so does an object seen as the storage it points at, when only its fields are reached
        // through it: each read of one is a place read (checkPlaceRead), as `o.w` straight off the
        // object is. A cast to an object type reads an object literal's fields so (spec 66).
        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
            castOp && mlir::isa<mlir_ts::ObjectType>(castOp.getIn().getType()) && mlir::isa<mlir_ts::RefType>(castOp.getType()))
        {
            auto storage = castOp.getResult();
            return !storage.use_empty() && llvm::all_of(storage.getUsers(), [](mlir::Operation *storageUser) {
                return mlir::isa<mlir_ts::PropertyRefOp>(storageUser);
            });
        }

        // what an `any` holds, cast back out of it (`<F | null>box`, `cl as any as F`, `(<Failed><any>s).code`): the same
        // block, borrowed while what it is cast to is only read - called, tested, its fields read (USER RULING 2026-11-16,
        // an `any` cast back borrows). Taken for a move, the box's release went and nothing released the cast: each box
        // leaked, and the closure it held with it.
        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
            castOp && castOp.getIn() == value && mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(value.getType()) &&
            !mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getType()))
        {
            auto result = castOp.getResult();
            return !result.use_empty() && llvm::all_of(result.getUses(), [&](mlir::OpOperand &use) {
                auto *resultUser = use.getOwner();
                // (a field read out of it: decided as a place read of the box's payload, checkPlaceRead)
                return mlir::isa<mlir_ts::ExtractPropertyOp, mlir_ts::DebugVariableOp>(resultUser) || isBorrow(resultUser, use.get());
            });
        }

        // ...and a class seen as another class (`d instanceof A && d instanceof B` narrows what is narrowed already): the same
        // object, borrowed while the other view of it is only read (#2841)
        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
            castOp && castOp.getIn() == value && mlir::isa<mlir_ts::ClassType>(value.getType()) &&
            mlir::isa<mlir_ts::ClassType>(castOp.getType()))
        {
            auto result = castOp.getResult();
            return !result.use_empty() && llvm::all_of(result.getUses(), [&](mlir::OpOperand &use) {
                return mlir::isa<mlir_ts::DebugVariableOp>(use.getOwner()) || isBorrow(use.getOwner(), use.get());
            });
        }

        // ...and so does a cast to `null` or `undefined`, which holds no block: `--di` records the
        // `r` that `if (r == null)` narrows as one
        // A cast of what owns nothing to what owns nothing (`~v` casts a union's number to an i32 first, #2001) reads it too.
        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user))
        {
            // ...and a string read as a number (`Number(f())`, `+[5]`'s text): the text is parsed, nothing of it kept. A
            // string a call gave was taken for a move by it, "a value takes a second reference" (#2011)
            auto stringParsed = mlir::isa<mlir_ts::StringType>(castOp.getIn().getType())
                                && (mlir::isa<mlir_ts::NumberType>(castOp.getType()) || castOp.getType().isIntOrFloat());
            return mlir::isa<mlir_ts::BooleanType, mlir_ts::NullType, mlir_ts::UndefinedType>(castOp.getType()) ||
                   castOp.getType().isInteger(1) || isBoundForCall(castOp) || stringParsed ||
                   (!ownsHeap(castOp.getIn()) && !ownsHeap(castOp.getResult()));
        }

        if (mlir::isa<mlir_ts::ExtractInterfaceThisOp>(user))
        {
            // (or named for a field taken out of it: takeOutOfField)
            return (!user->use_empty() && llvm::all_of(user->getUsers(), llvm::IsaPred<mlir_ts::TakeOutOfFieldOp>)) || isBoundForCall(user);
        }

        // what an `any` holds, read out of it, and a narrowed name's view of a value (`typeof a === "string"` of a
        // `const a` holding a call's `any`, then `print(a)`): the same block, borrowed while only read (USER RULING
        // 2026-11-16, an `any` cast back borrows). And a union's member read out of it (`f ? f(n) : -1` of an `<F | null>`
        // cast out of an `any`): taken for a move, the box's release went, and each box leaked with the closure it held
        if (mlir::isa<mlir_ts::UnboxOp, mlir_ts::SafeCastOp, mlir_ts::GetValueFromUnionOp>(user))
        {
            auto result = user->getResult(0);
            // (a number or a boolean read out of the box owns nothing, whatever is made of it: `${i}`, #1573)
            if (!ownsHeap(result))
            {
                return true;
            }

            return !result.use_empty() && llvm::all_of(result.getUses(), [&](mlir::OpOperand &use) {
                auto *resultUser = use.getOwner();
                return mlir::isa<mlir_ts::DebugVariableOp>(resultUser) || isBorrow(resultUser, use.get());
            });
        }

        // arguments are borrowed, but one the callee keeps (`__own_params`) is taken; a callee
        // with no facts that keeps one retains it, and that retain is its own error
        if (isCall(user))
        {
            return !isKeptArgument(user, value);
        }

        // ...and so is a tuple made of it only to be given to calls that keep none of it, and that
        // nothing releases: an object literal's method bound to it, read into the object type a
        // parameter is (`applyT(p)`, spec 66)
        if (auto createTupleOp = mlir::dyn_cast<mlir_ts::CreateTupleOp>(user))
        {
            auto tuple = createTupleOp.getResult();
            return !tuple.use_empty() && llvm::all_of(tuple.getUses(), [&](mlir::OpOperand &use) {
                return isCall(use.getOwner()) && !isCalleeOperand(use) && !isKeptArgument(use.getOwner(), tuple);
            });
        }

        // ...and so is a field of a tuple literal built in place (`g(["a" + i, 1])`: a local nothing
        // releases, filled field by field) when the tuple is only read whole into what borrows it -
        // a call that keeps none of it, an array a call borrows. Taken, the value went with the
        // local, which has no release of its own: every such call leaked it.
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == value)
        {
            if (isBorrowedTupleLiteralField(storeOp.getReference()))
            {
                return true;
            }
        }

        // the array being pushed onto is written, not taken; what is inserted is taken
        if (auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(user))
        {
            return pushOp.getOp() == value && !llvm::is_contained(pushOp.getItems(), value);
        }

        if (auto unshiftOp = mlir::dyn_cast<mlir_ts::ArrayUnshiftOp>(user))
        {
            return unshiftOp.getOp() == value && !llvm::is_contained(unshiftOp.getItems(), value);
        }

        if (auto spliceOp = mlir::dyn_cast<mlir_ts::ArraySpliceOp>(user))
        {
            return spliceOp.getOp() == value && !llvm::is_contained(spliceOp.getItems(), value);
        }

        // a declaration that does not own what it holds only reads it
        if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
        {
            return !isOwningVariable(varOp);
        }

        // the box of a closure that borrows what it captures holds a copy that owns nothing; the
        // closure's own uses are the borrow's (walkBorrowed, decideClosures)
        if (mlir::isa<mlir_ts::StoreOp>(user) && hasFact(user, OWN_CAPTURE_BORROW_ATTR_NAME))
        {
            return true;
        }

        // a store through a `ts.New`'d `value_ref` fills its block and keeps nothing of it
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
        {
            return mlir::isa<mlir_ts::ValueRefType>(value.getType()) && storeOp.getReference() == value &&
                   storeOp.getValue() != value;
        }

        return false;
    }

    bool OwnershipInferencePass::isBorrowedTupleLiteralField(mlir::Value fieldRef)
    {
        auto propertyRefOp = fieldRef.getDefiningOp<mlir_ts::PropertyRefOp>();
        auto varOp = propertyRefOp ? propertyRefOp->getOperand(0).getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        // (a tuple's fields have no names; an object literal's do, and is a record of its own: classifyRecords)
        auto tupleType = varOp ? mlir::dyn_cast<mlir_ts::TupleType>(mlir::cast<mlir_ts::RefType>(varOp.getType()).getElementType())
                               : mlir_ts::TupleType();
        if (!tupleType || isOwningVariable(varOp) || varOp.getCaptured().value_or(false) || !varOp.getInitializer() ||
            !varOp.getInitializer().getDefiningOp<mlir_ts::ConstantOp>() ||
            llvm::any_of(tupleType.getFields(), [](mlir_ts::FieldInfo field) { return !!field.id; }))
        {
            return false;
        }

        // rc's retain of the tuple for an array it goes into is that array's count, which an array
        // that borrows its elements drops (classifyArgumentArrays)
        auto readsOnly = [this](mlir::Value read) {
            auto reads = 0;
            auto borrowed = llvm::all_of(read.getUses(), [&](mlir::OpOperand &use) {
                if (mlir::isa<mlir_ts::RetainOp>(use.getOwner()))
                {
                    return true;
                }

                reads++;
                return isBorrow(use.getOwner(), use.get());
            });
            return borrowed && reads > 0;
        };

        auto wholeReads = 0;
        auto onlyBorrowed = llvm::all_of(varOp->getUsers(), [&](mlir::Operation *varUser) {
            if (auto fieldOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(varUser))
            {
                // the literal's fields, each filled once (and MLIRGen's unused read of the old value)
                return llvm::all_of(fieldOp->getUses(), [&](mlir::OpOperand &use) {
                    if (auto fieldStore = mlir::dyn_cast<mlir_ts::StoreOp>(use.getOwner()))
                    {
                        return fieldStore.getReference() == fieldOp.getResult();
                    }

                    auto fieldLoad = mlir::dyn_cast<mlir_ts::LoadOp>(use.getOwner());
                    if (!fieldLoad || fieldLoad->use_empty())
                    {
                        return !!fieldLoad;
                    }

                    // ...or the literal a destructuring takes apart field by field (`const [n, s] = [i, "d" + i]`,
                    // `[x, y] = [2, "z" + i]`): what it reads out of a field is a value that owns nothing, or text the
                    // target borrows while the literal holds it or is given a copy of. Taken for a move into the
                    // literal, the new text in it was given back by nothing (-mm=own, one string a destructuring).
                    wholeReads++;
                    return !own_facts::ownsHeap(fieldLoad.getLoc(), fieldLoad.getType()) ||
                           own_facts::isCopyableString(fieldLoad.getType());
                });
            }

            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(varUser))
            {
                wholeReads++;
                return readsOnly(loadOp.getResult());
            }

            return false;
        });

        return onlyBorrowed && wholeReads > 0;
    }

    bool OwnershipInferencePass::isBoundForCall(mlir::Operation *thisOp)
    {
        if (thisOp->getNumResults() != 1 || !mlir::isa<mlir_ts::OpaqueType>(thisOp->getResult(0).getType()) ||
            thisOp->use_empty())
        {
            return false;
        }

        return llvm::all_of(thisOp->getUses(), [](mlir::OpOperand &use) {
            auto boundOp = mlir::dyn_cast<mlir_ts::CreateBoundFunctionOp>(use.getOwner());
            if (!boundOp || boundOp.getThisVal() != use.get())
            {
                return false;
            }

            return boundOnlyCalled(boundOp.getResult(), 0);
        });
    }

    // A bound function only called: its method and object taken for a call, or - a call of an optional member,
    // `g.return?.(v)`, `g.return(v)` of `return?: ...` - wrapped in an optional, given out of an If, tested and
    // unwrapped for the call. Its object is lent to the call, not moved into a value that outlives it.
    bool OwnershipInferencePass::boundOnlyCalled(mlir::Value bound, int depth)
    {
        if (depth > 6)
        {
            return false;
        }

        return llvm::all_of(bound.getUses(), [&](mlir::OpOperand &use) {
            auto *boundUser = use.getOwner();
            if (mlir::isa<mlir_ts::GetMethodOp, mlir_ts::HasValueOp>(boundUser))
            {
                return true;
            }

            if (mlir::isa<mlir_ts::GetThisOp>(boundUser))
            {
                return llvm::all_of(boundUser->getUsers(), [](mlir::Operation *thisUser) { return isCall(thisUser); });
            }

            if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(boundUser))
            {
                return mlir::isa<mlir_ts::BooleanType>(castOp.getType());
            }

            if (mlir::isa<mlir_ts::OptionalValueOp, mlir_ts::ValueOp>(boundUser))
            {
                return boundOnlyCalled(boundUser->getResult(0), depth + 1);
            }

            if (auto resultOp = mlir::dyn_cast<mlir_ts::ResultOp>(boundUser))
            {
                auto ifOp = mlir::dyn_cast_or_null<mlir_ts::IfOp>(resultOp->getParentOp());
                return ifOp && use.getOperandNumber() < ifOp->getNumResults() &&
                       boundOnlyCalled(ifOp->getResult(use.getOperandNumber()), depth + 1);
            }

            // the If lowered: its result a block argument
            if (auto brOp = mlir::dyn_cast<mlir::cf::BranchOp>(boundUser))
            {
                return boundOnlyCalled(brOp.getDest()->getArgument(use.getOperandNumber()), depth + 1);
            }

            return false;
        });
    }

    bool OwnershipInferencePass::isKeptArgument(mlir::Operation *call, mlir::Value value)
    {
        auto args = callArgs(call);
        return llvm::any_of(ownedParams(call), [&](int32_t index) {
            return static_cast<size_t>(index) < args.size() && args[index] == value;
        });
    }

    // A pure op only --di's records of a const's value use, directly or through more such ops: there
    // for the debugger alone, and without --di dead and erased - the narrowed `a` of `typeof a ==
    // "class" ? 1 : 0`, an Unbox of the `any`. It takes nothing.
    static bool onlyDebugged(mlir::Operation *op, int depth = 0)
    {
        if (depth > 4 || op->getNumResults() == 0 || !mlir::isPure(op))
        {
            return false;
        }

        return llvm::all_of(op->getUsers(), [&](mlir::Operation *user) {
            return mlir::isa<mlir_ts::DebugVariableOp>(user) || onlyDebugged(user, depth + 1);
        });
    }

    bool OwnershipInferencePass::borrowedByLocalLets(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase)
    {
        if (run.localBorrowingLets.empty())
        {
            return true;
        }

        llvm::SmallVector<std::pair<mlir_ts::VariableOp, mlir::Operation *>> lent;
        llvm::SmallVector<mlir::Operation *> ends;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            mlir::Operation *from = nullptr;
            if (auto borrower = localBorrowerGiven(user, used, from))
            {
                lent.push_back({borrower, from});
                return;
            }

            if (mlir::isa<mlir_ts::RetainOp>(user) || onlyDebugged(user))
            {
                return;
            }

            // the const's own release, and whatever takes the value away (a store, a push, a call that keeps it, a
            // merge): the borrow ends there (one that takes rc's retain of it moves it: namedConstValueOf)
            if (mlir::isa<mlir_ts::ReleaseOp>(user) || !isBorrow(user, used))
            {
                ends.push_back(user);
            }
        });

        auto owner = ownerName(value);
        for (auto &[borrower, from] : lent)
        {
            if (!tryBorrow(borrower, ends, owner, toErase, from))
            {
                return false;
            }
        }

        return true;
    }

    bool OwnershipInferencePass::checkValueMoves(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase)
    {
        // a counted value (--own-fallback=count) keeps rc's ops: no move of it is checked or erased
        if ((!dryRun || trialRun) && fn.countedValues.contains(countedUnitOf(value)))
        {
            return false;
        }

        // Nothing to move: a number owns no block, and a string literal is the immortal global,
        // which any number of places may hold. Under --opt, CSE merges identical literals before
        // this pass, so one such value is routinely stored into several places. A read out of a
        // container owns nothing either: checkPlaceRead decides it. Nor does other data nothing
        // owns: an empty optional, a function, a tuple of literals (isConstantData).
        if (!ownsHeap(value) || isImmortalLiteral(value) || isConstantData(value) || placeReadOf(value))
        {
            return true;
        }

        // A temporary's releases are one owner, one release on each way out. Two on one path are
        // two owners: each view rc gave a reference of its own (`use(o); use(o)`, with `o` a
        // folded object literal and `use` taking an interface: two `ts.NewInterface`s of one block).
        if (!checkReleasedOnce(value))
        {
            return false;
        }

        // A `let` that only borrows (classifyLocalBorrowingLets) given this value, a named `const`'s, by its
        // declaration or an assignment: a borrow of the const each time, never a move. The const's release ends it,
        // and so does whatever takes the value (a const moved while the `let` still reads it is refused) (TSLANG 235)
        if (!borrowedByLocalLets(value, toErase))
        {
            return false;
        }

        if (quietly([&] { return movesOf(value, toErase); }))
        {
            return true;
        }

        // Not a move. Every taker a `let` that can borrow, and the temporary's own release the
        // owner that bounds them (spec 2.2, verdict 2) - else the move's error stands.
        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> notReads;
        llvm::SmallVector<mlir::Operation *> releases;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            mlir::Operation *from = nullptr;
            if (mlir::isa<mlir_ts::RetainOp>(user) || onlyDebugged(user) || localBorrowerGiven(user, used, from))
            {
                return;
            }

            if (mlir::isa<mlir_ts::ReleaseOp>(user))
            {
                releases.push_back(user);
            }
            else if (!isBorrow(user, used))
            {
                notReads.push_back({user, used});
            }
        });

        // a merge that only borrows it (movesOf) takes nothing; a field taken out of a record (`let [a, b] =
        // pair()`) is taken by what takes the field
        llvm::SmallVector<mlir::Operation *> takers;
        for (auto [user, used] : notReads)
        {
            if (mlir::isa<mlir_ts::ExtractPropertyOp>(user))
            {
                fieldTakersOf(user, takers);
                continue;
            }

            llvm::SmallVector<BorrowUse> uses;
            if (!borrowsThroughMerge(user, used, value.getDefiningOp(), releases, uses, toErase))
            {
                takers.push_back(user);
            }
        }

        if (!releases.empty() && !takers.empty() &&
            llvm::all_of(takers, [](mlir::Operation *taker) { return !!borrowerOf(taker); }))
        {
            auto owner = ownerName(value);
            auto ok = true;
            for (auto *taker : takers)
            {
                ok = tryBorrow(borrowerOf(taker), releases, owner, toErase) && ok;
            }

            return ok;
        }

        return movesOf(value, toErase);
    }

    bool OwnershipInferencePass::checkReleasedOnce(mlir::Value value)
    {
        llvm::SmallVector<mlir::Operation *> releases;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value) {
            if (mlir::isa<mlir_ts::ReleaseOp>(user))
            {
                releases.push_back(user);
            }
        });

        // a block's argument (a merge, TSLANG 54) is made again each time its block is entered: in a
        // loop, the release at the end of one iteration and the one of the next are of two values
        auto *definition = value.getDefiningOp();
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value); argument && !argument.getOwner()->empty())
        {
            definition = &argument.getOwner()->front();
        }

        for (auto *first : releases)
        {
            for (auto *second : releases)
            {
                if (first != second && reachableAfter(first, second, definition))
                {
                    // the view the second release gives back, where rc took its reference
                    auto *view = second->getOperand(0).getDefiningOp();
                    reportSecondReference(view ? view : second, value);
                    return false;
                }
            }
        }

        return true;
    }

    llvm::SmallVector<mlir::Value, 2> OwnershipInferencePass::mergedValuesOf(mlir::Operation *user, mlir::Value used)
    {
        llvm::SmallVector<mlir::Value, 2> merged;
        if (auto selectOp = mlir::dyn_cast<mlir::arith::SelectOp>(user))
        {
            if (used != selectOp.getCondition())
            {
                merged.push_back(selectOp.getResult());
            }

            return merged;
        }

        auto branchOp = mlir::dyn_cast<mlir::BranchOpInterface>(user);
        if (!branchOp)
        {
            return merged;
        }

        for (auto &operand : user->getOpOperands())
        {
            if (operand.get() != used)
            {
                continue;
            }

            auto argument = branchOp.getSuccessorBlockArgument(operand.getOperandNumber());
            if (!argument)
            {
                return {}; // the branch's own operand - its condition - is not a merge
            }

            merged.push_back(*argument);
        }

        return merged;
    }

    bool OwnershipInferencePass::borrowsThroughMerge(mlir::Operation *user, mlir::Value used, mlir::Operation *definition,
                                                     llvm::ArrayRef<mlir::Operation *> releases,
                                                     llvm::SmallVectorImpl<BorrowUse> &uses,
                                                     llvm::SetVector<mlir::Operation *> &toErase)
    {
        auto merged = mergedValuesOf(user, used);
        if (merged.empty())
        {
            return false;
        }

        llvm::SmallVector<mlir::Operation *, 1> made;
        if (definition)
        {
            made.push_back(definition);
        }

        llvm::SmallVector<mlir_ts::VariableOp> borrowers;
        auto isLet = [&](mlir::Operation *varUser, llvm::ArrayRef<mlir::Operation *>) {
            auto borrower = mlir::isa<mlir_ts::VariableOp>(varUser) ? borrowerOf(varUser) : mlir_ts::VariableOp();
            if (borrower)
            {
                borrowers.push_back(borrower);
            }

            return !!borrower;
        };

        llvm::SmallVector<BorrowUse> found;
        for (auto value : merged)
        {
            // a store, a return, a capture or a retain of the merged value keeps it: the merge is a
            // move, decided as any other taker
            if (walkBorrowed(value, made, found, isLet))
            {
                return false;
            }
        }

        llvm::SmallVector<mlir::Operation *> bookkeeping;
        for (auto borrower : borrowers)
        {
            if (collectBorrowerUses(borrower, borrower.getOperation(), found, bookkeeping))
            {
                return false;
            }
        }

        for (auto *release : releases)
        {
            for (auto &use : found)
            {
                if (reachableAfter(release, use.op, use.kills))
                {
                    return false;
                }
            }
        }

        uses.append(found.begin(), found.end());
        for (auto *op : bookkeeping)
        {
            toErase.insert(op);
            if (mlir::isa<mlir_ts::RetainSlotOp>(op))
            {
                run.mergeBorrowRetains.insert(op);
            }
        }

        return true;
    }

    bool OwnershipInferencePass::fieldOnlyRead(mlir::Operation *extract, llvm::SmallVectorImpl<mlir::Operation *> &reads)
    {
        auto onlyRead = true;
        if (holdsNoBlock(extract->getResult(0)))
        {
            reads.push_back(extract);
            return true;
        }

        // ...and through a merge of branches that is only read: `o?.v == "x"` merges the field with
        // undefined, and what reads the merge reads the field
        llvm::SmallVector<mlir::Value> values{extract->getResult(0)};
        llvm::SmallPtrSet<mlir::Value, 4> seen{extract->getResult(0)};
        while (!values.empty() && onlyRead)
        {
            forEachUse(values.pop_back_val(), [&](mlir::Operation *user, mlir::Value used) {
                if (mlir::isa<mlir_ts::ExtractPropertyOp>(user))
                {
                    onlyRead = fieldOnlyRead(user, reads) && onlyRead;
                    return;
                }

                // an element of an array that borrows it (a rest argument, `console.log(pair().value)`,
                // classifyArgumentArrays; or a local array literal, classifyLocalBorrowingArrays): rc's
                // retain for it is gone, and what uses the array reads the field
                if (mlir::isa<mlir_ts::RetainOp>(user) && run.fieldBorrowRetains.contains(user))
                {
                    return;
                }

                if (mlir::isa<mlir_ts::CreateArrayOp>(user) && hasFact(user, OWN_BORROWING_ARRAY_ATTR_NAME))
                {
                    reads.push_back(user);
                    forEachUse(user->getResult(0), [&](mlir::Operation *arrayUser, mlir::Value) { reads.push_back(arrayUser); });
                    if (auto found = run.arrayElementUses.find(user); found != run.arrayElementUses.end())
                    {
                        for (auto &use : found->second)
                        {
                            reads.push_back(use.op);
                        }
                    }

                    return;
                }

                auto merged = mergedValuesOf(user, used);
                if (!merged.empty())
                {
                    reads.push_back(user);
                    for (auto value : merged)
                    {
                        if (seen.insert(value).second)
                        {
                            values.push_back(value);
                        }
                    }

                    return;
                }

                if (!isBorrow(user, used))
                {
                    onlyRead = false;
                    return;
                }

                reads.push_back(user);
            });
        }

        return onlyRead;
    }

    void OwnershipInferencePass::fieldTakersOf(mlir::Operation *extract, llvm::SmallVectorImpl<mlir::Operation *> &takers)
    {
        // a number taken out takes nothing of the record: `print(h.dist)` converts it to a string
        if (holdsNoBlock(extract->getResult(0)))
        {
            return;
        }

        forEachUse(extract->getResult(0), [&](mlir::Operation *user, mlir::Value used) {
            if (mlir::isa<mlir_ts::ExtractPropertyOp>(user))
            {
                fieldTakersOf(user, takers);
            }
            else if (!mlir::isa<mlir_ts::RetainOp>(user) && !isBorrow(user, used))
            {
                takers.push_back(user);
            }
        });
    }

    bool OwnershipInferencePass::movesOf(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase)
    {
        llvm::SmallVector<mlir::Operation *> takers;
        llvm::SmallVector<mlir::Operation *> releases;
        llvm::SmallVector<mlir::Operation *> reads;
        llvm::DenseMap<mlir::Operation *, mlir::Value> readOf;
        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> merges;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            // nor --di's record of a const's value: it names the value to the debugger and reads
            // nothing, so it is no use after a move either (`const s: Sized | null = b`)
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::DebugVariableOp>(user) || onlyDebugged(user))
            {
                return;
            }

            llvm::SmallVector<mlir::Operation *> fieldReads;
            mlir::Operation *from = nullptr;
            if (mlir::isa<mlir_ts::ReleaseOp>(user))
            {
                releases.push_back(user);
            }
            // given to a `let` that only borrows it (borrowedByLocalLets bounded its uses): a read, not a taker
            else if (localBorrowerGiven(user, used, from) || declaresParameterBorrower(user, used))
            {
                reads.push_back(user);
            }
            else if (isBorrow(user, used))
            {
                reads.push_back(user);
                readOf.try_emplace(user, used);
            }
            else if (mlir::isa<mlir_ts::ExtractPropertyOp>(user) && fieldOnlyRead(user, fieldReads))
            {
                reads.push_back(user);
                reads.append(fieldReads.begin(), fieldReads.end());
            }
            else if (!mergedValuesOf(user, used).empty())
            {
                merges.push_back({user, used});
            }
            else
            {
                takers.push_back(user);
            }
        });

        // a block's argument (a merge, TSLANG 54) is made where its block starts, each time it is
        // entered: a move of it in that loop's body is of that iteration's value
        auto *definition = value.getDefiningOp();
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value); argument && !argument.getOwner()->empty())
        {
            definition = &argument.getOwner()->front();
        }

        // `c ? h : h2` that is only read borrows `h` and `h2`, and in a loop moves neither. What
        // reads the merged value reads this one, so each such read can be a use after a move of
        // it like any other.
        for (auto [merge, used] : merges)
        {
            llvm::SmallVector<BorrowUse> uses;
            if (!borrowsThroughMerge(merge, used, definition, releases, uses, toErase))
            {
                takers.push_back(merge);
                continue;
            }

            reads.push_back(merge);
            for (auto &use : uses)
            {
                reads.push_back(use.op);
            }
        }

        auto name = describe(value);
        llvm::SmallVector<mlir::Operation *> moved;
        for (auto *taker : takers)
        {
            if (takerLoops(taker, definition))
            {
                reportMovedInLoop(taker, name);
                return false;
            }

            llvm::SmallVector<mlir::Operation *, 1> made;
            if (definition)
            {
                made.push_back(definition);
            }

            // the call that keeps it, given it again through another operand
            if (auto *again = callGivenAgain(taker, value, {value}))
            {
                reportUseAfterMove(again, taker, name);
                return false;
            }

            for (auto *use : llvm::concat<mlir::Operation *const>(takers, reads))
            {
                if (use != taker && reachableAfter(taker, use, definition))
                {
                    // a read through the new owner, while it holds the value (spec 29)
                    if (auto found = readOf.find(use);
                        found != readOf.end() && readsThroughOwner(taker, found->second, use, made))
                    {
                        continue;
                    }

                    reportUseAfterMove(use, taker, name);
                    return false;
                }
            }

            if (releases.empty())
            {
                continue; // rc handed the taker the value's own reference: nothing to cancel
            }

            if (!takerAcquires(taker, value))
            {
                reportSecondReference(taker, value);
                return false;
            }

            // moved into a merge: rc's retain of the merged value is the reference it moves into
            if (auto *mergeRetain = mergeRetainOf(taker, value))
            {
                moved.push_back(mergeRetain);
            }

            // ...or into a select of two fresh values, which releases the one it did not select
            if (auto *selectRetain = selectRetainOf(taker, value))
            {
                moved.push_back(selectRetain);
                run.selectMoves.insert(taker);
            }

            auto *acquire = acquirePoint(taker, value);
            for (auto *release : releases)
            {
                if (!reachableAfter(acquire, release, definition))
                {
                    continue;
                }

                // moved on some ways only: on the others it must be empty (TSLANG 49) - or moved by
                // another taker: `if (c) this.a.push(node); else this.b.push(node);` reaches the
                // release only past one move or the other (TSLANG 69)
                // ...or, moved by this one taker, released on the edges that did not move it (TSLANG 81):
                // `const c = new C(); if (c.read()) this.items.push(c);`
                // ...a branch that hands the value to its merge on one of its edges only (`return c ? s : "";`, the
                // block of the side that names it folded away) is before the release on every way, and did not move it
                // on the other edge (#2643)
                auto onSomeEdges = acquire == taker && movesOnSomeEdges(taker, value);
                if ((onSomeEdges || !dominance->properlyDominates(acquire, release)) &&
                    !emptyWhereNotMoved(value, definition, acquire, release) &&
                    !(definition && takers.size() > 1 && !reachableAfter(definition, release, takers) &&
                      llvm::none_of(takers, [&](mlir::Operation *other) { return movesOnSomeEdges(other, value); })) &&
                    !valueUnmovedEdges(value, definition, movesOf(takers, value), release))
                {
                    reportMovedOnSomePaths(taker, release, name);
                    return false;
                }

                moved.push_back(release);
            }
        }

        for (auto *taker : takers)
        {
            markBoundMethodsTaking(taker, value);
        }

        toErase.insert(moved.begin(), moved.end());
        return true;
    }

    mlir::Operation *OwnershipInferencePass::callGivenAgain(mlir::Operation *taker, mlir::Value moved, llvm::ArrayRef<mlir::Value> sources)
    {
        // an array literal that owns its elements, or a push, takes every item it is given: the value
        // as a second item (`[n, n]`, `a.push(n, n)`) is a second owner, and the array would free it
        // twice (fuzz 953312)
        auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(taker);
        if (pushOp || (mlir::isa<mlir_ts::CreateArrayOp>(taker) && !hasFact(taker, OWN_BORROWING_ARRAY_ATTR_NAME)))
        {
            auto items = pushOp ? mlir::ValueRange(pushOp.getItems()) : mlir::ValueRange(taker->getOperands());
            auto movedRoot = rootOf(moved);
            auto skipped = false;
            for (auto item : items)
            {
                if (!skipped && rootOf(item) == movedRoot)
                {
                    skipped = true;
                    continue;
                }

                for (auto source : sources)
                {
                    if (derivedFrom(source).contains(item))
                    {
                        return taker;
                    }
                }
            }

            return nullptr;
        }

        if (!isCall(taker) || ownedParams(taker).empty())
        {
            return nullptr;
        }

        auto args = callArgs(taker);
        auto kept = ownedParams(taker);
        auto movedRoot = rootOf(moved);
        // one kept position is the move itself; the value at a second one (`f(n, n)` with both
        // kept) is a second owner, a use after the first move like any other operand
        auto skipped = false;
        for (auto &operand : taker->getOpOperands())
        {
            // the moved argument itself, where the callee keeps it
            auto number = operand.getOperandNumber();
            if (!skipped && !args.empty() && number >= args.getBeginOperandIndex() &&
                number < args.getBeginOperandIndex() + args.size() &&
                llvm::is_contained(kept, static_cast<int32_t>(number - args.getBeginOperandIndex())) &&
                rootOf(operand.get()) == movedRoot)
            {
                skipped = true;
                continue;
            }

            for (auto source : sources)
            {
                if (derivedFrom(source).contains(operand.get()))
                {
                    return taker;
                }
            }
        }

        return nullptr;
    }

    bool OwnershipInferencePass::takerLoops(mlir::Operation *taker, mlir::Operation *definition)
    {
        auto &body = getFunction().getFunctionBody();
        auto *top = body.findAncestorOpInRegion(*taker);
        if (!top)
        {
            return true;
        }

        auto *kill = definition ? body.findAncestorOpInRegion(*definition) : nullptr;
        llvm::SmallPtrSet<mlir::Block *, 16> seen;
        llvm::SmallVector<mlir::Block *> work(top->getBlock()->getSuccessors().begin(),
                                               top->getBlock()->getSuccessors().end());
        while (!work.empty())
        {
            auto *block = work.pop_back_val();
            if (!seen.insert(block).second)
            {
                continue;
            }

            // the value is made again before the taker runs again - a merge (a block's argument,
            // whose definition is its block's first op) made on entering the taker's block, even
            // when that first op is the taker itself (`const s = c ? t0 : t1` in a loop, TSLANG 58)
            if (kill && kill->getBlock() == block &&
                (block != top->getBlock() || kill == top || kill->isBeforeInBlock(top)))
            {
                continue;
            }

            if (block == top->getBlock())
            {
                return true;
            }

            work.append(block->getSuccessors().begin(), block->getSuccessors().end());
        }

        return false;
    }

    bool OwnershipInferencePass::reachableAfter(mlir::Operation *from, mlir::Operation *to, mlir::Operation *kill)
    {
        return reachableAfter(from, to, kill ? llvm::ArrayRef<mlir::Operation *>(kill) : llvm::ArrayRef<mlir::Operation *>());
    }

    bool OwnershipInferencePass::orderedInBody(mlir::Operation *from, mlir::Operation *to)
    {
        auto &body = getFunction().getFunctionBody();
        from = body.findAncestorOpInRegion(*from);
        to = body.findAncestorOpInRegion(*to);
        return from && to && from != to;
    }

    bool OwnershipInferencePass::reachableAfter(mlir::Operation *from, mlir::Operation *to, llvm::ArrayRef<mlir::Operation *> kills)
    {
        if (llvm::is_contained(kills, to))
        {
            return false;
        }

        auto &body = getFunction().getFunctionBody();
        from = body.findAncestorOpInRegion(*from);
        to = body.findAncestorOpInRegion(*to);
        llvm::SmallVector<mlir::Operation *, 4> killAt;
        for (auto *kill : kills)
        {
            if (auto *top = body.findAncestorOpInRegion(*kill))
            {
                killAt.push_back(top);
            }
        }

        if (!from || !to)
        {
            return true;
        }

        if (from == to)
        {
            // Two distinct ops that share one ancestor statement: the order inside it is not
            // known here, and "reachable" can only turn a program into an error.
            return true;
        }

        // is there a kill in `block` after `after` (from its start when null) and before `before`
        // (to its end when null)?
        auto killsIn = [&](mlir::Block *block, mlir::Operation *after, mlir::Operation *before) {
            return llvm::any_of(killAt, [&](mlir::Operation *kill) {
                return kill->getBlock() == block && (!after || after->isBeforeInBlock(kill)) &&
                       (!before || kill->isBeforeInBlock(before));
            });
        };

        auto *fromBlock = from->getBlock();
        auto *toBlock = to->getBlock();
        if (fromBlock == toBlock && from->isBeforeInBlock(to))
        {
            return !killsIn(fromBlock, from, to);
        }

        // every way out of this block runs a kill first
        if (killsIn(fromBlock, from, nullptr))
        {
            return false;
        }

        // (the body's blocks a path from this one enters - past no block a kill is in - computed once per run, for no
        // kill and for the kills in one block; where in a block a kill is matters only in the block `to` is in. A search
        // per pair was most of the time of a function with hundreds of counted reads, #1384)
        if (fromBlock->getParent() == &body && toBlock->getParent() == &body)
        {
            if (fn.blockIndex.empty())
            {
                for (auto &block : body)
                {
                    fn.blockIndex.try_emplace(&block, fn.blockIndex.size());
                }

                fn.successorsOf.assign(fn.blockIndex.size(), {});
                for (auto &block : body)
                {
                    auto &successors = fn.successorsOf[fn.blockIndex.lookup(&block)];
                    for (auto *successor : block.getSuccessors())
                    {
                        if (auto index = fn.blockIndex.find(successor); index != fn.blockIndex.end())
                        {
                            successors.push_back(index->second);
                        }
                    }
                }
            }

            // (each answer read at once: a later search may move the map's entries)
            auto entered = [&](mlir::Block *start, mlir::Block *killBlock) -> llvm::BitVector & {
                auto [found, inserted] = fn.reachableFrom.try_emplace({start, killBlock});
                if (inserted)
                {
                    found->second.resize(fn.blockIndex.size());
                    auto &reached = found->second;
                    auto killIndex = killBlock ? fn.blockIndex.find(killBlock) : fn.blockIndex.end();
                    auto stopsAt = killIndex == fn.blockIndex.end() ? fn.blockIndex.size() : killIndex->second;
                    llvm::SmallVector<unsigned> pending;
                    pending.append(fn.successorsOf[fn.blockIndex.lookup(start)]);
                    while (!pending.empty())
                    {
                        auto index = pending.pop_back_val();
                        if (reached.test(index))
                        {
                            continue;
                        }

                        reached.set(index);
                        if (index != stopsAt)
                        {
                            pending.append(fn.successorsOf[index]);
                        }
                    }
                }

                return found->second;
            };
            auto enters = [&](mlir::Block *killBlock) -> llvm::BitVector & { return entered(fromBlock, killBlock); };

            auto index = fn.blockIndex.find(toBlock);
            if (index != fn.blockIndex.end())
            {
                // (kills only take paths away: not entered with none, not entered with them)
                if (!enters(nullptr).test(index->second))
                {
                    return false;
                }

                // (the kills in one block: they matter only on a path that passes that block on its way to `to` -
                // one the block is entered by from here, and that leads on to `to` - else it is as with none; a
                // search with the kills only for those)
                auto *killBlock = killAt.empty() ? nullptr : killAt.front()->getBlock();
                if (llvm::all_of(killAt, [&](mlir::Operation *kill) { return kill->getBlock() == killBlock; }))
                {
                    auto passed = [&]() {
                        if (!killBlock || killBlock == toBlock)
                        {
                            return false;
                        }

                        auto killIndex = fn.blockIndex.find(killBlock);
                        if (killIndex == fn.blockIndex.end())
                        {
                            return true;
                        }

                        return (killBlock == fromBlock || enters(nullptr).test(killIndex->second)) &&
                               entered(killBlock, nullptr).test(index->second);
                    };
                    return (!passed() || enters(killBlock).test(index->second)) && !killsIn(toBlock, nullptr, to);
                }
            }
        }

        llvm::SmallPtrSet<mlir::Block *, 16> seen;
        llvm::SmallVector<mlir::Block *> work(fromBlock->getSuccessors().begin(), fromBlock->getSuccessors().end());
        while (!work.empty())
        {
            auto *block = work.pop_back_val();
            if (!seen.insert(block).second)
            {
                continue;
            }

            if (block == toBlock && !killsIn(block, nullptr, to))
            {
                return true;
            }

            if (killsIn(block, nullptr, nullptr))
            {
                continue;
            }

            work.append(block->getSuccessors().begin(), block->getSuccessors().end());
        }

        return false;
    }

    mlir::Operation *OwnershipInferencePass::takerOf(mlir::Operation *retain, mlir::Value value)
    {
        // a `let`'s read stored into a field of a record: the record's retain (or its owning local's
        // `ts.RetainSlot`) acquires it, and the store is where it moves (recordSlotLoads)
        if (auto *store = recordStoreOf(retain, value))
        {
            return store;
        }

        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(retain))
        {
            // an owned local hoisted in front of a TryOp (allocateScopeOwnedVarsOutsideOfOperation)
            // is declared with no value and given it by the store right before the retain: that
            // store is the move, not the declaration, which ran before the value was made
            auto varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
            auto storeOp = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(retain->getPrevNode());
            if (varOp && !varOp.getInitializer() && storeOp && storeOp.getReference() == retainSlotOp.getSlot() &&
                storeOp.getValue() == value)
            {
                return storeOp;
            }

            return retainSlotOp.getSlot().getDefiningOp();
        }

        // a call that keeps the argument: rc's retain for it is in the callee
        if (isCall(retain))
        {
            return retain;
        }

        mlir::Operation *taker = nullptr;
        auto several = false;
        forEachUse(value, [&](mlir::Operation *user, mlir::Value used) {
            if (mlir::isa<mlir_ts::RetainOp>(user) || isBorrow(user, used))
            {
                return;
            }

            several = several || taker;
            taker = user;
        });

        // rc retained this read and hands the receiver the next read of the same place
        if (!taker && !several)
        {
            if (auto twin = twinReadAfter(retain, value))
            {
                return takerOf(retain, twin);
            }
        }

        return several ? nullptr : taker; // two takers of one read: not a move this phase proves
    }

    mlir::Operation *OwnershipInferencePass::soleUser(mlir::Value value)
    {
        mlir::Operation *found = nullptr;
        for (auto *user : value.getUsers())
        {
            if (mlir::isa<mlir_ts::DebugVariableOp>(user))
            {
                continue;
            }

            if (found)
            {
                return nullptr;
            }

            found = user;
        }

        return found;
    }

    mlir::Value OwnershipInferencePass::twinReadAfter(mlir::Operation *retain, mlir::Value value)
    {
        auto first = value.getDefiningOp<mlir_ts::LoadOp>();
        if (!first || !mlir::isa<mlir_ts::RetainOp>(retain) || soleUser(value) != retain || retain->getBlock() != first->getBlock())
        {
            return {};
        }

        auto place = first.getReference();
        for (auto *op = retain->getNextNode(); op; op = op->getNextNode())
        {
            if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(op); loadOp && loadOp.getReference() == place)
            {
                return loadOp.getResult();
            }

            // anything else given the place may write through it - a store, a push - and a call may
            // write anything
            if (llvm::is_contained(op->getOperands(), place) || isCall(op))
            {
                return {};
            }
        }

        return {};
    }

    bool OwnershipInferencePass::unmovedInHandler(mlir::Operation *acquire, mlir::Operation *taker, mlir::Operation *release,
                                                  llvm::ArrayRef<mlir::Operation *> kills)
    {
        if (acquire == taker || !handlerBlocks().contains(release->getBlock()))
        {
            return false;
        }

        return !reachableAfter(taker, release, kills) && !reachableAfter(release, taker, llvm::ArrayRef<mlir::Operation *>());
    }

    bool OwnershipInferencePass::checkSlotMove(mlir::Operation *retain, mlir::Value value, mlir_ts::LoadOp load,
                       llvm::SetVector<mlir::Operation *> &toErase, bool placeReleases)
    {
        auto slot = load.getReference();
        auto varOp = slot.getDefiningOp<mlir_ts::VariableOp>();
        auto name = varName(varOp);

        auto *taker = takerOf(retain, value);
        if (!taker)
        {
            reportSecondReference(retain);
            return false;
        }

        // a `let` given borrows (TSLANG 56) - a parameter's local given a field's or an element's value
        // on another path - holds no value of its own to move: the move made the function keep the
        // argument, and the borrowed value it was given elsewhere was then released and the argument
        // lost (fuzz 949146). Only an assignment the move comes before, and never after, leaves the
        // value moved its own: a swap (`[data, this.data] = [this.data, data]`, spec 77) takes the
        // field's value after the local's is moved into it.
        if (varOp && borrowsOnly(varOp))
        {
            auto movedFirst = llvm::all_of(slotAssignments(slot), [&](mlir::Operation *assignment) {
                llvm::ArrayRef<mlir::Operation *> none;
                return reachableAfter(taker, assignment, none) && !reachableAfter(assignment, taker, none);
            });
            if (!movedFirst)
            {
                reportMovedBorrowingLet(taker, name);
                return false;
            }
        }

        auto assignments = slotAssignments(slot);
        llvm::SmallVector<mlir::Operation *> kills(assignments.begin(), assignments.end());
        if (varOp)
        {
            kills.push_back(varOp);
        }

        // the move's own read, met again around a loop the slot was declared outside of
        if (reachableAfter(taker, load, kills))
        {
            reportMovedInLoop(taker, name);
            return false;
        }

        // the slot given another value on some path between the move's read and its taker - inside
        // the call's own argument list, `f(n, (n = mk(7), 0))`, on one arm of it, `f(n, c ? (n =
        // mk(7), 0) : 0)`: the assignment's release frees what the read holds before the callee takes
        // it, so the assignment is a use of the slot after the move. The taker may be an assignment
        // of the slot itself (`n = n`): it is the destination, not between. A read and a taker
        // reachableAfter cannot order (one statement kept as a region, or outside the body) refuse.
        {
            llvm::SmallVector<mlir::Operation *, 2> readAgain{load.getOperation()};
            if (varOp)
            {
                readAgain.push_back(varOp);
            }

            for (auto *assignment : assignments)
            {
                if (assignment != taker && reachableAfter(load, assignment, varOp) &&
                    reachableAfter(assignment, taker, readAgain))
                {
                    reportUseAfterMove(assignment, taker, name);
                    return false;
                }
            }

            llvm::SmallVector<mlir::Operation *> killsBetween(kills);
            llvm::erase(killsBetween, taker);
            if (!orderedInBody(load, taker) || !reachableAfter(load, taker, killsBetween))
            {
                reportUseAfterMove(taker, taker, name);
                return false;
            }
        }

        // the call that keeps it, given the slot's value again through another operand: a read of
        // the slot that reaches the call without crossing an assignment of it (not one made before
        // an assignment gave the slot its current value, `const arr = [n]; n = mk(5); f(n, arr)`);
        // since the move's own read reaches the call so too, such a read holds the moved value
        llvm::SmallVector<mlir::Value> slotReads;
        for (auto *user : slot.getUsers())
        {
            if (auto readOp = mlir::dyn_cast<mlir_ts::LoadOp>(user); readOp && reachableAfter(readOp, taker, kills))
            {
                slotReads.push_back(readOp.getResult());
            }
        }

        if (auto *again = callGivenAgain(taker, value, slotReads))
        {
            reportUseAfterMove(again, taker, name);
            return false;
        }

        // Every read of the slot is a use of `a`, and so is every use of what a read returned: a
        // `const b = a` is folded into its load, so `b.x` after the move reads the moved value
        // through a load that came before it. A read through the new owner, while it holds the
        // value, is not such a use (spec 29).
        auto throughOwner = [&](mlir::Operation *user, mlir::Value used) {
            return readsThroughOwner(taker, used, user, kills);
        };

        for (auto *use : slot.getUsers())
        {
            // (a catch variable's slot emptied after a release is that release's: isSlotClear)
            if (mlir::isa<mlir_ts::ReleaseSlotOp>(use) || isSlotClear(use, slot))
            {
                continue;
            }

            if (use != load.getOperation() && reachableAfter(taker, use, kills))
            {
                auto readOp = mlir::dyn_cast<mlir_ts::LoadOp>(use);
                if (!readOp || !onlyReadThroughOwner(readOp.getResult(), throughOwner))
                {
                    reportUseAfterMove(use, taker, name);
                    return false;
                }

                continue;
            }

            if (auto readOp = mlir::dyn_cast<mlir_ts::LoadOp>(use))
            {
                if (auto *late = readUsedAfter(readOp, retain, taker, varOp, throughOwner))
                {
                    reportUseAfterMove(late, taker, name);
                    return false;
                }
            }
        }

        auto *acquire = mlir::isa<mlir_ts::RetainSlotOp>(retain) ? taker : retain;
        llvm::SmallVector<mlir::Operation *> moved;
        mlir::Operation *clearAfter = nullptr;
        std::optional<llvm::SmallPtrSet<mlir::Block *, 8>> handler;
        for (auto *use : slot.getUsers())
        {
            if (!mlir::isa<mlir_ts::ReleaseSlotOp>(use) || !reachableAfter(acquire, use, kills))
            {
                continue;
            }

            // a release that one path reaches holding the moved value and another holding a new
            // one an assignment after the move stored: there is no single answer for it
            auto someMoved = !dominance->properlyDominates(acquire, use);
            for (auto *assignment : assignments)
            {
                llvm::SmallVector<mlir::Operation *, 2> movedAgain{load.getOperation()};
                if (varOp)
                {
                    movedAgain.push_back(varOp);
                }

                someMoved = someMoved ||
                            (reachableAfter(acquire, assignment, varOp) && reachableAfter(assignment, use, movedAgain));
            }

            if (someMoved)
            {
                // ...a catch variable's release that every way from the move reaches past a store emptying the
                // slot (isSlotClear: `throw x` empties it, then the clause's unwind cleanup releases it again):
                // it frees nothing there, and stays for the ways that did not move the value
                if (varOp && varOp->hasAttr(CAUGHT_VALUE_ATTR_NAME))
                {
                    llvm::SmallVector<mlir::Operation *> clears;
                    for (auto *user : slot.getUsers())
                    {
                        if (isSlotClear(user, slot))
                        {
                            clears.push_back(user);
                        }
                    }

                    if (!clears.empty() && !reachableAfter(acquire, use, clears))
                    {
                        continue;
                    }
                }

                // ...the scope's release on the unwind leg, reached from before the move and after
                // it: the slot is emptied at the move, and the release stays for the paths that
                // did not move it
                if (placeReleases)
                {
                    // (the move a throw: a `catch` around it goes on to the release, in a handler or not, and the
                    // slot is emptied at the read, as nothing comes back from the throw - one place for every
                    // release the throw reaches)
                    if (auto *after = clearsAtThrow(varOp, load, acquire, taker))
                    {
                        clearAfter = after;
                        continue;
                    }

                    if (!handler)
                    {
                        handler = handlerBlocks();
                    }

                    if (auto *after = clearsOnUnwind(varOp, load, acquire, taker, use, *handler))
                    {
                        clearAfter = after;
                        continue;
                    }
                }

                // ...but the paths that did not move it can release it before they join the
                // others (spec 30)
                if (placeReleases && placeOnUnmovedEdges(varOp, acquire, retain, taker, assignments, toErase))
                {
                    // (until the move the frame holds it here too, see below)
                    auto index = -1;
                    if (varOp && varOp.getInitializer() && isOwningVariable(varOp) && !isParameterSlot(varOp, index))
                    {
                        setAttrTracked(taker, OWN_KEPT_PARAM_TAKER_ATTR_NAME);
                        setAttrTracked(varOp, OWN_MOVED_LOCAL_ATTR_NAME);
                    }

                    markBoundMethodsTaking(taker, value);
                    return true;
                }

                // ...or no path reaching it ever moves the value: the scope's release in a handler
                // that the paths between the read and its taker unwind to (`return s` inside a
                // `using` block, whose dispose comes in between). The read becomes the move, so on
                // those paths the slot still holds the value and the handler frees it (spec 95)
                if (placeReleases && unmovedInHandler(acquire, taker, use, kills))
                {
                    continue;
                }

                // ...or the local is moved on several paths and not on another (`if (a) r.push(c); else if (b)
                // q.push(c);`, #2862): it is emptied where it is moved, and its releases stay, which free what is
                // still in it
                if (auto *after = placeReleases ? clearsAtMove(varOp, load, acquire, taker) : nullptr)
                {
                    clearAfter = after;
                    continue;
                }

                reportMovedOnSomePaths(taker, use, name, placeReleases ? joinedUse : nullptr);
                return false;
            }

            moved.push_back(use);
        }

        if (clearAfter)
        {
            run.slotClears.push_back({slot, clearAfter});
        }

        // a local that owns its value, moved here, and nowhere given back any more: until the move the frame holds it,
        // which UnwindReleasePass gives back when a call before the move throws (#2606). Every move of it is marked, the
        // local where one leaves it so
        auto parameterIndex = -1;
        if (varOp && varOp.getInitializer() && isOwningVariable(varOp) && !isParameterSlot(varOp, parameterIndex))
        {
            setAttrTracked(taker, OWN_KEPT_PARAM_TAKER_ATTR_NAME);
            if (!clearAfter && !moved.empty())
            {
                setAttrTracked(varOp, OWN_MOVED_LOCAL_ATTR_NAME);
            }
        }

        markBoundMethodsTaking(taker, value);
        toErase.insert(moved.begin(), moved.end());
        return true;
    }

} // namespace own_inference
