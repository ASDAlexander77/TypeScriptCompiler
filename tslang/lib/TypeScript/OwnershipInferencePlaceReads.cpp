// OwnershipInferencePass (see OwnershipInferencePass.h): reads out of containers (spec 2.3,
// phase 3) - handle reads, the chain from a read to its roots, and what may drop it.

#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

namespace own_inference
{

    // Is what a value of this type holds reached only through a type descriptor - a tagged union's
    // payload, a closure's capture box - which under own has no retain routine to give it an owner
    // (OwnershipRoutineLogic::canCountRetainOf, which this follows)
    bool OwnershipInferencePass::reachedThroughDescriptor(mlir::Type typeIn)
    {
        auto type = MLIRTypeHelper::stripValueType(typeIn);
        if (mlir::isa<mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(type))
        {
            return true;
        }

        if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
        {
            auto loc = mlir::UnknownLoc::get(unionType.getContext());
            MLIRTypeHelper mth(unionType.getContext(), CompileOptions());
            mlir::Type baseType;
            return mth.isUnionTypeNeedsTag(loc, unionType, baseType) ? own_facts::ownsHeap(loc, unionType)
                                                                     : reachedThroughDescriptor(baseType);
        }

        if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
        {
            return reachedThroughDescriptor(optionalType.getElementType());
        }

        // a record held inline (a tuple, a @value value), or the storage of a class or object instance
        // (resultHoldsDescriptorField): the same fields canCountRetainOf walks
        MLIRTypeHelper mth(type.getContext(), CompileOptions());
        return llvm::any_of(mth.getOwnershipFieldTypes(type), [](mlir::Type fieldType) { return reachedThroughDescriptor(fieldType); });
    }

    mlir::Operation *OwnershipInferencePass::methodValueOf(mlir::Value value)
    {
        while (auto castOp = value ? value.getDefiningOp<mlir_ts::CastOp>() : mlir_ts::CastOp())
        {
            value = castOp.getIn();
        }

        auto *def = value ? value.getDefiningOp() : nullptr;
        // ...or a method read through an interface (`ig.get`, not a field: its result is the bound method, not a ref)
        if (auto interfaceSymbolRefOp = mlir::dyn_cast_or_null<mlir_ts::InterfaceSymbolRefOp>(def))
        {
            return mlir::isa<mlir_ts::BoundFunctionType>(interfaceSymbolRefOp.getType()) ? def : nullptr;
        }

        // ...or a function read out of an interface's function-typed property bound to the interface's object (`o.fn`,
        // `HasFn { fn: () => number }`): its `this` is the object, as a method's
        if (auto boundOp = mlir::dyn_cast_or_null<mlir_ts::CreateBoundFunctionOp>(def))
        {
            return boundOp.getThisVal().getDefiningOp<mlir_ts::ExtractInterfaceThisOp>() ? def : nullptr;
        }

        return mlir::isa_and_nonnull<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(def) && isView(def) ? def : nullptr;
    }

    bool OwnershipInferencePass::holdsDescriptorField(mlir::Type objectType)
    {
        if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(objectType))
        {
            return reachedThroughDescriptor(classType.getStorageType());
        }

        if (auto objType = mlir::dyn_cast<mlir_ts::ObjectType>(objectType))
        {
            return reachedThroughDescriptor(objType.getStorageType());
        }

        return false;
    }

    bool OwnershipInferencePass::classMayHoldDescriptorField(mlir::ModuleOp module, mlir_ts::ClassType classType)
    {
        // the class, and each class of this module it extends or that extends it, at any depth
        // (CLASS_BASES_ATTR_NAME): its object may be any of the subclasses, its fields include the bases'
        llvm::SmallVector<mlir_ts::ClassType> related{classType};
        auto bases = module ? module->getAttrOfType<mlir::ArrayAttr>(CLASS_BASES_ATTR_NAME) : mlir::ArrayAttr();
        auto known = [&](mlir_ts::ClassType type) {
            return llvm::any_of(related, [&](mlir_ts::ClassType seen) { return seen.getName() == type.getName(); });
        };
        for (size_t i = 0; bases && i < related.size(); ++i)
        {
            for (auto entry : bases.getAsRange<mlir::ArrayAttr>())
            {
                auto sub = mlir::dyn_cast<mlir_ts::ClassType>(mlir::cast<mlir::TypeAttr>(entry[0]).getValue());
                auto base = mlir::dyn_cast<mlir_ts::ClassType>(mlir::cast<mlir::TypeAttr>(entry[1]).getValue());
                if (!sub || !base)
                {
                    continue;
                }

                if (base.getName() == related[i].getName() && !known(sub))
                {
                    related.push_back(sub);
                }
                else if (sub.getName() == related[i].getName() && !known(base))
                {
                    related.push_back(base);
                }
            }
        }

        return llvm::any_of(related, [](mlir_ts::ClassType type) { return holdsDescriptorField(type); });
    }

    DescriptorObjectsAnalysis::DescriptorObjectsAnalysis(mlir::Operation *moduleOp)
    {
        // any op's result, or the place it refers to, of a class (with its bases and subclasses) or an
        // object that may have such a field. Run from a module pass, while no function pass changes the
        // bodies it walks
        auto module = mlir::cast<mlir::ModuleOp>(moduleOp);
        module->walk([&](mlir::Operation *op) {
            for (auto result : op->getResultTypes())
            {
                auto resultType = result;
                if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(resultType))
                {
                    resultType = refType.getElementType();
                }

                auto classType = mlir::dyn_cast<mlir_ts::ClassType>(resultType);
                if ((classType && OwnershipInferencePass::classMayHoldDescriptorField(module, classType)) ||
                    (mlir::isa<mlir_ts::ObjectType>(resultType) && OwnershipInferencePass::holdsDescriptorField(resultType)))
                {
                    held = true;
                    return mlir::WalkResult::interrupt();
                }
            }

            return mlir::WalkResult::advance();
        });
    }

    bool OwnershipInferencePass::mayHoldDescriptorField(mlir::Type typeIn)
    {
        auto type = MLIRTypeHelper::stripValueType(typeIn);
        if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type))
        {
            return classMayHoldDescriptorField(getFunction()->getParentOfType<mlir::ModuleOp>(), classType);
        }

        if (mlir::isa<mlir_ts::ObjectType>(type))
        {
            return holdsDescriptorField(type);
        }

        if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
        {
            return mayHoldDescriptorField(optionalType.getElementType());
        }

        if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
        {
            return llvm::any_of(unionType.getTypes(), [&](mlir::Type member) { return mayHoldDescriptorField(member); });
        }

        // a record held inline (a tuple, a @value value): what each of its fields may hold. Its fields
        // reached through a descriptor are reachedThroughDescriptor's, which stops at a class; a class
        // field is an object the record's count gives an owner too, so its own fields are asked here
        MLIRTypeHelper mth(type.getContext(), CompileOptions());
        if (auto fields = mth.getOwnershipFieldTypes(type); !fields.empty())
        {
            return llvm::any_of(fields, [&](mlir::Type fieldType) { return mayHoldDescriptorField(fieldType); });
        }

        // what hides the object it refers to: any object of the module may be behind it. (A string, an
        // array, a number hold no fields.)
        if (!mlir::isa<mlir_ts::InterfaceType, mlir_ts::AnyType, mlir_ts::UnknownType, mlir_ts::OpaqueType>(type))
        {
            return false;
        }

        // Never a walk of the module from here (DescriptorObjectsAnalysis): only the answer
        // OwnershipModuleFactsPass computed before the function passes started
        if (!fn.moduleHoldsDescriptorObjects)
        {
            auto module = getFunction()->getParentOfType<mlir::ModuleOp>();
            auto fact = module ? getCachedParentAnalysis<DescriptorObjectsAnalysis>(module) : std::nullopt;
            // not computed (the pass run without OwnershipModuleFactsPass before it): any object may,
            // and nothing hidden is counted
            fn.moduleHoldsDescriptorObjects = fact ? fact->get().held : true;
        }

        return *fn.moduleHoldsDescriptorObjects;
    }

    bool OwnershipInferencePass::isNewMadeHere(mlir::Value object)
    {
        // `new`'s own object, in this function, and not counted here: nothing else may hold it
        auto isNew = [](mlir::Value value) { return value && value.getDefiningOp<mlir_ts::NewOp>(); };
        if (fn.countedValues.contains(countedUnitOf(object)))
        {
            return false;
        }

        auto slotRead = object.getDefiningOp<mlir_ts::LoadOp>();
        auto slot = slotRead ? slotRead.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!slot)
        {
            return isNew(object);
        }

        if (fn.countedValues.contains(slot.getResult()) || (slot.getInitializer() && !isNew(slot.getInitializer())))
        {
            return false;
        }

        return llvm::all_of(slot->getUsers(), [&](mlir::Operation *user) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            return !storeOp || storeOp.getReference() != slot.getResult() || isNew(storeOp.getValue());
        });
    }

    mlir::Operation *OwnershipInferencePass::placeReadOf(mlir::Value value)
    {
        auto root = rootOf(value);
        // a read behind a test whose other side is the default (`let [x] = a`) is that read; the
        // walk from it (checkPlaceRead) goes on through the branch to what takes the merge
        if (auto sole = soleBlockMergedInto(root))
        {
            root = sole;
        }

        auto *def = root.getDefiningOp();
        // a handle read out of a place that rc gives an owner of its own is a counted copy, not a
        // borrow (spec 23.3); any other is a borrow of the place, as a field read is
        if (!def || !ownsHeap(root) || (isHandle(root) && isCountedHandleRead(root)))
        {
            return nullptr;
        }

        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(def); loadOp && isPlace(loadOp.getReference()))
        {
            // a field of a generator's borrowing box: only its maker fills it, and nothing a call
            // can reach overwrites it; it is the caller's, as a parameter is (checkBorrowedReads)
            if (isBorrowingBoxField(loadOp.getReference()))
            {
                return nullptr;
            }

            return def;
        }

        return borrowingCall(root);
    }

    OwnershipInferencePass::HandleReadUses OwnershipInferencePass::handleReadUses(mlir::Value value)
    {
        HandleReadUses result{false, false};
        llvm::SmallVector<mlir::Value> values{value};
        llvm::SmallPtrSet<mlir::Value, 8> seen{value};
        while (!values.empty())
        {
            auto current = values.pop_back_val();
            for (auto &use : current.getUses())
            {
                auto *user = use.getOwner();
                if (mlir::isa<mlir_ts::RetainOp>(user))
                {
                    continue;
                }

                // the count a call was given, given back right after it (spec 50)
                if (auto *call = mlir::isa<mlir_ts::ReleaseOp>(user) ? user->getPrevNode() : nullptr;
                    call && isCall(call) && isCountedHandleReceiver(call, current))
                {
                    continue;
                }

                // a return and an `any` box take the value, though passesOn would hand them on
                if (isHandOff(user, current))
                {
                    (isCountedHandleReceiver(user, current) ? result.counted : result.borrowed) = true;
                    continue;
                }

                llvm::SmallVector<mlir::Value> same;
                if (passesOn(use, same))
                {
                    for (auto next : same)
                    {
                        // what is no longer a handle is no receiver: a test (`if (p.child)`) only
                        // reads it
                        if (!isHandle(next))
                        {
                            result.borrowed = true;
                        }
                        else if (seen.insert(next).second)
                        {
                            values.push_back(next);
                        }
                    }

                    continue;
                }

                (isCountedHandleReceiver(user, current) ? result.counted : result.borrowed) = true;
            }
        }

        return result;
    }

    bool OwnershipInferencePass::aliasReadAfter(mlir::Operation *read, mlir::Value fieldRef)
    {
        auto propertyRefOp = fieldRef.getDefiningOp<mlir_ts::PropertyRefOp>();
        auto objectRead = propertyRefOp ? rootOf(propertyRefOp.getObjectRef()).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        auto holder = objectRead ? objectRead.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        // (through a chain of such locals: `let a = n; let b = a; o.v = b.v`)
        for (auto depth = 0; holder && holder.getInitializer() && depth < 4; depth++)
        {
            auto initial = rootOf(holder.getInitializer());
            auto sourceRead = initial.getDefiningOp<mlir_ts::LoadOp>();
            auto source = sourceRead ? sourceRead.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!source)
            {
                // a `const` that is the value itself (`const n = mk(); let n2 = n;`): read again where
                // it is used besides the declaration, rc's counts and the end of its scope
                // (round a loop, through where it is made again, it is another value)
                llvm::SmallVector<mlir::Operation *, 1> made;
                if (auto *definition = initial.getDefiningOp())
                {
                    made.push_back(definition);
                }

                return llvm::any_of(initial.getUsers(), [&](mlir::Operation *user) {
                    return user != holder.getOperation() &&
                           !mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::DebugVariableOp>(user) &&
                           reachableAfter(read, user, made);
                });
            }

            // (...or the local declared or given another value again)
            llvm::SmallVector<mlir::Operation *> given{source.getOperation()};
            for (auto *assignment : slotAssignments(source.getResult()))
            {
                given.push_back(assignment);
            }

            for (auto *user : source.getResult().getUsers())
            {
                if (mlir::isa<mlir_ts::LoadOp>(user) && user != sourceRead.getOperation() && reachableAfter(read, user, given))
                {
                    return true;
                }
            }

            holder = source;
        }

        return false;
    }

    bool OwnershipInferencePass::isCountedHandleRead(mlir::Value value)
    {
        auto uses = handleReadUses(value);
        return uses.counted && !uses.borrowed;
    }

    bool OwnershipInferencePass::isCountedHandleReceiver(mlir::Operation *user, mlir::Value value)
    {
        if (mlir::isa<mlir_ts::RetainOp>(user))
        {
            return true;
        }

        if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user))
        {
            return isOwningVariable(varOp) && llvm::any_of(varOp->getUsers(), [](mlir::Operation *varUser) {
                       return mlir::isa<mlir_ts::RetainSlotOp>(varUser);
                   });
        }

        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
        {
            return storeOp.getValue() == value && countedStoreRetain(storeOp);
        }

        if (auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(user))
        {
            return retainedRightBefore(user, pushOp.getItems(), value);
        }

        if (auto unshiftOp = mlir::dyn_cast<mlir_ts::ArrayUnshiftOp>(user))
        {
            return retainedRightBefore(user, unshiftOp.getItems(), value);
        }

        if (auto spliceOp = mlir::dyn_cast<mlir_ts::ArraySpliceOp>(user))
        {
            return retainedRightBefore(user, spliceOp.getItems(), value);
        }

        // a call given a count of its own (callCopies, spec 50): retained right before it, and
        // given back right after it unless the callee keeps it
        if (isCall(user) && !mlir::isa<mlir_ts::InvokeOp>(user) && retainedRightBefore(user, user->getOperands(), value))
        {
            auto *next = user->getNextNode();
            auto releaseOp = mlir::dyn_cast_or_null<mlir_ts::ReleaseOp>(next);
            return isKeptArgument(user, value) || (releaseOp && releaseOp.getReference() == value);
        }

        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user))
        {
            return mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getType()) && retainedRightBefore(user, user->getOperands(), value);
        }

        // `ts.ReturnVal` is the return before the affine lowering, which makes it a store into
        // the result slot
        if (mlir::isa<mlir_ts::SharedNewOp, mlir_ts::CreateArrayOp, mlir_ts::ReturnValOp>(user))
        {
            return retainedRightBefore(user, user->getOperands(), value);
        }

        return false;
    }

    bool OwnershipInferencePass::isHandOff(mlir::Operation *user, mlir::Value value)
    {
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
        {
            auto slot = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            return storeOp.getValue() == value && slot && isResultSlot(slot);
        }

        auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
        return castOp && castOp.getIn() == value && mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getType());
    }

    bool OwnershipInferencePass::isCountedHandOff(mlir::Operation *user, mlir::Value value)
    {
        return isHandOff(user, value) && isCountedHandleReceiver(user, value);
    }

    bool OwnershipInferencePass::retainedRightBefore(mlir::Operation *op, mlir::ValueRange operands, mlir::Value value)
    {
        auto needed = llvm::count(operands, value);
        if (needed == 0)
        {
            return false;
        }

        for (auto *previous = op->getPrevNode(); needed > 0 && previous; previous = previous->getPrevNode())
        {
            auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(previous);
            if (!retainOp)
            {
                break;
            }

            if (retainOp.getReference() == value)
            {
                --needed;
            }
        }

        return needed == 0;
    }

    void OwnershipInferencePass::collectCountedStoreReleases(mlir::Value value, llvm::SmallPtrSetImpl<mlir::Operation *> &releases)
    {
        llvm::SmallVector<mlir::Value> values{value};
        llvm::SmallPtrSet<mlir::Value, 8> seen{value};
        while (!values.empty())
        {
            auto current = values.pop_back_val();
            for (auto &use : current.getUses())
            {
                llvm::SmallVector<mlir::Value> same;
                if (passesOn(use, same))
                {
                    for (auto next : same)
                    {
                        if (isHandle(next) && seen.insert(next).second)
                        {
                            values.push_back(next);
                        }
                    }

                    continue;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(use.getOwner());
                if (!storeOp || storeOp.getValue() != current || !countedStoreRetain(storeOp))
                {
                    continue;
                }

                if (auto releaseSlotOp = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(storeOp->getPrevNode()))
                {
                    releases.insert(releaseSlotOp);
                }
            }
        }
    }

    mlir::Operation *OwnershipInferencePass::countedStoreRetain(mlir_ts::StoreOp storeOp)
    {
        auto *previous = storeOp->getPrevNode();
        if (auto slot = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>(); slot && isResultSlot(slot))
        {
            // the scope exit's releases, of locals and of their slots, in any order
            while (mlir::isa_and_nonnull<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp>(previous) &&
                   previous->getOperand(0) != storeOp.getValue())
            {
                previous = previous->getPrevNode();
            }
        }
        else if (auto releaseSlotOp = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(previous))
        {
            previous = releaseSlotOp.getSlot() == storeOp.getReference() ? releaseSlotOp->getPrevNode() : nullptr;
        }

        auto retainOp = mlir::dyn_cast_or_null<mlir_ts::RetainOp>(previous);
        return retainOp && retainOp.getReference() == storeOp.getValue() ? retainOp.getOperation() : nullptr;
    }

    mlir::Operation *OwnershipInferencePass::borrowingCall(mlir::Value value)
    {
        auto *def = value.getDefiningOp();
        if (!def || !isCall(def) || resultBorrows(def) < 0)
        {
            return nullptr;
        }

        auto args = callArgs(def);
        auto indices = resultBorrowsAll(def);
        return llvm::all_of(indices, [&](int index) { return static_cast<size_t>(index) < args.size(); }) ? def : nullptr;
    }

    bool OwnershipInferencePass::mergeOfBorrowingCalls(mlir::Value value)
    {
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(rootOf(value));
        llvm::SmallVector<mlir::Value> merged;
        return argument && mergedInto(argument, merged) && !merged.empty() &&
               llvm::all_of(merged, [](mlir::Value incoming) { return borrowingCall(incoming) != nullptr; });
    }

    // A plain borrow of one argument that says the places it is read through (OWN_RESULT_PLACES_ATTR_NAME): those go on
    // the chain, as if read here. False for any other call's result.
    bool OwnershipInferencePass::knownResultPlaces(mlir::Operation *call, Chain &chain)
    {
        auto places = resultPlaces(call);
        if (!places || isRecordResult(call) || resultBorrowsAll(call).size() != 1)
        {
            return false;
        }

        for (auto &place : *places)
        {
            if (!llvm::is_contained(chain.places, place))
            {
                chain.addPlace(place);
            }
        }

        return true;
    }

    OwnershipInferencePass::Chain OwnershipInferencePass::chainOf(mlir::Operation *read, mlir::Value place)
    {
        Chain chain;
        llvm::SmallVector<mlir::Value> refs;
        llvm::SmallVector<mlir::Value> first;
        if (place)
        {
            refs.push_back(place);
        }
        else if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read))
        {
            refs.push_back(loadOp.getReference());
        }
        else if (mlir::isa<mlir_ts::WeakRefDerefOp>(read))
        {
            // the object a WeakRef refers to (spec 84): no root here owns it, and wherever it is
            // held, a release of a holder of its type or a call that may drop ends it
            chain.anyPlace = true;
        }
        else
        {
            // a call's result that borrows its arguments - a plain borrow, or a borrowing record's box
            // (spec 32), which may hold a borrow of each - is somewhere under each of them; a plain borrow
            // that says the places it is read through is under those (TSLANG 236)
            if (!knownResultPlaces(read, chain))
            {
                chain.anyPlace = true;
            }

            auto args = callArgs(read);
            for (auto index : resultBorrowsAll(read))
            {
                if (static_cast<size_t>(index) < args.size() && !argumentHoldsNoBlock(args[index]) &&
                    !isImmortalLiteral(args[index]))
                {
                    first.push_back(rootOf(args[index]));
                }
            }
        }

        llvm::SmallPtrSet<mlir::Value, 8> seen;
        // the bases a `s.value` was read through, and what merges into them
        llvm::SmallPtrSet<mlir::Value, 4> handleBases;
        while (!refs.empty() || !first.empty())
        {
            llvm::SmallVector<mlir::Value> bases;
            if (!first.empty())
            {
                bases.swap(first);
            }
            else
            {
                auto ref = refs.pop_back_val();
                auto place = placeBase(ref);
                assert(place && "chainOf walks places only");
                switch (place.kind)
                {
                case PlaceKind::Field:
                    chain.addPlace({ref.getDefiningOp<mlir_ts::PropertyRefOp>().getPosition(), ref.getType()},
                                   fieldOwnerStorage(ref.getDefiningOp<mlir_ts::PropertyRefOp>()));
                    break;
                case PlaceKind::SharedValue:
                    chain.addPlace({Chain::SharedValue, ref.getType()});
                    handleBases.insert(rootOf(place.base));
                    break;
                case PlaceKind::InterfaceField:
                    chain.addPlace({Chain::InterfaceField, ref.getType()});
                    break;
                default:
                    chain.addPlace({-1, ref.getType()});
                    break;
                }

                bases.push_back(rootOf(place.base));
            }

            while (!bases.empty())
            {
                auto base = bases.pop_back_val();
                if (!seen.insert(base).second)
                {
                    continue;
                }

                // A handle (spec 23.3): other handles may reach its block, so this function owns
                // nothing under it. A handle read out of a place still has that place above it, and
                // one merged from several has each of them.
                if (handleBases.contains(base) || isHandle(base))
                {
                    llvm::SmallVector<mlir::Value> merged;
                    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(base); argument && mergedInto(argument, merged))
                    {
                        handleBases.insert(merged.begin(), merged.end());
                        bases.append(merged.begin(), merged.end());
                        continue;
                    }

                    chain.roots.push_back({base, Chain::NotOwned});
                    chain.handles.push_back(base);
                    if (auto loadOp = base.getDefiningOp<mlir_ts::LoadOp>(); loadOp && isPlace(loadOp.getReference()))
                    {
                        refs.push_back(loadOp.getReference());
                    }

                    continue;
                }

                if (isPlace(base))
                {
                    refs.push_back(base); // a field of a value-type field: the same object
                    continue;
                }

                if (auto loadOp = base.getDefiningOp<mlir_ts::LoadOp>(); loadOp && isPlace(loadOp.getReference()))
                {
                    refs.push_back(loadOp.getReference());
                    continue;
                }

                // the object a method is called on
                if (auto object = boundThis(base))
                {
                    bases.push_back(rootOf(object));
                    continue;
                }

                // an object seen as the storage it points at, its fields read through it: the object
                // (an object literal this function made is its own, `applyT(p)` of one whose arrows
                // capture reads a method bound to it into the parameter's object type)
                if (auto castOp = base.getDefiningOp<mlir_ts::CastOp>();
                    castOp && mlir::isa<mlir_ts::ObjectType>(castOp.getIn().getType()) &&
                    mlir::isa<mlir_ts::RefType>(castOp.getType()))
                {
                    bases.push_back(rootOf(castOp.getIn()));
                    continue;
                }

                // a result that borrows an argument is somewhere under the argument
                if (auto *call = borrowingCall(base))
                {
                    if (!knownResultPlaces(call, chain))
                    {
                        chain.anyPlace = true;
                    }

                    auto args = callArgs(call);
                    for (auto index : resultBorrowsAll(call))
                    {
                        if (static_cast<size_t>(index) < args.size())
                        {
                            bases.push_back(rootOf(args[index]));
                        }
                    }

                    continue;
                }

                if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(base); argument && mergedInto(argument, bases))
                {
                    continue;
                }

                // A `let` given only borrows (TSLANG 56) owns nothing: its assignments and its release
                // free nothing, so what is read through it lasts as long as what the `let` borrowed -
                // each value it is given, somewhere under those values' own roots. `c = c.next` in a
                // loop over a list is the case: the nodes are the list's, not `c`'s.
                auto slotValue = base.getDefiningOp<mlir_ts::VariableOp>() ? base : mlir::Value();
                if (auto slotLoad = slotValue ? mlir_ts::LoadOp() : slotLoadOf(base))
                {
                    slotValue = slotLoad.getReference();
                }

                // (a local given a field read and nothing else - a for-of's held array, `for (const x of k.arr)`,
                // #1414: what is read through it is read through that field, `k.arr`, which a call that clears or
                // replaces the field frees: the chain goes on from the read, #1418)
                if (auto aliasLet = slotValue ? slotValue.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                    aliasLet && isFieldReadAlias(aliasLet))
                {
                    bases.push_back(declaredValueOf(aliasLet));
                    continue;
                }

                // (a local never assigned that borrows what a walking one does, `const e = p`, the same: it is given
                // its initializer only - readsBorrowingLocal)
                auto borrowingLet = slotValue ? slotValue.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                if (borrowingLet && (borrowsOnly(borrowingLet) || run.localBorrowingLets.contains(borrowingLet)))
                {
                    chain.anyPlace = true;
                    bases.push_back(rootOf(declaredValueOf(borrowingLet)));

                    for (auto *user : slotValue.getUsers())
                    {
                        if (isAssignmentOf(user, borrowingLet))
                        {
                            bases.push_back(rootOf(mlir::cast<mlir_ts::StoreOp>(user).getValue()));
                        }
                    }
                }
                else if (slotValue)
                {
                    chain.roots.push_back({slotValue, Chain::Slot});

                    // ...and an owning one given a global's value as well (`let k = new K(); k = G`; a parameter's or a
                    // field's is refused at the store), or a value --own-fallback=count counts (`k = k7` of a `k7` moved
                    // in a loop): what is read through it may be that value's too, which a call that reaches the global
                    // or is given the value frees. Taken for the `let`'s own alone, `const n = k.arr[0]; G.swapIn();
                    // n.x` read a freed element (mm_fuzz --classes 760009)
                    if (auto owningLet = slotValue.getDefiningOp<mlir_ts::VariableOp>())
                    {
                        auto addSharedValue = [&](mlir::Value given) {
                            auto givenRoot = given ? rootOf(given) : mlir::Value();
                            if (!givenRoot)
                            {
                                return;
                            }

                            auto givenLoad = givenRoot.getDefiningOp<mlir_ts::LoadOp>();
                            if ((givenLoad && givenLoad.getReference().getDefiningOp<mlir_ts::AddressOfOp>()) ||
                                fn.countedValues.contains(countedUnitOf(givenRoot)))
                            {
                                bases.push_back(givenRoot);
                            }
                        };

                        addSharedValue(declaredValueOf(owningLet));

                        // ...and a hoisted `let` given one value only (isHoistedAlias): what is read through it is that
                        // value's as well. The slot stays a root: a call may be made through it, and it owns a fresh value
                        // it is given
                        if (isHoistedAlias(owningLet))
                        {
                            for (auto *user : slotValue.getUsers())
                            {
                                if (isAssignmentOf(user, owningLet) || declarationRetainOf(user))
                                {
                                    if (auto givenRoot = rootOf(mlir::cast<mlir_ts::StoreOp>(user).getValue()))
                                    {
                                        bases.push_back(givenRoot);
                                    }
                                }
                            }
                        }
                        for (auto *user : slotValue.getUsers())
                        {
                            if (isAssignmentOf(user, owningLet))
                            {
                                addSharedValue(mlir::cast<mlir_ts::StoreOp>(user).getValue());
                            }
                        }
                    }
                }
                else
                {
                    chain.roots.push_back({base, isFresh(base) ? Chain::Owned : Chain::NotOwned});
                }
            }
        }

        return chain;
    }

    // Does every way into the merge `argument` bring `owner` (seen through its views) or no block at all - null,
    // undefined? Not across a loop, as isFreshMerge.
    static bool mergeOfOwnerOrNone(mlir::BlockArgument argument, mlir::Value owner)
    {
        auto *block = argument.getOwner();
        if (block->isEntryBlock() || block->hasNoPredecessors())
        {
            return false;
        }

        mlir::DominanceInfo dominance(block->getParentOp());
        for (auto predecessor = block->pred_begin(); predecessor != block->pred_end(); ++predecessor)
        {
            if (dominance.dominates(block, *predecessor))
            {
                return false;
            }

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

            auto constant = incoming;
            while (auto castOp = constant.getDefiningOp<mlir_ts::CastOp>())
            {
                constant = castOp.getIn();
            }

            if (constant.getDefiningOp<mlir_ts::NullOp>() || constant.getDefiningOp<mlir_ts::UndefOp>() ||
                constant.getDefiningOp<mlir_ts::OptionalUndefOp>() || rootOf(incoming) == rootOf(owner))
            {
                continue;
            }

            return false;
        }

        return true;
    }

    llvm::SmallVector<mlir::Operation *> OwnershipInferencePass::rootEnds(const Chain &chain)
    {
        llvm::SmallVector<mlir::Operation *> ends;
        for (auto [root, kind] : chain.roots)
        {
            // A handle (spec 23.3), never owned: where this one is given back or overwritten - a
            // local's release and assignments, a temporary's release; a global's assignments are
            // below. A copy of it is counted, and moves nothing away.
            if (llvm::is_contained(chain.handles, root))
            {
                auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
                if (auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp())
                {
                    for (auto *user : varOp->getUsers())
                    {
                        if (mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::StoreOp>(user))
                        {
                            ends.push_back(user);
                        }
                    }
                }
                else if (!loadOp)
                {
                    forEachUse(root, [&](mlir::Operation *use, mlir::Value) {
                        if (mlir::isa<mlir_ts::ReleaseOp>(use))
                        {
                            ends.push_back(use);
                        }
                    });
                }
            }

            if (kind == Chain::Slot)
            {
                for (auto *user : root.getUsers())
                {
                    if (mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::StoreOp>(user))
                    {
                        ends.push_back(user);
                    }
                    else if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                    {
                        forEachUse(loadOp.getResult(), [&](mlir::Operation *use, mlir::Value used) {
                            // (a `let` that only borrows it takes nothing: `let node = head; ... node = node.next`)
                            mlir::Operation *from = nullptr;
                            if (localBorrowerOf(use, from) ||
                                (mlir::isa<mlir_ts::VariableOp>(use) && run.localBorrowingLets.contains(use)))
                            {
                                return;
                            }

                            auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(use);
                            if (mlir::isa<mlir_ts::RetainOp>(use) || (varOp && isOwningVariable(varOp)) ||
                                (isCall(use) && isKeptArgument(use, used)))
                            {
                                ends.push_back(use);
                            }
                        });
                    }
                }
            }
            else if (kind == Chain::Owned)
            {
                // An owned value handed on to a merge whose every way in brings that same value (through its views) or
                // no block at all - null, undefined (mergeOfOwnerOrNone)
                // lasts as long as the merge: its ends are the merge's. A literal held past the conditional
                // expression that reads an element out of it (`c ? [mk(i)][0] : null`, OwnedReturnConsumptionPass's
                // holdPastConditional) is merged so with an undefined from the other branch, and given back at
                // the end of the block the conditional is in - before, the branch it was handed on by was taken
                // for its end, and the element read out of it for used after it.
                llvm::SmallVector<mlir::Value> owners{root};
                llvm::DenseSet<mlir::Value> seenOwners;
                while (!owners.empty())
                {
                    auto owner = owners.pop_back_val();
                    if (!seenOwners.insert(owner).second)
                    {
                        continue;
                    }

                    forEachUse(owner, [&](mlir::Operation *use, mlir::Value used) {
                        // (a `let` that only borrows a named `const`'s value takes nothing, as one that borrows a
                        // local's below: its declaration, an assignment's store, rc's retain before the store)
                        mlir::Operation *from = nullptr;
                        if (localBorrowerGiven(use, used, from) ||
                            (mlir::isa<mlir_ts::RetainOp>(use) && localBorrowerOf(use, from)))
                        {
                            return;
                        }

                        if (!mlir::isa<mlir_ts::ReleaseOp, mlir_ts::RetainOp>(use) && !isBorrow(use, used))
                        {
                            auto merged = mergedValuesOf(use, used);
                            if (!merged.empty() && mlir::isa<mlir::BranchOpInterface>(use) &&
                                llvm::all_of(merged, [&](mlir::Value value) {
                                    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
                                    return argument && mergeOfOwnerOrNone(argument, owner);
                                }))
                            {
                                owners.append(merged.begin(), merged.end());
                                return;
                            }
                        }

                        if (mlir::isa<mlir_ts::ReleaseOp, mlir_ts::RetainOp>(use) || !isBorrow(use, used))
                        {
                            ends.push_back(use);
                        }
                    });
                }
            }
            else if (auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>())
            {
                if (auto global = loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>())
                {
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
                        if (other && other.getGlobalName() == global.getGlobalName())
                        {
                            ends.push_back(op);
                        }
                    });
                }
            }
        }

        return ends;
    }

    llvm::SmallVector<mlir::Value> OwnershipInferencePass::rootSources(const Chain &chain)
    {
        llvm::SmallVector<mlir::Value> sources;
        for (auto &root : chain.roots)
        {
            auto value = root.first;
            sources.push_back(value);
            for (auto steps = 0; steps < 8; ++steps)
            {
                auto varOp = value.getDefiningOp<mlir_ts::VariableOp>();
                if (!varOp || !varOp.getInitializer())
                {
                    break;
                }

                auto initializer = rootOf(varOp.getInitializer());
                auto slotLoad = slotLoadOf(initializer);
                value = slotLoad ? slotLoad.getReference() : initializer;
                sources.push_back(value);
            }
        }

        return sources;
    }

    // A `let` a try body, a catch or a finally clause declares: hoisted to the function's start with no initializer (so its
    // cleanup can release it), it is given its value by a store where it was declared. Given that one value only, it is
    // the same `let` as one declared with it: what is read through it is that value's (chainOf), and what reads the
    // value reads it (derivedFrom). Taken for a root of its own, `let k18 = k12; const n = k18.arr[0]; k12.swapIn(n)`
    // and `let k18 = k12; const n = k12.arr[0]; k18.swapIn(n)` read a freed element (#1390)
    // A local given a field read (`k.arr`, `ks[0].arr`) as its initializer and nothing after, not captured: the same as the
    // read, as a for-of's held array is (#1414, #1418)
    bool OwnershipInferencePass::isFieldReadAlias(mlir_ts::VariableOp varOp)
    {
        auto initializer = declaredValueOf(varOp);
        auto fieldRead = initializer ? initializer.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        if (!fieldRead || varOp.getCaptured().value_or(false) ||
            !mlir::isa_and_nonnull<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::InterfaceSymbolRefOp>(
                fieldRead.getReference().getDefiningOp()))
        {
            return false;
        }

        return llvm::all_of(varOp->getUsers(), [&](mlir::Operation *user) {
            return mlir::isa<mlir_ts::LoadOp, mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp, mlir_ts::DebugVariableOp>(user) ||
                   declarationRetainOf(user);
        });
    }

    bool OwnershipInferencePass::isHoistedAlias(mlir_ts::VariableOp varOp)
    {
        if (varOp.getInitializer() || varOp.getCaptured().value_or(false))
        {
            return false;
        }

        auto stores = 0;
        for (auto *user : varOp->getUsers())
        {
            if (isAssignmentOf(user, varOp) || declarationRetainOf(user))
            {
                stores++;
            }
            else if (!mlir::isa<mlir_ts::LoadOp, mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp, mlir_ts::DebugVariableOp>(user))
            {
                return false;
            }
        }

        return stores == 1;
    }

    const llvm::DenseSet<mlir::Value> &OwnershipInferencePass::derivedFrom(mlir::Value start)
    {
        if (auto found = run.derivedCache.find(start); found != run.derivedCache.end())
        {
            return *found->second;
        }

        auto &slot = run.derivedCache[start];
        slot = std::make_shared<llvm::DenseSet<mlir::Value>>();
        auto &derived = *slot;
        llvm::SmallVector<mlir::Value> work{start};
        while (!work.empty())
        {
            auto value = work.pop_back_val();
            if (!derived.insert(value).second)
            {
                continue;
            }

            for (auto &use : value.getUses())
            {
                auto *user = use.getOwner();
                if (isCall(user))
                {
                    // ...but a borrowing record given this value holds it (spec 32)
                    auto args = callArgs(user);
                    if (isRecordResult(user) && llvm::any_of(resultBorrowsAll(user), [&](int index) {
                            return static_cast<size_t>(index) < args.size() && args[index] == value;
                        }))
                    {
                        work.push_back(user->getResult(0));
                    }

                    continue;
                }

                // (a `let` a try, catch or finally declares, hoisted and given this value by its one store: what reads it
                // reads this value, as a `let` declared with it would - isHoistedAlias, #1390)
                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == value)
                {
                    if (auto slotOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>(); slotOp && isHoistedAlias(slotOp))
                    {
                        work.push_back(slotOp.getResult());
                    }
                }

                llvm::SmallVector<mlir::Value> next(user->getResults().begin(), user->getResults().end());
                passesOn(use, next);
                for (auto result : next)
                {
                    if (mayPointInto(result))
                    {
                        work.push_back(result);
                    }
                }
            }
        }

        return derived;
    }

    bool OwnershipInferencePass::overwritesChain(int64_t position, mlir::Type slotType, const Chain &chain, mlir::Type fieldClass)
    {
        auto isField = [](int64_t at) { return at >= 0 || at == Chain::InterfaceField; };

        // A field reached through an interface may be any field of the object under it, of any
        // type (a class may declare the field narrower than the interface): an overwrite through
        // an interface drops every field on the chain, and any field's overwrite drops a field
        // read through an interface (spec 28).
        for (size_t index = 0; index < chain.places.size(); index++)
        {
            auto &place = chain.places[index];
            if (isField(position) && isField(place.first) &&
                (position == Chain::InterfaceField || place.first == Chain::InterfaceField))
            {
                return true;
            }

            // The same position and type in two classes are two fields: an object owns what its fields hold, and
            // nothing else does, so the old value of one is not what the other holds (#2582). A field of a base
            // class is declared in the base's storage, wherever it is reached from, so the storages are compared.
            auto placeClass = index < chain.placeClasses.size() ? chain.placeClasses[index] : mlir::Type();
            if (place.first == position && place.second == slotType && (!fieldClass || !placeClass || fieldClass == placeClass))
            {
                return true;
            }
        }

        return false;
    }

    // The object a method's `this` or the method itself is read off: a virtual call's `GetThis`/`GetMethod` of the
    // bound method `ThisVirtualSymbolRef(k.self(), ...)` makes, `k.self()`. (Anything else: itself.)
    static mlir::Value objectOfMethod(mlir::Value value)
    {
        while (auto *def = value.getDefiningOp())
        {
            if (!mlir::isa<mlir_ts::GetThisOp, mlir_ts::GetMethodOp, mlir_ts::ThisVirtualSymbolRefOp, mlir_ts::ThisSymbolRefOp>(def) ||
                def->getNumOperands() == 0)
            {
                break;
            }

            value = def->getOperand(0);
        }

        return value;
    }

    // Are both reads of the same global (`k.drain(k.at(0))` of a module-level `k`: each mention a load of its own)?
    static bool readsSameGlobal(mlir::Value left, mlir::Value right)
    {
        auto leftGlobal = globalReadOf(left);
        auto rightGlobal = globalReadOf(right);
        return leftGlobal && rightGlobal && leftGlobal.getGlobalName() == rightGlobal.getGlobalName();
    }

    // Is `read` a read of a local that one of its stores (or its initializer) gives a value made of `source`, one that
    // `at` may run after? (`k15 = k13; k15.replaceArr()` replaces `k13.arr`: a local assigned more than once is not
    // followed by derivedFrom, #1414. Not `t = k` after the loop the call is in)
    bool OwnershipInferencePass::storedFromSource(mlir::Value read, mlir::Value source, mlir::Operation *at)
    {
        auto loadOp = read ? read.getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!varOp || !source)
        {
            return false;
        }

        auto &fromSource = derivedFrom(source);
        auto madeOfSource = [&](mlir::Value stored) {
            return stored && (fromSource.contains(stored) || fromSource.contains(rootOf(stored)) || rootOf(stored) == rootOf(source));
        };
        if (madeOfSource(varOp.getInitializer()))
        {
            return true;
        }

        return llvm::any_of(varOp.getResult().getUsers(), [&](mlir::Operation *user) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            return storeOp && storeOp.getReference() == varOp.getResult() && madeOfSource(storeOp.getValue()) &&
                   (!at || reachableAfter(storeOp, at, llvm::ArrayRef<mlir::Operation *>{}));
        });
    }

    OwnershipInferencePass::BorrowingObject *OwnershipInferencePass::borrowingObjectIn(mlir::Value value, mlir::Operation *at)
    {
        for (auto &object : run.borrowingObjects)
        {
            auto made = object->object.getResult();
            if (derivedFrom(made).contains(value) || storedFromSource(rootOf(value), made, at))
            {
                return object.get();
            }
        }

        return nullptr;
    }

    bool OwnershipInferencePass::holdsLentResult(mlir::Value value)
    {
        llvm::SmallVector<mlir::Value> values{value};
        llvm::DenseSet<mlir::Value> seen;
        while (!values.empty())
        {
            auto next = values.pop_back_val();
            if (!next || !seen.insert(next).second)
            {
                continue;
            }

            if (borrowingCall(next))
            {
                return true;
            }

            auto root = rootOf(next);
            values.push_back(root);
            if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(root))
            {
                mergedInto(argument, values);
                continue;
            }

            auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
            auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!varOp)
            {
                continue;
            }

            values.push_back(declaredValueOf(varOp));
            for (auto *user : varOp.getResult().getUsers())
            {
                if (isAssignmentOf(user, varOp))
                {
                    values.push_back(mlir::cast<mlir_ts::StoreOp>(user).getValue());
                }
            }
        }

        return false;
    }

    bool OwnershipInferencePass::argumentOwnsApart(mlir::Operation *call, int32_t index, const Chain &chain)
    {
        auto args = callArgs(call);
        if (index < 0 || static_cast<size_t>(index) >= args.size() || chain.anyPlace)
        {
            return false;
        }

        auto argument = args[index];
        auto argumentRoot = rootOf(argument);
        // the argument made here: a new value given straight, or a read of a local nothing assigns or captures that
        // was declared with one (`const out: Record<string, number> = {}`)
        mlir::Value argumentSource = argumentRoot;
        auto madeHere = isFresh(argumentRoot);
        if (auto loadOp = argumentRoot.getDefiningOp<mlir_ts::LoadOp>())
        {
            auto varOp = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            if (varOp && !varOp.getCaptured().value_or(false) && !isCellVariable(varOp.getResult()) &&
                isUnassignedSlot(varOp.getResult()) && varOp.getInitializer() && isFresh(rootOf(varOp.getInitializer())))
            {
                madeHere = true;
                argumentSource = varOp.getResult();
            }
        }

        // a borrowing object owns not all its fields hold: `const f = meshes[1].faces; new Builder(meshes[1]).build(); f[0]`,
        // where `build` sets `this.mesh.faces` (#2412)
        if (borrowingObjectIn(objectOfMethod(argument), call))
        {
            return false;
        }

        if (!madeHere && !chain.owned())
        {
            return false;
        }

        // ...nor a call's result lent by its arguments (`k.self()`, `k.first()`): what it reads is under them, which
        // may be the chain's root (TSLANG 240: `k.self().add2(k.arr[0])` freed `k.arr` under the borrow)
        // (and a virtual call's `this`, read off such a result: `k.self().drain(k.arr[0])` of an overridden `drain`)
        // (or kept in a local: `const y = t.get(); let x = y; const z = y.a; x.setA(); z[0]`)
        auto object = objectOfMethod(argument);
        if (holdsLentResult(argument) || holdsLentResult(object))
        {
            return false;
        }

        // ...and neither made of the other: the argument is no record or view of a root, nor a root read out of it
        // (a source lent by a call, `k.at(0)`, is under what the call was given: `k` too - a module-level `k` is a load
        // of its own at each mention, so it is matched by its global)
        llvm::SetVector<mlir::Value> sources;
        if (!lentSources(chain, sources) || (sources.empty() && !madeHere))
        {
            return false;
        }

        for (auto source : sources)
        {
            auto &fromSource = derivedFrom(source);
            if (fromSource.contains(argument) || fromSource.contains(argumentRoot) || fromSource.contains(argumentSource) ||
                derivedFrom(argumentSource).contains(source) || readsSameGlobal(source, object))
            {
                return false;
            }

            if (storedFromSource(argumentRoot, source, call) || storedFromSource(rootOf(object), source, call))
            {
                return false;
            }
        }

        return true;
    }

    bool OwnershipInferencePass::lentSources(const Chain &chain, llvm::SetVector<mlir::Value> &sources)
    {
        for (auto source : rootSources(chain))
        {
            sources.insert(source);
        }

        for (size_t next = 0; next < sources.size(); ++next)
        {
            if (next >= 32)
            {
                return false;
            }

            if (auto *lender = borrowingCall(rootOf(sources[next])))
            {
                auto lenderArgs = callArgs(lender);
                for (auto lent : resultBorrowsAll(lender))
                {
                    if (static_cast<size_t>(lent) >= lenderArgs.size())
                    {
                        return false;
                    }

                    sources.insert(lenderArgs[lent]);
                }
            }
        }

        return true;
    }

    bool OwnershipInferencePass::readsStableFieldsOfHeldRoot(mlir::Operation *read, const Chain &chain)
    {
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read);
        // a copy a closure's own box holds (`seen` of `xs.filter(x => ... seen.has(k) ...)`): MLIRGen captures by copy
        // only what nothing assigns, and the box is the closure's for as long as it runs - no call it makes writes it
        // (`key(x)` of a callback parameter, #2077)
        if (loadOp && isOwnCaptureRead(loadOp.getResult()))
        {
            return true;
        }

        auto ref = loadOp ? loadOp.getReference() : mlir::Value();
        auto stableFields = 0;
        while (ref)
        {
            auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
            if (!propertyRefOp)
            {
                return false;
            }

            // the part of a subclass's object that is its base class's is the object itself, not a field
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(propertyRefOp.getType());
            auto basePart = refType && mlir::isa<mlir_ts::ClassStorageType>(refType.getElementType());
            if (!basePart)
            {
                if (!isStableField(propertyRefOp.getResult()))
                {
                    return false;
                }

                stableFields++;
            }

            auto object = propertyRefOp.getObjectRef();
            if (object.getDefiningOp<mlir_ts::PropertyRefOp>())
            {
                ref = object;
                continue;
            }

            // a value this function made, held by no slot (a `const` kept as its value): it ends where it
            // is released or taken (rootEnds)
            auto objectLoad = object.getDefiningOp<mlir_ts::LoadOp>();
            if (!objectLoad)
            {
                return stableFields > 0 && llvm::any_of(chain.roots, [&](auto &root) {
                           return root.first == object && root.second == Chain::Owned;
                       });
            }

            if (objectLoad.getReference().getDefiningOp<mlir_ts::PropertyRefOp>())
            {
                ref = objectLoad.getReference();
                continue;
            }

            auto slot = objectLoad.getReference().getDefiningOp<mlir_ts::VariableOp>();
            if (!slot || stableFields == 0 || isCellVariable(slot.getResult()))
            {
                return false;
            }

            int index = -1;
            if (isParameterSlot(slot, index))
            {
                return isUnassignedSlot(slot.getResult());
            }

            return llvm::any_of(chain.roots, [&](auto &root) { return root.first == slot.getResult() && root.second == Chain::Slot; });
        }

        return false;
    }

    // The call that made a generator's state - `g(k13)` of a `function* g(k: K)` - when `value` is that state, read
    // straight or out of a local nothing assigns again: an object whose storage has the generator's step (#1378)
    mlir::Operation *OwnershipInferencePass::generatorMakerOf(mlir::Value value)
    {
        for (auto depth = 0; value && depth < 4; depth++)
        {
            // (the method read off it, `it.next` bound to the state, or through an interface it meets: `it: Generator<T>`)
            if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
            {
                if (auto propertyRefOp = loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>())
                {
                    value = propertyRefOp.getObjectRef();
                }
                else if (auto interfaceRefOp = loadOp.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>())
                {
                    value = interfaceRefOp.getInterfaceVal();
                }
            }

            // (the method bound again to the interface's `this`)
            if (auto boundOp = value.getDefiningOp<mlir_ts::CreateBoundFunctionOp>())
            {
                value = boundOp.getThisVal();
            }

            if (auto thisOp = value.getDefiningOp<mlir_ts::ExtractInterfaceThisOp>())
            {
                value = thisOp->getOperand(0);
            }

            // (the state viewed as an interface it meets: cast, or made one with the interface's vtable)
            if (mlir::isa_and_nonnull<mlir_ts::CastOp, mlir_ts::NewInterfaceOp>(value.getDefiningOp()))
            {
                value = value.getDefiningOp()->getOperand(0);
            }

            // (a call of a creator the signature pass marked, its result typed as the state or as an interface)
            if (auto *def = value.getDefiningOp(); def && isCall(def) && def->hasAttr(OWN_GENERATOR_MAKER_ATTR_NAME))
            {
                return def;
            }

            auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(value.getType());
            auto storage = objectType ? mlir::dyn_cast<mlir_ts::TupleType>(objectType.getStorageType()) : mlir_ts::TupleType();
            if ((!storage || storage.getIndex(mlir::StringAttr::get(value.getContext(), GENERATOR_STEP)) < 0) &&
                !mlir::isa<mlir_ts::InterfaceType>(value.getType()))
            {
                return nullptr;
            }

            if (auto *def = value.getDefiningOp(); def && isCall(def))
            {
                return storage ? def : nullptr;
            }

            auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
            auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (!varOp || varOp.getCaptured().value_or(false) || !isUnassignedSlot(varOp.getResult()))
            {
                return nullptr;
            }

            value = varOp.getInitializer();
        }

        return nullptr;
    }

    bool OwnershipInferencePass::readsRunningGeneratorState(mlir::Operation *read)
    {
        auto loadOp = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(read);
        auto field = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        return field && isRunningGeneratorStateField(field);
    }

    bool OwnershipInferencePass::isRunningGeneratorStateField(mlir_ts::PropertyRefOp field)
    {
        auto stateLoad = field ? field.getObjectRef().getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        // (the state's parameter, or the local MLIRGen keeps it in, which nothing assigns)
        auto stateRef = stateLoad ? stateLoad.getReference() : mlir::Value();
        mlir::Value given;
        if (auto param = stateRef ? stateRef.getDefiningOp<mlir_ts::ParamOp>() : mlir_ts::ParamOp())
        {
            given = param->getOperand(0);
        }
        else if (auto varOp = stateRef ? stateRef.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                 varOp && !varOp.getCaptured().value_or(false) && isUnassignedSlot(varOp.getResult()))
        {
            given = varOp.getInitializer();
        }

        auto argument = given ? mlir::dyn_cast<mlir::BlockArgument>(given) : mlir::BlockArgument();
        if (!argument || argument.getArgNumber() != 0 || !mlir::isa<mlir::FunctionOpInterface>(argument.getOwner()->getParentOp()))
        {
            return false;
        }

        mlir::Type stateType = field.getObjectRef().getType();
        if (auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(stateType))
        {
            stateType = objectType.getStorageType();
        }

        llvm::ArrayRef<mlir_ts::FieldInfo> fields;
        if (auto storageType = mlir::dyn_cast<mlir_ts::ObjectStorageType>(stateType))
        {
            fields = storageType.getFields();
        }
        else if (auto tupleType = mlir::dyn_cast<mlir_ts::TupleType>(stateType))
        {
            fields = tupleType.getFields();
        }

        auto nameOf = [&](size_t index) {
            auto id = index < fields.size() ? mlir::dyn_cast_or_null<mlir::StringAttr>(fields[index].id) : mlir::StringAttr();
            return id ? id.getValue() : llvm::StringRef();
        };

        auto isState = llvm::any_of(llvm::seq<size_t>(0, fields.size()), [&](size_t index) { return nameOf(index) == ".step"; });
        auto name = nameOf(field.getPosition());
        return isState && !name.empty() && name != CAPTURED_NAME && name != "next" && name != "return" && name != "throw";
    }

    bool OwnershipInferencePass::capturedByClosure(mlir::Value root)
    {
        // the units of this function's values stored into a closure's capture box (a `const` captured by value, or a cell),
        // gathered once a run: the IR between the runs changes, and the run state goes with it (asked of every call each
        // borrow crosses, a walk each time made a long function's compile minutes long)
        if (!run.closureCapturedUnits)
        {
            auto &units = run.closureCapturedUnits.emplace();
            getFunction()->walk([&](mlir_ts::VariableOp boxOp) {
                if (!boxOp->hasAttr(CAPTURE_BOX_ATTR_NAME))
                {
                    return;
                }

                for (auto *user : boxOp->getUsers())
                {
                    auto fieldOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
                    if (!fieldOp)
                    {
                        continue;
                    }

                    for (auto *fieldUser : fieldOp->getUsers())
                    {
                        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (!storeOp || storeOp.getReference() != fieldOp.getResult())
                        {
                            continue;
                        }

                        auto value = storeOp.getValue();
                        units.insert(mlir::isa<mlir_ts::RefType>(value.getType()) ? value : countedUnitOf(value));
                        units.insert(countedUnitOf(value));
                    }
                }
            });

            // ...and what a call's callee may capture (a helper making the closure, OWN_CAPTURED_ARGS_ATTR_NAME): the
            // argument, each object or array it is read out of (`makeDrainer(h.k)` shares what is under `h` too, and
            // `makeDrainer(ks[0])` what is under `ks`, #1373), and each item of an array or tuple made for the call (an
            // array literal, a rest parameter's array, a spread)
            getFunction()->walk([&](mlir::Operation *op) {
                if (!isCall(op))
                {
                    return;
                }

                auto args = callArgs(op);
                // ...and what it keeps (OWN_PARAMS_ATTR_NAME): plain own moves the argument there, the flag counts a use
                // after the move, and the place the callee keeps it in (a global, a holder it returns, a closure's
                // object) then shares it with the caller (#1375)
                llvm::SmallVector<int32_t, 4> indices(capturedArgs(op));
                indices.append(ownedParams(op).begin(), ownedParams(op).end());
                for (auto index : indices)
                {
                    if (static_cast<size_t>(index) >= args.size())
                    {
                        continue;
                    }

                    // (a bounded walk: a value it stops short of is not counted, as before #1373)
                    llvm::SmallVector<mlir::Value, 8> pending{args[index]};
                    llvm::SmallPtrSet<mlir::Operation *, 16> seen;
                    while (!pending.empty() && seen.size() < 64)
                    {
                        auto value = pending.pop_back_val();
                        while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
                        {
                            value = castOp.getIn();
                        }

                        units.insert(countedUnitOf(value));
                        auto *def = value.getDefiningOp();
                        if (!def || !seen.insert(def).second)
                        {
                            continue;
                        }

                        if (mlir::isa<mlir_ts::CreateArrayOp, mlir_ts::CreateTupleOp>(def))
                        {
                            pending.append(def->operand_begin(), def->operand_end());
                            continue;
                        }

                        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(def);
                        auto *place = loadOp ? loadOp.getReference().getDefiningOp() : nullptr;
                        if (auto fieldOp = mlir::dyn_cast_or_null<mlir_ts::PropertyRefOp>(place))
                        {
                            pending.push_back(fieldOp.getObjectRef());
                        }
                        else if (auto elementOp = mlir::dyn_cast_or_null<mlir_ts::ElementRefOp>(place))
                        {
                            pending.push_back(elementOp.getArray());
                        }
                        else if (auto slotOp = mlir::dyn_cast_or_null<mlir_ts::VariableOp>(place);
                                 slotOp && mlir::isa<mlir_ts::ArrayType>(value.getType()))
                        {
                            // an array a local holds: what it is made of, assigned, pushed or stored into it (a spread
                            // argument, `mk(...[k])`, is copied into one element by element, #1379)
                            if (slotOp.getInitializer())
                            {
                                pending.push_back(slotOp.getInitializer());
                            }

                            for (auto *slotUser : slotOp->getUsers())
                            {
                                if (auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(slotUser); pushOp && pushOp.getOp() == slotOp.getResult())
                                {
                                    pending.append(pushOp.getItems().begin(), pushOp.getItems().end());
                                }
                                else if (auto unshiftOp = mlir::dyn_cast<mlir_ts::ArrayUnshiftOp>(slotUser);
                                         unshiftOp && unshiftOp.getOp() == slotOp.getResult())
                                {
                                    pending.append(unshiftOp.getItems().begin(), unshiftOp.getItems().end());
                                }
                                else if (auto assignOp = mlir::dyn_cast<mlir_ts::StoreOp>(slotUser);
                                         assignOp && assignOp.getReference() == slotOp.getResult())
                                {
                                    pending.push_back(assignOp.getValue());
                                }
                                else if (auto arrayLoad = mlir::dyn_cast<mlir_ts::LoadOp>(slotUser))
                                {
                                    // `ks[0] = k`
                                    for (auto *loadUser : arrayLoad->getUsers())
                                    {
                                        auto storedRef = mlir::dyn_cast<mlir_ts::ElementRefOp>(loadUser);
                                        if (!storedRef)
                                        {
                                            continue;
                                        }

                                        for (auto *refUser : storedRef->getUsers())
                                        {
                                            if (auto elementStore = mlir::dyn_cast<mlir_ts::StoreOp>(refUser);
                                                elementStore && elementStore.getReference() == storedRef.getResult())
                                            {
                                                pending.push_back(elementStore.getValue());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }

        auto unit = root ? countedUnitOf(root) : mlir::Value();
        return unit && run.closureCapturedUnits->contains(unit);
    }

    bool OwnershipInferencePass::dropsChain(mlir::Operation *drop, const Chain &chain, mlir::Operation *read, mlir::Value borrowed)
    {
        if (read && drop == read)
        {
            return false; // a call that returns a borrow has not destroyed it by returning it
        }

        // a chain whose places are not known (a borrowing call's result): what a release frees is what
        // the released value's type can hold, so one that cannot hold the borrowed value's type does not
        // free it (TSLANG 84)
        auto borrowedValue = borrowed ? borrowed : (read && read->getNumResults() == 1 ? read->getResult(0) : mlir::Value());
        auto module = drop->getParentOfType<mlir::ModuleOp>();
        if (chain.anyPlace && !isCall(drop))
        {
            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(drop); releaseSlotOp && borrowedValue)
            {
                auto slotType = mlir::cast<mlir_ts::RefType>(releaseSlotOp.getSlot().getType()).getElementType();
                return typeMayHold(module, slotType, borrowedValue.getType());
            }

            // pop, shift, splice, `length =`: what goes is elements of that array, and what they own - not a
            // borrow of a type no element can hold (`grid.length = 0` of an `int[]`, TSLANG 237)
            if (borrowedValue && drop->getNumOperands() > 0 && !mlir::isa<mlir_ts::SwapOp>(drop))
            {
                auto refType = mlir::dyn_cast<mlir_ts::RefType>(drop->getOperand(0).getType());
                auto arrayType = refType ? mlir::dyn_cast<mlir_ts::ArrayType>(refType.getElementType()) : mlir_ts::ArrayType();
                if (arrayType)
                {
                    return typeMayHold(module, arrayType.getElementType(), borrowedValue.getType());
                }
            }

            return true;
        }

        // An exchange frees nothing, but what a borrow of either place reads is the other place's
        // now, under another root perhaps, which may end first (spec 42)
        if (auto swapOp = mlir::dyn_cast<mlir_ts::SwapOp>(drop))
        {
            return llvm::any_of(swapOp->getOperands(), [&](mlir::Value place) {
                return overwritesChain(swappedPosition(place), place.getType(), chain);
            });
        }

        if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(drop))
        {
            // An assignment to a captured variable destroys its old value, which is reached only
            // through a read of the variable's cell: a root this function does not own.
            auto slot = releaseSlotOp.getSlot();
            if (isCellVariable(slot) || isLoadedCell(slot))
            {
                return !chain.owned();
            }

            // An assignment to a global destroys its old value and all that value owns. A root this
            // function does not own - `this`, a parameter, a global's or a field's value - may be
            // that very block, or under it (spec 29). A root this function made cannot. An immortal
            // global's one store is its initializer, whose old value is the empty one (spec 25).
            // Its old value frees only what its type can hold: `text += name` of a string global frees no object
            // of `for (let { name } of as)` borrowed from a global `as` (TSLANG 84, #1208)
            if (auto addressOfOp = slot.getDefiningOp<mlir_ts::AddressOfOp>())
            {
                if (addressOfOp->hasAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME) || chain.owned())
                {
                    return false;
                }

                if (borrowedValue)
                {
                    auto globalType = mlir::cast<mlir_ts::RefType>(slot.getType()).getElementType();
                    return typeMayHold(module, globalType, borrowedValue.getType());
                }

                return true;
            }

            // `x.value = ...` through any handle, of any type, may replace the payload another
            // handle reads (spec 23.3): a handle converts to one of a base class's type
            if (slot.getDefiningOp<mlir_ts::SharedValueRefOp>())
            {
                return llvm::any_of(chain.places, [&](auto &place) { return place.first == Chain::SharedValue; });
            }

            // An element of an array made here and not yet given a name (the rest of `const [w0, ...ws] = words`,
            // filled element by element): no borrow read before it was made is under it, unless read out of it
            if (auto elementRefOp = slot.getDefiningOp<mlir_ts::ElementRefOp>())
            {
                auto array = rootOf(elementRefOp->getOperand(0));
                if (mlir::isa_and_nonnull<mlir_ts::NewArrayOp, mlir_ts::CreateArrayOp, mlir_ts::NewEmptyArrayOp>(
                        array.getDefiningOp()) &&
                    llvm::none_of(chain.roots, [&](auto &root) { return root.first == array; }))
                {
                    return false;
                }
            }

            int64_t position = -1;
            mlir::Type fieldClass;
            if (auto propertyRefOp = slot.getDefiningOp<mlir_ts::PropertyRefOp>())
            {
                position = propertyRefOp.getPosition();
                fieldClass = fieldOwnerStorage(propertyRefOp);
            }
            else if (isInterfaceField(slot))
            {
                position = Chain::InterfaceField;
            }

            return overwritesChain(position, slot.getType(), chain, fieldClass);
        }

        if (isCall(drop))
        {
            if (callNoDrops(drop))
            {
                return false;
            }

            // stable fields - private ones nothing writes after construction (TSLANG 73), and `readonly` ones,
            // which only their class's constructor writes - read off a parameter, `this` or a local this
            // function owns, one after another (`o.mid.inner`): no call overwrites any of them, and each is
            // released only with its object. The caller holds a parameter's object while this function runs;
            // a local's ends where it is released, assigned or moved away (rootEnds), not inside a call that
            // borrows it. Not a local a closure may assign through its cell.
            // Before the closures below: a closure that runs may free what is under the root, but no stable field, nor
            // the root itself (`job.step(this.world)` of a `step` that keeps its `Shared<World>`, which made `this` a
            // root a closure captures: #2005)
            if (read && !chain.anyPlace && readsStableFieldsOfHeldRoot(read, chain))
            {
                return false;
            }

            // the borrow itself given to a callee that only goes down from it (`invert(node.left)` of a function that
            // exchanges the two sides of what it is given, #2863): it may free what is under the object, never the object.
            // (not with the counting fallback, under which two places may hold one object)
            if (read && read->getNumResults() == 1 && !countsFallback && placeReadOf(read->getResult(0)) &&
                (!borrowed || rootOf(borrowed) == read->getResult(0)) && callReachesDownOnly(drop))
            {
                auto args = callArgs(drop);
                auto given = false;
                if (llvm::all_of(args, [&](mlir::Value arg) {
                        auto isBorrow = rootOf(arg) == read->getResult(0);
                        given |= isBorrow;
                        return isBorrow || holdsNoBlock(arg) || callReachesNothingBy(drop, arg) ||
                               !typeMayHold(module, arg.getType(), read->getResult(0).getType());
                    }) && given)
                {
                    return false;
                }
            }

            // --own-fallback=count: a root a closure captures - a local this function made, which plain own moves into a
            // closure that escapes and never reads again, is counted and shared with it here. Any call may run the closure
            // (kept anywhere: `k12.run()` calling a `Shared` field), and it may free what is under the root: no summary of
            // the call's places says so (#1367: a for-of element of `k13.arr`, emptied by `() => k13.drain()`)
            if (countsFallback && llvm::any_of(chain.roots, [&](auto &root) { return capturedByClosure(root.first); }))
            {
                return true;
            }

            // the object a WeakRef refers to (spec 84): owned anywhere, so freed by any call that may
            // drop, unless all it overwrites are fields that cannot hold it
            if (read && mlir::isa<mlir_ts::WeakRefDerefOp>(read))
            {
                auto targetType = mlir::cast<mlir_ts::WeakRefType>(read->getOperand(0).getType()).getElementType();
                if (auto places = callDropFields(drop))
                {
                    return llvm::any_of(*places, [&](auto &place) {
                        auto refType = mlir::dyn_cast<mlir_ts::RefType>(place.second);
                        return !refType || typeMayHold(module, refType.getElementType(), targetType);
                    });
                }

                return true;
            }

            // nor a field of a generator's state, read off the state its method runs on
            if (read && !chain.anyPlace && readsRunningGeneratorState(read))
            {
                return false;
            }

            // a call given a closure may run it, and its box may hold anything
            auto givenClosure = llvm::any_of(drop->getOperands(), holdsCaptures);
            auto mayDrop = true;
            // A caught value is the exception's until the catch ends: a throw takes what it throws
            // (a borrow cannot be thrown), so nothing a call reaches holds it but what it is given
            // (not a chain with no root known, `k.at(0)` of a module-level `k`: nothing to say it reaches nothing)
            auto caught = !chain.roots.empty() && llvm::all_of(chain.roots, [&](auto &root) {
                return root.second != Chain::NotOwned || isCaughtValue(root.first);
            });
            if (caught && !givenClosure)
            {
                auto &fromRead = derivedFrom(borrowed ? borrowed : read->getResult(0));
                // (with what a lent source was read under: `k.drain(k.at(0))` reaches `k`'s elements)
                llvm::SetVector<mlir::Value> sources;
                auto known = lentSources(chain, sources);
                // ...an operand made of a source, or a call's result lent by one (`k.self()`, `k.first()`: `this` or
                // a field of `k` lent back, which reaches what `k` holds - TSLANG 240, `k.self().add2(k.arr[0])`)
                llvm::DenseSet<mlir::Operation *> localsSeen;
                std::function<bool(mlir::Value, int)> reaches = [&](mlir::Value operand, int depth) {
                    // (a borrowing object: what its constructor was given, which its fields hold - `new Builder(meshes[1])
                    // .replace(meshes[1].faces)` of a `replace` that sets `this.mesh.faces`, #2412)
                    if (auto *object = borrowingObjectIn(objectOfMethod(operand), drop))
                    {
                        return depth >= 8 || llvm::any_of(object->borrowedArgs, [&](mlir::Value given) {
                                   return !fromRead.contains(given) && reaches(given, depth + 1);
                               });
                    }

                    if (llvm::any_of(sources, [&](mlir::Value source) { return derivedFrom(source).contains(operand); }))
                    {
                        return true;
                    }

                    // (a virtual call's `this` and method, `k.self().drain(x)` of an overridden `drain`: the object they
                    // are read off)
                    // (not the borrow itself as the `this`: `c.twice()` of `const c = h.c` is given `c`, not `h`)
                    operand = objectOfMethod(operand);
                    if (fromRead.contains(operand))
                    {
                        return false;
                    }

                    if (llvm::any_of(sources, [&](mlir::Value source) {
                            return derivedFrom(source).contains(operand) || readsSameGlobal(source, operand) ||
                                   storedFromSource(rootOf(operand), source, drop);
                        }))
                    {
                        return true;
                    }

                    // (a generator's state, stepped - `it.next()` of an `it = g(k13)`: its body runs on what the call
                    // that made it was given, held in its capture box, #1378)
                    if (auto *maker = depth < 8 ? generatorMakerOf(rootOf(operand)) : nullptr)
                    {
                        // (not the read itself given to it, `each(h.items)` stepped by its for-of: the generator borrows
                        // that, and is checked as such)
                        auto makerArgs = callArgs(maker);
                        return llvm::any_of(makerArgs, [&](mlir::Value arg) {
                            return !fromRead.contains(arg) && arg != read->getResult(0) && reaches(arg, depth + 1);
                        });
                    }

                    // (a local: what it was given, `let x = t.get(); const z = t.l.a; x.setA()` as `t.get().setA()`)
                    auto localLoad = rootOf(operand) ? rootOf(operand).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
                    auto local = localLoad ? localLoad.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                    if (local && depth < 8)
                    {
                        if (!localsSeen.insert(local).second)
                        {
                            return false;
                        }

                        auto givenReaches = [&](mlir::Value given) {
                            return given && !fromRead.contains(given) && reaches(given, depth + 1);
                        };
                        return givenReaches(declaredValueOf(local)) ||
                               llvm::any_of(local.getResult().getUsers(), [&](mlir::Operation *user) {
                                   return isAssignmentOf(user, local) &&
                                          reachableAfter(user, drop, llvm::ArrayRef<mlir::Operation *>{}) &&
                                          givenReaches(mlir::cast<mlir_ts::StoreOp>(user).getValue());
                               });
                    }

                    auto *lender = depth < 8 ? borrowingCall(rootOf(operand)) : nullptr;
                    if (!lender)
                    {
                        return depth >= 8;
                    }

                    auto args = callArgs(lender);
                    return llvm::any_of(resultBorrowsAll(lender), [&](int32_t index) {
                        return static_cast<size_t>(index) >= args.size() || reaches(args[index], depth + 1);
                    });
                };
                mayDrop = !known || llvm::any_of(drop->getOperands(), [&](mlir::Value operand) {
                    return !fromRead.contains(operand) && reaches(operand, 0);
                });
            }

            // Callees that destroy only the old values of places they overwrite drop the chain as
            // those stores would here. Not a chain whose places are not all known (a borrowing
            // call's result is somewhere under its arguments). A closure the call runs and does not
            // keep is one of its callback parameter's family, whose bodies its places count (spec 52)
            auto keepsClosure = givenClosure && llvm::any_of(drop->getOperands(), [&](mlir::Value operand) {
                                    return holdsCaptures(operand) && isKeptArgument(drop, operand);
                                });
            // ...and a chain whose places are not known, by the types those places hold (TSLANG 84)
            if (mayDrop && !keepsClosure && chain.anyPlace && borrowedValue)
            {
                if (auto places = callDropFields(drop))
                {
                    mayDrop = llvm::any_of(*places, [&](auto &place) {
                        if (place.first == OWN_CAPTURED_STRING_POSITION || place.first == OWN_CAPTURED_CELL_POSITION)
                        {
                            return true;
                        }

                        auto placeType = place.second;
                        if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(placeType))
                        {
                            placeType = refType.getElementType();
                        }

                        return typeMayHold(module, placeType, borrowedValue.getType());
                    });
                }
            }

            if (mayDrop && !keepsClosure && !chain.anyPlace)
            {
                if (auto places = callDropFields(drop))
                {
                    // a captured string assigned frees that string only: a borrow of anything else
                    // is not it, nor under it (spec 52)
                    auto value = borrowed ? borrowed : (read ? read->getResult(0) : mlir::Value());
                    auto notString = value && mlir::isa<mlir_ts::ArrayType, mlir_ts::ClassType, mlir_ts::TupleType,
                                                        mlir_ts::ObjectType, mlir_ts::InterfaceType>(value.getType());
                    auto owners = callDropFieldOwners(drop);
                    auto classes = callDropFieldClasses(drop);
                    auto index = 0u;
                    mayDrop = llvm::any_of(*places, [&](auto &place) {
                        // a place an argument owns, of an object apart from the chain (TSLANG 216)
                        auto owner = index < owners.size() ? owners[index] : -1;
                        auto fieldClass = index < classes.size() ? classes[index] : mlir::Type();
                        index++;
                        if (owner >= 0 && overwritesChain(place.first, place.second, chain, fieldClass) &&
                            argumentOwnsApart(drop, owner, chain))
                        {
                            return false;
                        }

                        if (place.first == OWN_CAPTURED_STRING_POSITION)
                        {
                            return !notString;
                        }

                        // a captured object assigned frees what only its cell owns: a chain read through
                        // a captured variable's cell may be under it, nothing else (OWN_CAPTURED_CELL_POSITION)
                        if (place.first == OWN_CAPTURED_CELL_POSITION)
                        {
                            return llvm::any_of(chain.roots, [](auto &root) {
                                auto loadOp = root.first.template getDefiningOp<mlir_ts::LoadOp>();
                                auto through = loadOp ? loadOp.getReference() : mlir::Value();
                                return isCellVariable(root.first) || isLoadedCell(root.first) ||
                                       (through && (isCellVariable(through) || isLoadedCell(through)));
                            });
                        }

                        return overwritesChain(place.first, place.second, chain, fieldClass);
                    });
                }
            }

            return mayDrop;
        }

        // pop, shift, splice, `length =`; push and unshift on an array reached through a handle
        auto refType = mlir::dyn_cast<mlir_ts::RefType>(drop->getOperand(0).getType());
        auto arrayType = refType ? mlir::dyn_cast<mlir_ts::ArrayType>(refType.getElementType()) : mlir_ts::ArrayType();
        if (!arrayType)
        {
            return true;
        }

        return llvm::any_of(chain.places, [&](auto &place) {
            auto placeType = mlir::dyn_cast<mlir_ts::RefType>(place.second);
            return place.first == -1 && placeType && placeType.getElementType() == arrayType.getElementType();
        });
    }

    bool OwnershipInferencePass::copiesInto(mlir::Operation *call, mlir::Value value)
    {
        // given once: a copy given twice would have two owners. Not an invoke, whose release after
        // it would go on the normal path only.
        return (isCopyableValueAt(call, value.getType()) || isHandle(value)) && !mlir::isa<mlir_ts::InvokeOp>(call) &&
               llvm::count(call->getOperands(), value) == 1;
    }

    bool OwnershipInferencePass::isAwaitResultStore(mlir_ts::StoreOp storeOp)
    {
        // `await f(x)` runs the call in an `async.execute` region, which the async lowering outlines
        // into a `func.func` given a reference to the caller's local, and stores the value through
        // it for the code after the await to read. The outlined function's temporaries (`x`) are
        // released when it ends, so what borrows them cannot be given back as it is.
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(storeOp.getReference());
        auto *owner = argument ? argument.getOwner() : nullptr;
        return owner && owner->isEntryBlock() && owner->getParentOp() &&
               owner->getParentOp()->getName().getStringRef() == "func.func";
    }

    bool OwnershipInferencePass::capturedByAdapter(mlir::Operation *kept, mlir::Value value)
    {
        if (!mlir::isa<mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(value.getType()))
        {
            return false;
        }

        // the box: `ts.Capture` of the value, or by now a capture box local its field is stored into
        mlir::Value box;
        if (auto captureOp = mlir::dyn_cast<mlir_ts::CaptureOp>(kept))
        {
            box = captureOp.getResult();
        }
        else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(kept))
        {
            auto fieldRef = storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
            auto boxVar = fieldRef ? fieldRef.getObjectRef().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            if (boxVar && boxVar->hasAttr(CAPTURE_BOX_ATTR_NAME) && rootOf(storeOp.getValue()) == rootOf(value))
            {
                box = boxVar.getResult();
            }
        }

        if (!box)
        {
            return false;
        }

        return llvm::any_of(box.getUsers(), [](mlir::Operation *user) {
            auto bindOp = mlir::dyn_cast<mlir_ts::CreateBoundFunctionOp>(user);
            auto funcRef = bindOp ? bindOp.getFunc().getDefiningOp<mlir_ts::SymbolRefOp>() : mlir_ts::SymbolRefOp();
            return funcRef && funcRef.getIdentifier().starts_with(".value_adapter.");
        });
    }

    bool OwnershipInferencePass::storesCopyOf(mlir::Operation *store, mlir::Value value)
    {
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(store);
        if (!storeOp || storeOp.getValue() != value || !(isCopyableValueAt(store, value.getType()) || isHandle(value)) ||
            !(isPlace(storeOp.getReference()) || isAwaitResultStore(storeOp)))
        {
            return false;
        }

        // a retained one is copyForRetain's: the retain becomes the copy
        return llvm::none_of(value.getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::RetainOp>(user); });
    }

    mlir::Operation *OwnershipInferencePass::outerBorrowingCallOf(mlir::Operation *taker, mlir::Value read)
    {
        // an operand of the taker made by a call whose result is a borrow of one argument, that of another such
        // call, ... down to the read: the outermost of those calls
        for (auto operand : taker->getOperands())
        {
            mlir::Operation *outer = nullptr;
            auto *producer = operand.getDefiningOp();
            for (auto depth = 0; depth < 8 && producer && producer->getNumResults() == 1 && isCall(producer) &&
                                 !isRecordResult(producer);
                 ++depth)
            {
                auto borrows = resultBorrowsAll(producer);
                auto args = callArgs(producer);
                if (borrows.size() != 1 || borrows.front() < 0 || static_cast<size_t>(borrows.front()) >= args.size())
                {
                    break;
                }

                outer = outer ? outer : producer;
                auto argument = args[borrows.front()];
                if (argument == read || rootOf(argument) == read)
                {
                    return outer;
                }

                producer = argument.getDefiningOp();
            }
        }

        return nullptr;
    }

    // Is `ref` a field of a class object, of an object type's or one an interface always has (objectFieldOf, below)?
    static bool isObjectField(mlir::Value ref);

    bool OwnershipInferencePass::checkPlaceRead(mlir::Operation *read, llvm::SetVector<mlir::Operation *> &toErase)
    {
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read);
        auto place = loadOp ? describePlace(loadOp.getReference()) : describeCall(read);
        auto result = read->getResult(0);
        // A handle read rc counts (spec 23.3): its counted uses are copies (walkBorrowed), and the
        // release of the old value a counted store makes, right before it stores the retained
        // read, cannot free the block read: it holds the retain's count by then
        // (`Shared.count(q.child = p.child)`).
        auto countedHandle = isHandle(result) && handleReadUses(result).counted;
        llvm::SmallPtrSet<mlir::Operation *, 4> countedStoreReleases;
        if (countedHandle)
        {
            collectCountedStoreReleases(result, countedStoreReleases);
        }

        llvm::StringRef name;
        llvm::SmallVector<BorrowUse> uses;
        llvm::SmallVector<mlir::Operation *> bookkeeping;
        mlir_ts::VariableOp letKeeps;
        mlir::Operation *letKept = nullptr;
        // the local that borrows the read, and its declaration or the assignment that gives it the read
        mlir_ts::VariableOp assignedLet;
        mlir::Operation *assignment = nullptr;
        // A result that borrows arrives with rc's temporary release, or rc's consuming `let`, and
        // in a function returning a borrow of the same parameter it may go out with rc's retain.
        auto walk = [&]() {
            name = ownerName(result);
            uses.clear();
            bookkeeping.clear();
            letKeeps = {};
            letKept = nullptr;
            assignedLet = {};
            assignment = nullptr;
            Keeping keeping{&bookkeeping, run.returnsBorrowOf >= 0 && borrowedParam(result) == run.returnsBorrowOf};
            return walkBorrowed(result, read, uses, [&](mlir::Operation *user, llvm::ArrayRef<mlir::Operation *> kills) {
                auto borrower = borrowerOf(user, /*consumed=*/true);
                // (the store that declares a local declared in a `try` is its declaration)
                if (!borrower || (borrower.getOperation() != user && !declarationRetainOf(user)))
                {
                    // assigned to a `let` given only borrows (TSLANG 56): the `let` borrows it from the
                    // assignment on, and rc's retain for the assignment goes
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                    auto operand = storeOp ? storeOp.getValue()
                                           : (mlir::isa<mlir_ts::RetainOp>(user) ? user->getOperand(0) : mlir::Value());
                    auto assigned = operand && rootOf(operand) == rootOf(result) ? borrowingAssignmentOf(user, operand)
                                                                                 : mlir_ts::VariableOp();
                    if (!assigned)
                    {
                        return false;
                    }

                    if (!storeOp)
                    {
                        bookkeeping.push_back(user);
                        return true;
                    }

                    borrower = assigned;
                }

                assignedLet = borrower;
                assignment = user;

                name = varName(borrower);
                if (auto *keeps = collectBorrowerUses(borrower, kills, uses, bookkeeping, user); keeps && !letKept)
                {
                    letKept = keeps;
                    letKeeps = borrower;
                }

                return true;
            }, keeping, countedHandle);
        };

        auto *kept = walk();

        // A value taken out of a field of the object a place holds, by the store that gives the place
        // that value (`this.head = this.head.next`): the store's release frees the object, so the
        // field is emptied right before it and the value is the place's. Nothing else may keep the
        // value, or use it after the store through what was read here.
        if (FieldTake splice; !countedHandle && splicedFieldTakeOf(read, splice))
        {
            takenOps.insert(splice.retain);
            kept = walk();
            takenOps.clear();
            auto *after = kept ? kept : letKept;
            for (auto &use : uses)
            {
                if (!after && use.op != splice.retain && reachableAfter(splice.taker, use.op, use.kills))
                {
                    after = use.op;
                }
            }

            if (after)
            {
                reportPlaceBorrowEscapes(after, name, place);
                return false;
            }

            if (!dryRun)
            {
                // (an object an append-only global keeps too is not freed: it keeps its field, and the
                // value is made immortal - ts.TakeOutOfField)
                mlir::OpBuilder builder(splice.release);
                takeOutOfField(builder, splice.release->getLoc(), splice.field);
            }

            bookkeeping.push_back(splice.retain);
            toErase.insert(bookkeeping.begin(), bookkeeping.end());
            return true;
        }

        // A value taken out of a field of an owning record local by one move, the field read again
        // by nothing before the local ends (spec 48): the `value` of the record `next()` returns, in
        // a `for...of` or a spread that keeps what a generator yields
        // nothing is taken out of a field a back-reference is stored into (spec 70): what it holds may
        // borrow the object it is in. Such a read stays a borrow, bounded by the object
        auto readRef = mlir::isa<mlir_ts::LoadOp>(read) ? mlir::cast<mlir_ts::LoadOp>(read).getReference() : mlir::Value();
        // ...nor out of a field of an object another local still names after the read (`let n2 = n;
        // o.v = n2.v; ... n.v`, fuzz 956382): `n` is read through its new owner, and would read the
        // emptied field
        auto backReference = readRef && (isBackReferenceField(readRef) || aliasReadAfter(read, readRef));
        FieldTake take;
        if ((kept || letKept) && !countedHandle && !backReference && fieldTakeOf(read, kept ? kept : letKept, take))
        {
            takenOps.insert(take.retain);
            takenOps.insert(take.taker);
            kept = walk();
            takenOps.clear();
            if (kept || letKept || !fieldTakeHolds(read, take, uses))
            {
                take = {};
                kept = walk();
            }
        }

        // ...or out of a field of a call's own result, released as a temporary right after the read
        // (spec 63): `init ?? next(xs, 0).value`. The temporary frees nothing of it then, so nothing
        // after the move can see the release.
        if (!take.taker && kept && !countedHandle && !backReference && temporaryFieldTakeOf(read, kept, take))
        {
            takenOps.insert(take.retain);
            takenOps.insert(take.taker);
            kept = walk();
            takenOps.clear();
            auto usedAfter = llvm::any_of(uses, [&](auto &use) {
                return use.op != take.taker && use.op != take.retain && reachableAfter(take.taker, use.op, use.kills);
            });
            // A call's own result, or `new`'s counted here, may still have owners besides this one:
            // a value counted (--own-fallback=count, here or in the callee's module) has extra
            // owners, and its field is theirs too. ts.TakeOutOfField, in every own build, empties the
            // field only of an object its release frees, and otherwise gives what the field holds an
            // owner. `new`'s own object made here has no other owner: its field is emptied as before,
            // and the object may still go on the stack (StackPromotionPass). A value reached only
            // through a type descriptor cannot be given an owner under own (a tagged union's payload,
            // a closure): no counted object has a field of one (countedGroup, mayHoldDescriptorField),
            // so TakeOutOfField empties it.
            auto takeObject = take.field.getDefiningOp<mlir_ts::PropertyRefOp>().getObjectRef();
            auto takeFieldType = mlir::cast<mlir_ts::RefType>(take.field.getType()).getElementType();
            auto byTakeOp = mlir::isa<mlir_ts::ClassType, mlir_ts::ObjectType>(takeObject.getType()) && !isNewMadeHere(takeObject);
            if (kept || letKept || usedAfter)
            {
                take = {};
                kept = walk();
            }
            else
            {
                if (!dryRun)
                {
                    // (right after the read: rc's retain of it is erased with the bookkeeping). An object
                    // that may have other owners gives the value its owner right at the read too: the
                    // taker may drop the value before the temporary's release (`new Shared<V>(g().v)`
                    // made in a loop's body and never read is released at once, #1260), and a count
                    // added after that would be added to a freed block.
                    auto *at = take.emptyAtRead || byTakeOp ? read->getNextNode() : take.release;
                    mlir::OpBuilder builder(at);
                    if (byTakeOp)
                    {
                        builder.create<mlir_ts::TakeOutOfFieldOp>(at->getLoc(), takeObject, take.field);
                    }
                    else
                    {
                        auto empty = builder.create<mlir_ts::DefaultOp>(at->getLoc(), takeFieldType);
                        builder.create<mlir_ts::StoreOp>(at->getLoc(), empty, take.field);
                    }
                }

                bookkeeping.push_back(take.retain);
                toErase.insert(bookkeeping.begin(), bookkeeping.end());
                return true;
            }
        }

        // ...or out of a place refilled before the taker has what it held (spec 77): `[data, this.data]
        // = [this.data, data]`. The refill's release would free it: the value is handed over instead,
        // and the refill leaves nothing of it in the place.
        mlir::Operation *refill = nullptr;
        if (!take.taker && kept && !countedHandle && !backReference && refilledFieldTakeOf(read, kept, take, refill))
        {
            takenOps.insert(take.retain);
            takenOps.insert(take.taker);
            kept = walk();
            takenOps.clear();
            auto usedAfter = llvm::any_of(uses, [&](auto &use) {
                return use.op != take.taker && use.op != take.retain && reachableAfter(take.taker, use.op, use.kills);
            });
            if (kept || letKept || usedAfter)
            {
                take = {};
                refill = nullptr;
                kept = walk();
            }
            else
            {
                bookkeeping.push_back(take.retain);
                bookkeeping.push_back(refill);
                toErase.insert(bookkeeping.begin(), bookkeeping.end());
                return true;
            }
        }

        // ...or given to a call that keeps it, whose result refills the field right after (`this.head =
        // new Node(v, this.head)`, `t.left = insert(t.left, v)`): the field is given up before the call,
        // and the refill's release frees what it holds then - nothing, unless the callee put something
        // there through another way to the object.
        if (FieldTake called; !take.taker && kept && !letKept && !countedHandle && !backReference &&
                              calledFieldTakeOf(read, kept, called))
        {
            takenOps.insert(called.taker);
            auto *stillKept = walk();
            takenOps.clear();
            // (rc's release of the read after the call is bookkeeping, not a use)
            auto usedAfter = llvm::any_of(uses, [&](auto &use) {
                return use.op != called.taker && !llvm::is_contained(bookkeeping, use.op) &&
                       reachableAfter(called.taker, use.op, use.kills);
            });
            if (!stillKept && !letKept && !usedAfter)
            {
                if (!dryRun)
                {
                    mlir::OpBuilder builder(called.taker);
                    // a text read out of a place may be the object's own (`this.b = add(this.b, this.b.s)`), which the
                    // callee frees: the call reads a copy of it
                    for (auto &operand : called.taker->getOpOperands())
                    {
                        auto text = operand.get();
                        if (mlir::isa<mlir_ts::StringType>(text.getType()) && !isFresh(text) && !holdsNoBlock(text) &&
                            placeReadOf(text))
                        {
                            builder.setInsertionPoint(called.taker);
                            auto copy = builder.create<mlir_ts::StringCopyOp>(called.taker->getLoc(), text.getType(), text);
                            operand.set(copy);
                            builder.setInsertionPointAfter(called.taker);
                            builder.create<mlir_ts::ReleaseOp>(called.taker->getLoc(), copy);
                        }
                    }

                    builder.setInsertionPoint(called.taker);
                    takeOutOfField(builder, called.taker->getLoc(), called.field);
                }

                toErase.insert(bookkeeping.begin(), bookkeeping.end());
                return true;
            }

            kept = walk();
        }

        if (take.taker)
        {
            bookkeeping.push_back(take.retain);
        }
        else if (kept || letKept)
        {
            // a closure an adapter this compiler made captures (the `.value_adapter.` of each element of `(() =>
            // s32)[]` given as `(() => number)[]`, castArrayElementwise): the adapter's box owns what it captures, so
            // rc's retain before the capture is kept, as an extra owner the box's release takes away (TSLANG 220)
            if (dryRun && kept && capturedByAdapter(kept, result))
            {
                fn.adapterCaptures.insert(read);
            }

            // ...the same string handed back by calls that return a borrow of what they are given, on its way there
            // (`ys.push(id(xs[0]))`, `o.s = id(xs[0])` of `id(s) { return s; }`): the outermost call's result is
            // what is copied. It was refused ("a value that borrows the result of 'id' cannot be stored")
            // (or the read is such a call itself, `ys.push(first(xs))`; a push or an unshift keeps what it is given as a
            // call that keeps it does, and a `let` that owns what it holds as a place does - when no retain is there to
            // become the copy, copyForRetain's)
            auto *borrowingCall = dryRun && kept ? outerBorrowingCallOf(kept, result) : nullptr;
            if (!borrowingCall && dryRun && kept && isCall(read) && !resultBorrowsAll(read).empty())
            {
                borrowingCall = read;
            }

            auto copiedInto = [&](mlir::Value value) {
                if (llvm::any_of(value.getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::RetainOp>(user); }))
                {
                    return false;
                }

                if ((mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(kept) || isCall(kept)) && copiesInto(kept, value))
                {
                    return true;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(kept);
                auto varOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                return storesCopyOf(kept, value) ||
                       (varOp && storeOp.getValue() == value && varOp->hasAttr(OWNED_LOCAL_ATTR_NAME) &&
                        !varOp.getCaptured().value_or(false) && isCopyableValueAt(kept, value.getType()));
            };

            // (with --own-fallback=count, one that cannot be copied - an object - is counted instead, as the same
            // object kept straight out of the array is: the keeper takes a count of its own)
            // (one call, given the read itself: a call between - `id(id(xs[1]))` - is released as rc's convention has
            // it, a reference own's callee never gave it, and the counted read keeps that release)
            auto countedInto = [&](mlir::Value value) {
                auto *lender = value.getDefiningOp();
                auto givenTheRead = false;
                if (lender && isCall(lender) && mlir::isa<mlir_ts::LoadOp>(read) && placeReadOf(result) == read)
                {
                    auto lenderArgs = callArgs(lender);
                    auto borrows = resultBorrowsAll(lender);
                    givenTheRead = borrows.size() == 1 && borrows.front() >= 0 &&
                                   static_cast<size_t>(borrows.front()) < lenderArgs.size() &&
                                   rootOf(lenderArgs[borrows.front()]) == result;
                }

                if (!countsFallback || !givenTheRead || isCopyableValueAt(kept, value.getType()) || isHandle(value) ||
                    mlir::isa<mlir_ts::InvokeOp>(kept) ||
                    llvm::any_of(value.getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::RetainOp>(user); }))
                {
                    return false;
                }

                // (a `let` given it is counted with its group, or not: countedGroup - not here)
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(kept);
                return llvm::count(kept->getOperands(), value) == 1 &&
                       (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>(kept) || isCall(kept) ||
                        (storeOp && storeOp.getValue() == value && isPlace(storeOp.getReference())));
            };

            // (once: the read and the call it is lent to both reach the keeper)
            if (borrowingCall && (copiedInto(borrowingCall->getResult(0)) || countedInto(borrowingCall->getResult(0))) &&
                !llvm::is_contained(run.callCopies, std::make_pair(borrowingCall, kept)))
            {
                run.callCopies.push_back({borrowingCall, kept});
            }
            // a string given to a call that keeps it: the call takes a copy (spec 22)
            else if (dryRun && kept && isCall(kept) && copiesInto(kept, result))
            {
                run.callCopies.push_back({read, kept});
            }
            // ...and, with --own-fallback=count, a read that cannot be copied given to a call that keeps
            // it: a count of its own for the callee, as a handle's, when the repair counts it
            else if (dryRun && countsFallback && kept && isCall(kept) && !copiesInto(kept, result) &&
                     !isCopyableValueAt(kept, result.getType()) && !isHandle(result) &&
                     !mlir::isa<mlir_ts::InvokeOp>(kept) &&
                     llvm::count_if(kept->getOperands(), [&](mlir::Value operand) { return rootOf(operand) == result; }) == 1)
            {
                run.callCopies.push_back({read, kept});
            }

            // ...and one stored into a place rc does not retain it for, as a yield's record field
            // (`if (c) yield v` of a string `v` the generator's state holds): the place takes a copy,
            // or a handle a count (spec 50)
            if (dryRun && kept && storesCopyOf(kept, result))
            {
                run.callCopies.push_back({read, kept});
            }

            if (!kept && isAssignmentOf(letKept, letKeeps))
            {
                // a candidate for a holder of its fresh values (TSLANG 66)
                if (dryRun)
                {
                    splitLetCandidates.insert(letKeeps);
                }

                reportPlaceBorrowerAssigned(letKept, varName(letKeeps), place);
            }
            else
            {
                // `this` of a generator method's step, given to a call whose result the generator keeps (`yield*
                // this.range()`): the generator owns its `this` unless both methods say they borrow it (TSLANG 159)
                auto thisRef = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
                auto generatorThis = thisRef && fieldName(thisRef) == "." THIS_NAME && kept;
                // --own-fallback=count: a `let` borrowing a place's read that is stored, returned or captured is the
                // report's subject - not a borrow, it keeps rc's ops (its retain and its releases), counted (USER RULING
                // 2026-12-09). Not a call's result: the caller armed what it holds (holdReadUntilExit), and the `let`
                // goes with it; nor a `let` given the read through a call that lends it (`let n = g(h.n)`): that call's
                // result is held. Only one declared from the read, or from the merge a destructuring makes of it (`let [a] =
                // pair`). (Only then: an empty scope would take away the subject a caller armed.)
                std::optional<SubjectScope> subject;
                auto letInit = letKeeps ? declaredValueOf(letKeeps) : mlir::Value();
                auto letRoot = letInit ? rootOf(letInit) : mlir::Value();
                // (a merge only when the `let` is counted so, not a `?:` of two reads: that one keeps its caller's subject)
                if (!kept && loadOp && letRoot &&
                    (letRoot == result || (mlir::isa<mlir::BlockArgument>(letRoot) && countable(letKeeps.getResult()))))
                {
                    subject.emplace(*this, letKeeps.getResult());
                }

                // (what a call hands back of what it was given, `const t = list.sort()`, kept: an object or an array is
                // counted, as --own-fallback=count counts it, where neither a move nor a borrow is proven)
                OverwriteReportScope counted(*this, (trialRun || countingMode()) && isCall(read) && !resultBorrowsAll(read).empty() && !isHandle(result) &&
                                                        mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType>(result.getType()));
                reportPlaceBorrowEscapes(kept ? kept : letKept, name,
                                         generatorThis ? llvm::StringRef("the generator's 'this' (a generator method that "
                                                                         "keeps a generator of 'this' needs "
                                                                         "@borrows(\"this\") on both methods)")
                                                       : llvm::StringRef(place));
            }

            return false;
        }

        auto chain = chainOf(read);
        // A call given the borrow is a use of it for as long as the callee runs, so a call that
        // may destroy it is a use after that, whatever the order of its arguments. The function
        // value it goes through is only read as it starts.
        // A use through a `let` that takes the borrow at `use.start` sees it at the drop only when the drop
        // is reached from there before the `let` is given something else (TSLANG 56: `cur = this.b` ahead
        // of `this.a = new V(5)` in each round of the loop, and `cur.x` after it reads `this.b`).
        // A value read out of the `let` before that (`const keep = cur; cur = this.b; this.a = ...; keep.x`, or
        // a read given to a call with the drop among its arguments) holds it still: the read reaches the drop,
        // and the use is reached from the drop before the read runs again.
        auto heldAt = [&](const BorrowUse &use, mlir::Operation *drop) {
            if (!use.start || reachableAfter(use.start, drop, use.kills))
            {
                return true;
            }

            return use.via && use.via != use.op && reachableAfter(use.via, drop, llvm::ArrayRef<mlir::Operation *>()) &&
                   reachableAfter(drop, use.op, llvm::ArrayRef<mlir::Operation *>(use.via));
        };
        auto outlives = [&](mlir::Operation *drop) {
            for (auto &use : uses)
            {
                if ((use.op != drop || !use.callee) && heldAt(use, drop) && reachableAfter(drop, use.op, use.kills))
                {
                    // a release of a field's old value by this function's own assignment, run once (`a.next = null`):
                    // the borrow is counted, with a warning (USER RULING 2026-12-10, which removed the deferred release
                    // that covered it) - the report is of that shape (countableOverwrite), and plain own counts its
                    // value as --own-fallback=count does (overwriteCounts)
                    auto [known, inserted] = fn.overwriteChecks.try_emplace(drop, false);
                    if (inserted)
                    {
                        // (not of a value this function returns as a borrow of its argument: its caller would never give the
                        // count back, #2873)
                        known->second = countableOverwrite(drop) && llvm::none_of(uses, [&](const BorrowUse &each) {
                                            return isResultUse(each.op) && heldAt(each, drop) && reachableAfter(drop, each.op, each.kills);
                                        });
                    }

                    OverwriteReportScope overwriteReport(*this, known->second);

                    // a string given to the very call that may release it, when the call keeps it, or
                    // is a callback - a function value, which nothing can say `@nodrops` of: the call
                    // gets a copy
                    auto callee = calleeValue(drop);
                    auto args = callArgs(drop);
                    auto keepsIt = llvm::any_of(ownedParams(drop), [&](int32_t index) {
                        return static_cast<size_t>(index) < args.size() && args[index] == result;
                    });
                    auto copiedForCall = run.callCopies.size();
                    if (dryRun && use.op == drop && (keepsIt || (callee && callee.getDefiningOp<mlir_ts::LoadOp>())) &&
                        copiesInto(drop, result))
                    {
                        run.callCopies.push_back({read, drop});
                    }
                    // ...and, with --own-fallback=count, a read that cannot be copied: given a count
                    // of its own for the call, as a handle is, when the repair counts it
                    // (not an object or an array: plain own counts those itself, to the last use of a result that
                    // borrows the argument - `const r = g(h, h.n)` of a `g` that returns its `p`, TSLANG 240 - and a
                    // count for the call alone ended before `r` was read)
                    else if (dryRun && countsFallback && use.op == drop && !copiesInto(drop, result) &&
                             !mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType>(result.getType()) &&
                             !isCopyableValueAt(drop, result.getType()) && !isHandle(result) &&
                             !mlir::isa<mlir_ts::InvokeOp>(drop) &&
                             llvm::count_if(drop->getOperands(), [&](mlir::Value operand) { return rootOf(operand) == result; }) == 1)
                    {
                        run.callCopies.push_back({read, drop});
                    }

                    // a @weak field's read given to the call that may free it (spec 93)
                    if (auto derefOp = mlir::dyn_cast<mlir_ts::WeakRefDerefOp>(read);
                        derefOp && derefOp.getChecked() && use.op == drop)
                    {
                        reportWeakFieldCallDrops(drop, derefOp);
                        return true;
                    }

                    // A `let` given the read, used through it after a call that may free what it reads (`const e =
                    // a[0]; new Q(a); print(e)` of a constructor that empties `a`), or after this function frees it
                    // itself (`a.pop()`, `a[0] = x`): the `let` takes a reference of its own, a copy or a count
                    // (USER RULING 11-27, TSLANG 218/221). Asked only where the dry run fails, so what plain own
                    // accepts is decided as before; still an error when that repair can't be made.
                    // (a `const` the read is folded into, which names the read itself: the read is the candidate)
                    // ...and one given to the very call that may free it (`const B = this.B; B.add(st)` of an `add` that
                    // runs a stored callback): the same reference, held across the call, when no copy is made for it -
                    // as `B.add(st); B.add(st)` was already given one by its second use (TSLANG 240)
                    if (dryRun && (use.op != drop || run.callCopies.size() == copiedForCall) &&
                        !mlir::isa<mlir_ts::WeakRefDerefOp>(read))
                    {
                        if (assignedLet)
                        {
                            fn.letsUsedAfterCalls.insert(assignedLet.getOperation());
                            noteSilentCountEvent(assignedLet.getOperation(), use.op, drop);
                        }
                        else if (!assignedLet && read->getNumResults() == 1 &&
                                 (read->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) ||
                                  // ...and a string no name holds, used after it (`this.name + " " + this.sides`,
                                  // the second getter a call that may free what the first one lends): a copy
                                  isCopyableValueAt(read, read->getResult(0).getType()) ||
                                  // ...and an object no name holds, given straight to the call that may free it
                                  // (`k.add(k.first())`, `k.run(k.arr[0])`): counted across the call, as a named
                                  // one is (TSLANG 240)
                                  // (not `this` lent back, `k.self()`: that is `k` itself, no value of its own)
                                  // ...and a function value so read (`g(5, fs[0])` of a `g` that calls it: reduce over
                                  // an array of functions, #1978), as `const f = fs[0]; g(5, f)` already was
                                  (use.op == drop && rootOf(read->getResult(0)) == read->getResult(0) &&
                                   mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType, mlir_ts::HybridFunctionType>(
                                       read->getResult(0).getType()))))
                        {
                            fn.letsUsedAfterCalls.insert(read);
                            noteSilentCountEvent(read, use.op, drop);
                        }
                    }
                    // (read through a borrowing record's field: the report is the record's, #1305)
                    SubjectScope recordSubject(*this, use.record ? use.record->getResult(0) : fn.reportSubject);
                    reportPlaceBorrowOutlives(use.op, drop, name, place);
                    return true;
                }
            }

            return false;
        };

        // A closure this closure captured, read out of its own box (golden_line_cab's cabLimb: `cap` running `frame`,
        // then `ring`): the box is filled once, where the closure is made, and lives while the closure runs - nothing
        // the closure calls frees it. What keeps the read is still decided above.
        auto ownBoxClosure = [&]() {
            auto field = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
            auto box = field ? mlir::dyn_cast<mlir::BlockArgument>(field.getObjectRef()) : mlir::BlockArgument();
            auto boxType = box ? mlir::dyn_cast<mlir_ts::RefType>(box.getType()) : mlir_ts::RefType();
            return boxType && box.getArgNumber() == 0 && box.getOwner()->isEntryBlock() &&
                   mlir::isa<mlir_ts::TupleType>(boxType.getElementType()) && mlir::isa<mlir_ts::BoundFunctionType>(result.getType());
        }();
        if (ownBoxClosure)
        {
            toErase.insert(bookkeeping.begin(), bookkeeping.end());
            return true;
        }

        // (a field emptied at its read, the value moving out of the function: the local's releases free
        // nothing of it - fieldTakeOf)
        auto endsTakenSlot = [&](mlir::Operation *drop) {
            auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(drop);
            return take.taker && take.emptyAtRead && releaseSlotOp && releaseSlotOp.getSlot() == take.slot.getResult();
        };
        for (auto *end : rootEnds(chain))
        {
            if (endsTakenSlot(end))
            {
                continue;
            }

            if (outlives(end))
            {
                return false;
            }
        }

        if (keptParamOutlives(chain, outlives))
        {
            return false;
        }

        // `c = c.next` walks down: the `let` holds the value read from here on, and every value it is
        // given later is read out of the one it holds, so it is that value or one under it. A field
        // or an element of what the `let` holds, overwritten (`c.next = n` at the end of a list), is
        // then under the value read too, and frees nothing above it: an owner is never under what it
        // owns.
        // a place whose value is its object's own: an element of an array, or a field of an
        // object that is no back-reference and borrows nothing. What is read out of one is under
        // the object, never above it
        auto owningPlace = [&](mlir::Operation *placeOp) {
            if (mlir::isa_and_nonnull<mlir_ts::ElementRefOp>(placeOp))
            {
                return true;
            }

            // (`while (p.next) { ... p.next = p.next.next; ... p = p.next; }` of a class or of an object type)
            return mlir::isa_and_nonnull<mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp>(placeOp) &&
                   isObjectField(placeOp->getResult(0)) && !isBackReferenceField(placeOp->getResult(0)) &&
                   !isBorrowingField(placeOp->getResult(0));
        };
        // is `value` the value read (or, with `underLet`, what the local holds), or read out of it
        // through such places; `letRead` is then that read of the local
        auto readUnder = [&](mlir::Value value, bool underLet, mlir::Operation **letRead = nullptr) {
            for (auto root = rootOf(value); root;)
            {
                if (!underLet && root == result)
                {
                    return true;
                }

                auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();
                if (!loadOp || isHandle(root))
                {
                    return false;
                }

                if (underLet && loadOp.getReference() == assignedLet.getResult())
                {
                    if (letRead)
                    {
                        *letRead = loadOp;
                    }

                    return true;
                }

                auto *placeOp = loadOp.getReference().getDefiningOp();
                if (!owningPlace(placeOp))
                {
                    return false;
                }

                root = rootOf(placeOp->getOperand(0));
            }

            return false;
        };
        auto onlyWalksDown = [&]() {
            // declared anew after it is given the read (a declaration in a loop): given its
            // initializer again
            auto *after = assignedLet && assignment == declarationOf(assignedLet) ? assignment->getNextNode() : assignment;
            if (!after || reachableAfter(after, declarationOf(assignedLet), llvm::ArrayRef<mlir::Operation *>()))
            {
                return false;
            }

            return llvm::all_of(assignedLet.getResult().getUsers(), [&](mlir::Operation *user) {
                return !isAssignmentOf(user, assignedLet) ||
                       !(user == assignment || reachableAfter(assignment, user, llvm::ArrayRef<mlir::Operation *>())) ||
                       readUnder(mlir::cast<mlir_ts::StoreOp>(user).getValue(), true);
            });
        };
        auto walksDown = -1;
        auto frees = [&](mlir::Operation *drop) {
            auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(drop);
            auto *placeOp = releaseSlotOp ? releaseSlotOp.getSlot().getDefiningOp() : nullptr;
            if (!mlir::isa_and_nonnull<mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::ElementRefOp>(placeOp))
            {
                return true;
            }

            // a field or an element of the value read itself (`if (c) c.next = null`), or of a value
            // under it (`const d = c.next; if (d) d.next = null`)
            auto object = placeOp->getOperand(0);
            if (readUnder(object, false))
            {
                return false;
            }

            mlir::Operation *letRead = nullptr;
            if (!assignedLet || !readUnder(object, true, &letRead))
            {
                return true;
            }

            // ...when the local is read for it after it is given the value read: every way from the
            // read to that read of the local runs the assignment, and none from there reaches the
            // drop through the read again. `const nx = n.next; n.next = null; n = nx` reads `n`
            // while it still holds the object above, and frees what `nx` borrows.
            if (!letRead || reachableAfter(read, letRead, llvm::ArrayRef<mlir::Operation *>{assignment}) ||
                (reachableAfter(letRead, read, llvm::ArrayRef<mlir::Operation *>()) &&
                 reachableAfter(read, drop, llvm::ArrayRef<mlir::Operation *>{letRead})))
            {
                return true;
            }

            if (walksDown < 0)
            {
                walksDown = onlyWalksDown() ? 1 : 0;
            }

            return walksDown == 0;
        };

        for (auto *drop : run.drops)
        {
            if (countedStoreReleases.contains(drop) || endsTakenSlot(drop))
            {
                continue;
            }

            if (frees(drop) && dropsChain(drop, chain, read) && outlives(drop))
            {
                return false;
            }
        }

        // The object a WeakRef refers to may be any owner's, a local's too: a release of a local or
        // of a temporary that may hold its type ends the borrow as well (spec 84). Not a WeakRef's.
        if (mlir::isa<mlir_ts::WeakRefDerefOp>(read))
        {
            auto targetType = mlir::cast<mlir_ts::WeakRefType>(read->getOperand(0).getType()).getElementType();
            auto module = read->getParentOfType<mlir::ModuleOp>();
            auto ended = false;
            getFunction()->walk([&](mlir::Operation *op) {
                if (ended)
                {
                    return;
                }

                mlir::Type held;
                if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
                {
                    held = mlir::cast<mlir_ts::RefType>(releaseSlotOp.getSlot().getType()).getElementType();
                }
                else if (auto releaseOp = mlir::dyn_cast<mlir_ts::ReleaseOp>(op))
                {
                    held = releaseOp.getReference().getType();
                }

                if (!held || MLIRTypeHelper::isWeakRefType(held) || !typeMayHold(module, held, targetType))
                {
                    return;
                }

                ended = outlives(op);
            });

            if (ended)
            {
                return false;
            }
        }

        // the taker has the value now: the field is left empty, so the local's release frees nothing
        // of it
        if (take.taker && !dryRun)
        {
            mlir::OpBuilder builder(take.taker->getContext());
            builder.setInsertionPointAfter(take.emptyAtRead ? read : take.taker);
            auto fieldType = mlir::cast<mlir_ts::RefType>(take.field.getType()).getElementType();
            auto empty = builder.create<mlir_ts::DefaultOp>(take.taker->getLoc(), fieldType);
            builder.create<mlir_ts::StoreOp>(take.taker->getLoc(), empty, take.field);
        }

        toErase.insert(bookkeeping.begin(), bookkeeping.end());
        return true;
    }

    bool OwnershipInferencePass::fieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take)
    {
        // a field of an owning local that holds a record (a tuple), read in place: the local's release
        // frees what the field holds, so a move out of it leaves the field empty. Not a string, which
        // is copied where it is kept (spec 22).
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read);
        auto field = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        auto slot = field ? field.getObjectRef().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto slotType = slot ? mlir::dyn_cast<mlir_ts::RefType>(slot.getType()) : mlir_ts::RefType();
        // MLIRGen makes no owner of a local at a script's top level or in a `try`: nothing releases
        // what it holds. A move out of it frees nothing twice when every value it is given is a call's
        // own result, not a borrow of a record someone else holds.
        auto ownsOrHoldsResults = [&]() {
            if (isOwningVariable(slot))
            {
                return true;
            }

            llvm::SmallVector<mlir::Value> given;
            if (slot.getInitializer())
            {
                given.push_back(slot.getInitializer());
            }

            for (auto *user : slot->getUsers())
            {
                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == slot.getResult())
                {
                    given.push_back(storeOp.getValue());
                }
            }

            return !given.empty() && llvm::all_of(given, [&](mlir::Value value) {
                auto *def = value.getDefiningOp();
                return def && isCall(def) && !borrowingCall(value);
            });
        };

        if (!slot || slot.getCaptured().value_or(false) || !ownsOrHoldsResults() || !slotType ||
            !mlir::isa<mlir_ts::TupleType>(slotType.getElementType()) || isCopyableValueAt(read, read->getResult(0).getType()))
        {
            return false;
        }

        // rc's retain for the taker, and the taker: the retain's value is the read, or a read of a
        // local that borrows it (`for (const v of g()) a.push(v)`)
        // ...or a store into an owning local declared without a value (in a `try`), and rc's
        // `ts.RetainSlot` of it: the local owns what it is given, and its own check decides the rest
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(kept); storeOp && rootOf(storeOp.getValue()) == read->getResult(0))
        {
            auto owner = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            // ...or an assignment to an owning local declared with a value (TSLANG 190: `let kept: Box | null =
            // null; for (const b of g) kept = b;`): rc's retain of the value, then the release of the old one,
            // right before the store - the local gives back what it held, and owns the value from then on
            if (owner && owner != slot && isOwningVariable(owner) && !owner.getCaptured().value_or(false) && owner.getInitializer())
            {
                auto releaseSlotOp = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(storeOp->getPrevNode());
                auto retainOp = releaseSlotOp ? mlir::dyn_cast_or_null<mlir_ts::RetainOp>(releaseSlotOp->getPrevNode()) : mlir_ts::RetainOp();
                if (!releaseSlotOp || releaseSlotOp.getSlot() != owner.getResult() || !retainOp ||
                    retainOp.getReference() != storeOp.getValue())
                {
                    return false;
                }

                take.retain = retainOp;
                take.taker = storeOp;
                take.field = field.getResult();
                take.slot = slot;
                return true;
            }

            auto *retainSlot = owner && isOwningVariable(owner) && !owner.getCaptured().value_or(false) && !owner.getInitializer()
                                   ? onlyRetainSlotOf(owner)
                                   : nullptr;
            if (!retainSlot || retainSlot->getBlock() != storeOp->getBlock() || !storeOp->isBeforeInBlock(retainSlot))
            {
                return false;
            }

            take.retain = retainSlot;
            take.taker = storeOp;
            take.field = field.getResult();
            take.slot = slot;
            return true;
        }

        auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(kept);
        mlir::Value value;
        if (retainOp)
        {
            value = retainOp.getReference();
        }
        else
        {
            for (auto operand : kept->getOperands())
            {
                for (auto *user : rootOf(operand).getUsers())
                {
                    if (auto found = mlir::dyn_cast<mlir_ts::RetainOp>(user); found && !retainOp)
                    {
                        retainOp = found;
                        value = found.getReference();
                    }
                }
            }
        }

        auto *taker = retainOp ? takerOf(retainOp, value) : nullptr;
        if (!taker || (!retainOp && taker != kept))
        {
            return false;
        }

        // a move into a container: an item pushed, a store into a place or a global, a call that keeps it
        // ...or out of the function: a store into its result slot (`const t: [number, number[]] = [1, [2]];
        // return t[1];`) - the local ends with the return, and nothing reads the field after (fieldTakeHolds)
        auto movesIn = false;
        if (auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(taker))
        {
            movesIn = llvm::is_contained(pushOp.getItems(), value);
        }
        else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(taker))
        {
            movesIn = storeOp.getValue() == value &&
                      (isPlace(storeOp.getReference()) || storeOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>());
            // rc releases the local between its retain and the store: the field is emptied at the read, so
            // that release frees nothing of it. Only rc's own retains and releases run between the two.
            auto resultSlot = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            if (!movesIn && storeOp.getValue() == value && resultSlot && isResultSlot(resultSlot) &&
                read->getBlock() == storeOp->getBlock() && read->isBeforeInBlock(storeOp))
            {
                movesIn = true;
                for (auto *between = read->getNextNode(); between != storeOp; between = between->getNextNode())
                {
                    movesIn = movesIn && mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseSlotOp, mlir_ts::ReleaseOp>(between);
                }

                take.emptyAtRead = movesIn;
            }
        }
        else if (isCall(taker))
        {
            movesIn = isKeptArgument(taker, value);
        }

        if (!movesIn || retainOp->getBlock() != taker->getBlock() || !retainOp->isBeforeInBlock(taker))
        {
            return false;
        }

        take.retain = retainOp;
        take.taker = taker;
        take.field = field.getResult();
        take.slot = slot;
        return true;
    }

    bool OwnershipInferencePass::fieldTakeHolds(mlir::Operation *read, const FieldTake &take, llvm::ArrayRef<BorrowUse> uses)
    {
        auto slot = take.slot;
        auto ends = slotEnds(slot.getResult());
        // the taker runs once for each value read: never again before the field is read anew
        llvm::SmallVector<mlir::Operation *> again(ends.begin(), ends.end());
        again.push_back(read);
        // (from the op after it, around a loop: reachableAfter takes an op and itself for reachable)
        auto *next = take.taker->getNextNode();
        if (!next || reachableAfter(next, take.taker, again))
        {
            return false;
        }

        // nothing uses the borrow after the taker has it
        for (auto &use : uses)
        {
            if (use.op != take.taker && use.op != take.retain && reachableAfter(take.taker, use.op, use.kills))
            {
                return false;
            }
        }

        // and nothing reads the field, or the whole record, before the local ends
        auto position = mlir::cast<mlir_ts::PropertyRefOp>(take.field.getDefiningOp()).getPosition();
        for (auto *user : slot->getUsers())
        {
            llvm::SmallVector<mlir::Operation *> reads;
            if (mlir::isa<mlir_ts::LoadOp>(user))
            {
                reads.push_back(user);
            }
            else if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
                     propertyRefOp && propertyRefOp.getPosition() == position)
            {
                reads.append(propertyRefOp->getUsers().begin(), propertyRefOp->getUsers().end());
            }

            for (auto *fieldRead : reads)
            {
                if (reachableAfter(take.taker, fieldRead, ends))
                {
                    return false;
                }
            }
        }

        return true;
    }

    bool OwnershipInferencePass::temporaryFieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take)
    {
        // rc's retain of the read itself, right after it: nothing runs between the read and the move. The
        // walk may meet the taker first (`r = next(xs, 0).value`). A string too: it moves, as nothing
        // else holds it.
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read);
        auto field = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        auto temporary = field ? field.getObjectRef() : mlir::Value();
        auto *call = temporary ? temporary.getDefiningOp() : nullptr;
        if (!call || !field->hasOneUse())
        {
            return false;
        }

        // ...or out of an object a `const` names, `new`'s or a call's own (spec 64): `return r.value`.
        // The read may be used before rc's retain of it, later in its block (`const v = r.value;
        // print(v.n); return v`): the field is empty from the read on, and the read holds what it held.
        // An owning `let` the same (spec 65): `let r = new Holder(); return r.value`.
        auto slotRead = mlir::dyn_cast<mlir_ts::LoadOp>(call);
        auto slot = slotRead ? slotRead.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (call->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) || (slot && isOwningVariable(slot)))
        {
            for (auto *user : loadOp->getUsers())
            {
                auto namedRetain = mlir::dyn_cast<mlir_ts::RetainOp>(user);
                if (namedRetain && namedRetain->getBlock() == read->getBlock() &&
                    (kept == namedRetain || takerOf(namedRetain, loadOp.getResult()) == kept))
                {
                    return namedFieldTakeOf(read, namedRetain, field, take);
                }
            }

            return false;
        }

        auto retainOp = mlir::dyn_cast_or_null<mlir_ts::RetainOp>(read->getNextNode());
        if (!retainOp || retainOp.getReference() != loadOp.getResult() ||
            (kept != retainOp && takerOf(retainOp, loadOp.getResult()) != kept))
        {
            return false;
        }

        kept = retainOp;

        // a field read in place out of a call's own result, not a borrow of what the call was given

        if (!callResultIsOwn(call))
        {
            return false;
        }

        // released once, as a temporary, after the move: the release is the only end of what the field
        // holds, and no other read of the result reaches that field
        mlir::Operation *release = nullptr;
        for (auto *user : temporary.getUsers())
        {
            if (mlir::isa<mlir_ts::ReleaseOp>(user) && !release)
            {
                release = user;
                continue;
            }

            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            if (!propertyRefOp || (propertyRefOp != field && propertyRefOp.getPosition() == field.getPosition()))
            {
                return false;
            }
        }

        if (!release || release->getBlock() != kept->getBlock() || !kept->isBeforeInBlock(release))
        {
            return false;
        }

        auto *taker = takerOf(kept, loadOp.getResult());
        if (!taker)
        {
            return false;
        }

        take.retain = kept;
        take.taker = taker;
        take.field = field.getResult();
        take.release = release;
        return true;
    }

    bool OwnershipInferencePass::refilledFieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take,
                                                     mlir::Operation *&refill)
    {
        // a read of a field or an element, of any object: what the place held goes to the taker, the
        // place is given another value before that, and its release then frees nothing anyone keeps.
        // Not a string, which is copied where it is kept (spec 22), nor a handle, which is counted. An `any` is
        // handed over too: it may hold an object, which own can't copy (`[t, this.e] = [this.e, t]` of an `any`
        // stopped the program, "cannot copy an 'any' that holds an object")
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read);
        auto place = loadOp ? loadOp.getReference() : mlir::Value();
        if (!place || !mlir::isa_and_nonnull<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp>(place.getDefiningOp()) ||
            (isCopyableValueAt(read, loadOp.getType()) && !mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(loadOp.getType())) ||
            isHandle(loadOp.getResult()))
        {
            return false;
        }

        // rc's retain of the read, in its block
        mlir_ts::RetainOp retainOp;
        for (auto *user : loadOp->getUsers())
        {
            if (auto found = mlir::dyn_cast<mlir_ts::RetainOp>(user); found && found->getBlock() == read->getBlock())
            {
                if (retainOp)
                {
                    return false;
                }

                retainOp = found;
            }
        }

        auto *taker = retainOp ? takerOf(retainOp, loadOp.getResult()) : nullptr;
        if (!taker || (kept != retainOp && kept != taker) || taker->getBlock() != read->getBlock())
        {
            return false;
        }

        // the taker: a store into a local that owns what it holds, or into a place
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(taker);
        auto slot = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        auto intoLocal = slot && isOwningVariable(slot) && !slot.getCaptured().value_or(false);
        if (!storeOp || storeOp.getValue() != loadOp.getResult() || (!intoLocal && !isPlace(storeOp.getReference())))
        {
            return false;
        }

        // From the read to the taker: rc's retain, and the place's release right before a store into it - the
        // refill, before the retain where a `const` names what was read (`const t = h.next; h.next = null; this.head = t`,
        // #2872) - and nothing but reads, counts and stores of locals besides (no call, which might read the place or
        // drop the object).
        auto *refillRelease = static_cast<mlir::Operation *>(nullptr);
        auto retained = false;
        // (the field reached again: another read of the object, `h` in `h.next` twice, narrowed to its class for each)
        auto samePlace = [&](mlir::Value slot) {
            auto field = place.getDefiningOp<mlir_ts::PropertyRefOp>();
            auto other = slot.getDefiningOp<mlir_ts::PropertyRefOp>();
            return slot == place ||
                   (field && other && other.getPosition() == field.getPosition() && other.getType() == field.getType() &&
                    other.getObjectRef().getType() == field.getObjectRef().getType() &&
                    sameObject(rootOf(other.getObjectRef()), rootOf(field.getObjectRef())));
        };
        for (auto *op = read->getNextNode(); op && op != taker; op = op->getNextNode())
        {
            if (op == retainOp.getOperation())
            {
                retained = true;
                continue;
            }

            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op); releaseSlotOp && samePlace(releaseSlotOp.getSlot()) && (releaseSlotOp.getSlot() == place || op->getNextNode() != taker))
            {
                auto refillStore = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(op->getNextNode());
                if (refillRelease || !refillStore || !samePlace(refillStore.getReference()))
                {
                    return false;
                }

                refillRelease = op;
                continue;
            }

            // the release of what the taker's place held, right before the store into it (TSLANG 49)
            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op);
                releaseSlotOp && !intoLocal && releaseSlotOp.getSlot() == storeOp.getReference() && op->getNextNode() == taker)
            {
                continue;
            }

            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                // a local's own release (the taker's assignment), never of the place's object
                auto local = releaseSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
                auto objectRead = rootOf(place.getDefiningOp()->getOperand(0)).getDefiningOp<mlir_ts::LoadOp>();
                if (!local || local.getCaptured().value_or(false) ||
                    (objectRead && objectRead.getReference() == local.getResult()))
                {
                    return false;
                }

                continue;
            }

            if (auto innerStore = mlir::dyn_cast<mlir_ts::StoreOp>(op))
            {
                auto local = innerStore.getReference().getDefiningOp<mlir_ts::VariableOp>();
                if (!samePlace(innerStore.getReference()) && !local)
                {
                    return false;
                }

                continue;
            }

            // (`null` or `undefined`, cast to the place's union: the refill's value; under --di the record of a `const`)
            if (mlir::isa<mlir_ts::LoadOp, mlir_ts::RetainOp, mlir_ts::PropertyRefOp, mlir_ts::ConstantOp, mlir_ts::NullOp,
                          mlir_ts::UndefOp, mlir_ts::OptionalUndefOp, mlir_ts::DebugVariableOp>(op) ||
                isView(op) || (mlir::isa<mlir_ts::CastOp>(op) && holdsNoBlock(op->getResult(0))))
            {
                continue;
            }

            return false;
        }

        // ...or refilled right after the taker (TSLANG 49): `this.other = this.level; this.level = null;`
        // moves the field into another. The same field of the same object, its release right before
        // the store that refills it, with only reads, constants and views between - nothing that could
        // free or read what both places hold until then.
        if (!refillRelease && retained)
        {
            auto field = place.getDefiningOp<mlir_ts::PropertyRefOp>();
            auto sameFieldAs = [&](mlir::Value slot) {
                auto other = slot.getDefiningOp<mlir_ts::PropertyRefOp>();
                return other && sameField(other, field);
            };
            // a retain followed by the release of the field and the store of the retained value into it
            auto refillsWith = [](mlir::Operation *retain, llvm::function_ref<bool(mlir::Value)> isField) {
                auto releaseSlotOp = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(retain->getNextNode());
                auto storeOp = releaseSlotOp ? mlir::dyn_cast_or_null<mlir_ts::StoreOp>(releaseSlotOp->getNextNode()) : mlir_ts::StoreOp();
                return storeOp && isField(releaseSlotOp.getSlot()) && storeOp.getReference() == releaseSlotOp.getSlot() &&
                       storeOp.getValue() == retain->getOperand(0);
            };
            for (auto *op = field ? taker->getNextNode() : nullptr; op; op = op->getNextNode())
            {
                if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
                {
                    auto refillField = releaseSlotOp.getSlot().getDefiningOp<mlir_ts::PropertyRefOp>();
                    auto refillStore = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(op->getNextNode());
                    if (refillField && sameField(refillField, field) && refillStore &&
                        refillStore.getReference() == releaseSlotOp.getSlot())
                    {
                        refillRelease = op;
                    }

                    break;
                }

                // rc's retain of the refill's value: one that holds no block (`null`), or the value the
                // refill stores (`n.next = this.head; this.head = n;`), which is checked where it is stored
                auto retainsNothing = mlir::isa<mlir_ts::RetainOp>(op) &&
                                      (holdsNoBlock(op->getOperand(0)) || refillsWith(op, sameFieldAs));
                // ...and that value, `null` cast to the field's union
                auto castsNothing = mlir::isa<mlir_ts::CastOp>(op) && holdsNoBlock(op->getResult(0));
                if (!mlir::isa<mlir_ts::LoadOp, mlir_ts::PropertyRefOp, mlir_ts::ConstantOp, mlir_ts::NullOp,
                               mlir_ts::UndefOp, mlir_ts::OptionalUndefOp, mlir_ts::DebugVariableOp>(op) &&
                    !isView(op) && !retainsNothing && !castsNothing)
                {
                    break;
                }
            }
        }

        if (!refillRelease)
        {
            return false;
        }

        take.retain = retainOp;
        take.taker = taker;
        take.field = place;
        refill = refillRelease;
        return true;
    }

    // an object with a block of its own: a class's, an object type's over its fields, or whichever an interface sees (a type
    // that names itself is one, `type T = { l: T | null }`, #2850)
    static bool isObjectBlock(mlir::Type type)
    {
        auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(type);
        return mlir::isa<mlir_ts::ClassType, mlir_ts::InterfaceType>(type) ||
               (objectType && mlir::isa<mlir_ts::TupleType>(objectType.getStorageType()));
    }

    // A field of such an object, and which one it is: by its position in the object, or in the interface it is reached through
    struct ObjectField
    {
        mlir::Value object;
        int64_t index = -1;

        explicit operator bool() const
        {
            return static_cast<bool>(object);
        }

        bool sameFieldAs(const ObjectField &other) const
        {
            return index == other.index && object.getType() == other.object.getType();
        }
    };

    static ObjectField objectFieldOf(mlir::Value ref)
    {
        if (!ref)
        {
            return {};
        }

        if (auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
            propertyRefOp && isObjectBlock(propertyRefOp.getObjectRef().getType()))
        {
            return {propertyRefOp.getObjectRef(), static_cast<int64_t>(propertyRefOp.getPosition())};
        }

        // (not one that may be a class's back-reference, which cannot be told through the interface)
        auto mayBeBackReference = [&]() {
            auto module = ref.getDefiningOp()->getParentOfType<mlir::ModuleOp>();
            auto entries = module ? module->getAttrOfType<mlir::ArrayAttr>(OWN_BACK_REFERENCE_FIELDS_ATTR_NAME) : mlir::ArrayAttr();
            return entries && !entries.empty();
        };
        if (auto interfaceRefOp = ref.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
            interfaceRefOp && isInterfaceField(ref) && !mayBeBackReference())
        {
            return {interfaceRefOp.getInterfaceVal(), static_cast<int64_t>(interfaceRefOp.getIndex())};
        }

        return {};
    }

    static bool holdsObjectOrNull(mlir::Type type);

    // Does `op` only make a number or a text of others (`v + 10`, `"k" + i`, a literal made a number)? It writes nothing
    // and runs no other code.
    static bool isNumberOrTextMade(mlir::Operation *op)
    {
        auto isNumberOrText = [](mlir::Value value) { return mlir::isa<mlir_ts::StringType>(value.getType()) || holdsNoBlock(value); };
        return mlir::isa<mlir_ts::CastOp, mlir_ts::ArithmeticBinaryOp, mlir_ts::ArithmeticUnaryOp>(op) &&
               llvm::all_of(op->getOperands(), isNumberOrText) && llvm::all_of(op->getResults(), isNumberOrText);
    }

    // rc's retain or release of a text: it reaches no object
    static bool isCountOfText(mlir::Operation *op)
    {
        return mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(op) && mlir::isa<mlir_ts::StringType>(op->getOperand(0).getType());
    }

    static bool sameReadInBlock(mlir::Value value, mlir::Value other, int depth = 0);

    mlir::Operation *OwnershipInferencePass::literalRefillOf(mlir_ts::LoadOp loadOp)
    {
        // a field, or an array's element (`b[i] = { v, next: b[i] }`, #2860), that holds an object or null, read once, for a
        // field of a literal being made
        auto field = objectFieldOf(loadOp.getReference());
        auto element = loadOp.getReference().getDefiningOp<mlir_ts::ElementRefOp>();
        if (element && !mlir::isa<mlir_ts::ArrayType>(element.getArray().getType()))
        {
            return nullptr;
        }

        auto literalStore = loadOp->hasOneUse() ? mlir::dyn_cast<mlir_ts::StoreOp>(*loadOp->user_begin()) : mlir_ts::StoreOp();
        auto literalField = literalStore ? literalStore.getReference().getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp();
        if ((!field && !element) || !holdsObjectOrNull(loadOp.getType()) || isHandle(loadOp.getResult()) || !literalField ||
            literalStore.getValue() != loadOp.getResult() || literalStore->getBlock() != loadOp->getBlock() ||
            !literalField.getObjectRef().getDefiningOp<mlir_ts::VariableOp>())
        {
            return nullptr;
        }

        // ...then the refill of that same field of that same object, with nothing between that writes another place or
        // runs other code
        for (auto *op = loadOp->getNextNode(); op; op = op->getNextNode())
        {
            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                auto place = objectFieldOf(releaseSlotOp.getSlot());
                auto storeOp = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(op->getNextNode());
                if (element)
                {
                    return storeOp && storeOp.getReference() == releaseSlotOp.getSlot() &&
                                   sameReadInBlock(releaseSlotOp.getSlot(), loadOp.getReference())
                               ? op
                               : nullptr;
                }

                auto refills = place && storeOp && storeOp.getReference() == releaseSlotOp.getSlot() && place.sameFieldAs(field) &&
                               releaseSlotOp.getSlot().getType() == loadOp.getReference().getType() &&
                               sameObjectInBlock(rootOf(place.object), rootOf(field.object));
                return refills ? op : nullptr;
            }

            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
            auto storedInto = storeOp ? storeOp.getReference() : mlir::Value();
            if (auto literalFieldRef = storedInto ? storedInto.getDefiningOp<mlir_ts::PropertyRefOp>() : mlir_ts::PropertyRefOp())
            {
                storedInto = literalFieldRef.getObjectRef();
            }

            auto intoLiteral = storedInto && mlir::isa_and_nonnull<mlir_ts::VariableOp, mlir_ts::NewOp>(storedInto.getDefiningOp());
            if (!intoLiteral && !isView(op) && !isNumberOrTextMade(op) && !isCountOfText(op) &&
                !mlir::isa<mlir_ts::LoadOp, mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::ConstantOp, mlir_ts::NullOp,
                           mlir_ts::VariableOp, mlir_ts::NewOp, mlir_ts::NewInterfaceOp, mlir_ts::AddressOfOp, mlir_ts::RetainOp,
                           mlir_ts::CastOp, mlir_ts::CreateArrayOp, mlir_ts::DebugVariableOp, mlir_ts::ElementRefOp>(op))
            {
                return nullptr;
            }
        }

        return nullptr;
    }

    void OwnershipInferencePass::takeFieldsIntoLiterals()
    {
        llvm::SmallVector<std::pair<mlir_ts::LoadOp, mlir::Operation *>> takes;
        llvm::SmallPtrSet<mlir::Operation *, 4> refills;
        getFunction()->walk([&](mlir_ts::LoadOp loadOp) {
            // (not a field that borrows what it holds; and one read takes the value: a second is a borrow)
            auto *refill = loadOp->hasAttr(OWN_FRESH_RESULT_ATTR_NAME) || isBackReferenceField(loadOp.getReference()) ||
                                   isBorrowingField(loadOp.getReference())
                               ? nullptr
                               : literalRefillOf(loadOp);
            if (refill && refills.insert(refill).second)
            {
                takes.push_back({loadOp, refill});
            }
        });

        for (auto [loadOp, refill] : takes)
        {
            // the read takes the value out for its one use, the literal's store: the field is empty for the refill's release
            loadOp->setAttr(OWN_FRESH_RESULT_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
            mlir::OpBuilder builder(refill);
            takeOutOfField(builder, refill->getLoc(), loadOp.getReference());
        }
    }

    static bool isObjectField(mlir::Value ref)
    {
        return static_cast<bool>(objectFieldOf(ref));
    }

    void OwnershipInferencePass::takeOutOfField(mlir::OpBuilder &builder, mlir::Location location, mlir::Value field)
    {
        // (an element: of the array, whose block is not released)
        auto elementRefOp = field.getDefiningOp<mlir_ts::ElementRefOp>();
        auto object = elementRefOp ? elementRefOp.getArray() : objectFieldOf(field).object;
        if (mlir::isa<mlir_ts::InterfaceType>(object.getType()))
        {
            object = builder.create<mlir_ts::ExtractInterfaceThisOp>(location, mlir_ts::OpaqueType::get(builder.getContext()), object);
        }

        auto takeOp = builder.create<mlir_ts::TakeOutOfFieldOp>(location, object, field);
        // a field the object may be without: its place is then none
        if (auto interfaceRefOp = field.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
            interfaceRefOp && interfaceRefOp.getOptional().value_or(false))
        {
            takeOp->setAttr(OWN_FIELD_MAY_BE_MISSING_ATTR_NAME, builder.getUnitAttr());
        }
    }

    // ...or null, or missing (`l?: T`)
    static bool holdsObjectOrNull(mlir::Type type)
    {
        if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
        {
            type = optionalType.getElementType();
        }

        auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type);
        if (!unionType)
        {
            return isObjectBlock(type);
        }

        auto types = unionType.getTypes();
        return llvm::all_of(types, [](mlir::Type member) { return isObjectBlock(member) || mlir::isa<mlir_ts::NullType>(member); }) &&
               llvm::count_if(types, [](mlir::Type member) { return isObjectBlock(member); }) == 1;
    }

    static bool onlyLiteralsWrittenBetween(mlir::Operation *first, mlir::Operation *second, mlir::Value local);

    // The branch before a store into an interface's optional field, which throws where the object is without the field: the
    // first operation of the way that goes on. Null for any other branch.
    static mlir::Operation *pastOptionalFieldCheck(mlir::Operation *op)
    {
        auto condBrOp = mlir::dyn_cast<mlir::cf::CondBranchOp>(op);
        if (!condBrOp || condBrOp.getTrueDestOperands().size() + condBrOp.getFalseDestOperands().size() > 0)
        {
            return nullptr;
        }

        auto throws = llvm::any_of(*condBrOp.getTrueDest(), [](mlir::Operation &each) {
            auto callee = each.getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
            return callee && callee.getValue() == OPTIONAL_FIELD_NO_PLACE_NAME;
        });
        auto *goesOn = condBrOp.getFalseDest();
        return throws && goesOn != condBrOp.getTrueDest() ? &goesOn->front() : nullptr;
    }

    // A local that is given its own values only: made here, holding no object, or a step from the object it holds (`h = h.next`).
    // One given another's (`let p = this.head`, a parameter's own copy) borrows what it walks.
    static bool onlyGivenItsOwn(mlir_ts::VariableOp local)
    {
        if (local.getCaptured().value_or(false) || !isOwningVariable(local))
        {
            return false;
        }

        // a value made here and given to the local alone: not one a `const` names too (`const a = new L(); let q = a;`), nor
        // one stored elsewhere as well (`h = this.h = new L()`)
        auto isMovedIn = [](mlir::Value value) {
            auto root = value;
            auto named = false;
            while (auto *def = root.getDefiningOp())
            {
                named |= def->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) || def->hasAttr(OWNED_RESULT_NAMED_CALL_ATTR_NAME);
                if (!isView(def))
                {
                    break;
                }

                root = def->getOperand(0);
            }

            if (named || !root.getDefiningOp() || !isFresh(root))
            {
                return false;
            }

            // the one that takes it, after every other use of it but its release
            mlir::Operation *taker = nullptr;
            auto takers = 0;
            llvm::SmallVector<mlir::Operation *> others;
            forEachUse(root, [&](mlir::Operation *user, mlir::Value used) {
                auto userStoreOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if ((userStoreOp && userStoreOp.getValue() == used) || mlir::isa<mlir_ts::VariableOp>(user))
                {
                    taker = user;
                    takers++;
                }
                else if (!mlir::isa<mlir_ts::ReleaseOp, mlir_ts::DebugVariableOp>(user))
                {
                    others.push_back(user);
                }
            });
            if (takers != 1)
            {
                return false;
            }

            mlir::DominanceInfo dominance(taker->getParentOfType<mlir_ts::FuncOp>());
            return llvm::all_of(others, [&](mlir::Operation *other) { return dominance.properlyDominates(other, taker); });
        };
        auto isOwn = [&](mlir::Value value) {
            if (!value || holdsNoBlock(value) || isMovedIn(value))
            {
                return true;
            }

            auto stepOp = value.getDefiningOp<mlir_ts::LoadOp>();
            auto field = objectFieldOf(stepOp ? stepOp.getReference() : mlir::Value());
            auto held = field ? rootOf(field.object).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
            return held && held.getReference() == local.getResult();
        };
        return isOwn(local.getInitializer()) && llvm::all_of(local->getUsers(), [&](mlir::Operation *user) {
                   auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                   return !storeOp || (storeOp.getReference() == local.getResult() && isOwn(storeOp.getValue()));
               });
    }

    bool OwnershipInferencePass::splicedFieldTakeOf(mlir::Operation *read, FieldTake &take)
    {
        // a field of a class object that owns what it holds: not a string, which is copied where it is
        // kept (spec 22), nor a handle, which is counted
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read);
        auto fieldRef = loadOp ? loadOp.getReference() : mlir::Value();
        auto field = objectFieldOf(fieldRef);
        if (!field || isBackReferenceField(fieldRef) || isBorrowingField(fieldRef) || isCopyableValueAt(read, loadOp.getType()) ||
            isHandle(loadOp.getResult()))
        {
            return false;
        }

        // ...that holds an object or null: one value, which ts.TakeOutOfField empties
        if (!holdsObjectOrNull(loadOp.getType()))
        {
            return false;
        }

        // rc's retain of the read, in its block, and the store it is for
        mlir_ts::RetainOp retainOp;
        for (auto *user : loadOp->getUsers())
        {
            if (auto found = mlir::dyn_cast<mlir_ts::RetainOp>(user); found && found->getBlock() == read->getBlock())
            {
                if (retainOp)
                {
                    return false;
                }

                retainOp = found;
            }
        }

        auto storeOp = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(retainOp ? takerOf(retainOp, loadOp.getResult()) : nullptr);
        if (!storeOp || storeOp.getValue() != loadOp.getResult() || storeOp->getBlock() != read->getBlock())
        {
            return false;
        }

        // the store's place, released right before it: a field of a class object that owns what it
        // holds, so that the release frees the object read from - or a local that owns it (`h = h.next`, #2866)
        auto place = objectFieldOf(storeOp.getReference());
        auto release = mlir::dyn_cast_or_null<mlir_ts::ReleaseSlotOp>(storeOp->getPrevNode());
        auto local = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
        if (local && !onlyGivenItsOwn(local))
        {
            return false;
        }

        if ((!place && !local) || !release || release.getSlot() != storeOp.getReference() || isBackReferenceField(storeOp.getReference()) ||
            isBorrowingField(storeOp.getReference()))
        {
            return false;
        }

        // the object read from is what that place holds: a read of the same field of the same object
        // (the borrow check of that read sees to it that the place still holds it here)
        auto held = rootOf(field.object).getDefiningOp<mlir_ts::LoadOp>();
        auto heldPlace = objectFieldOf(held ? held.getReference() : mlir::Value());
        if (local)
        {
            if (!held || isHandle(held.getResult()) || held.getReference() != storeOp.getReference() ||
                held->getBlock() != storeOp->getBlock() || !onlyLiteralsWrittenBetween(held, release, storeOp.getReference()))
            {
                return false;
            }
        }
        else if (!heldPlace || isHandle(held.getResult()) || !heldPlace.sameFieldAs(place) ||
                 held.getReference().getType() != storeOp.getReference().getType() ||
                 !sameObjectInBlock(rootOf(heldPlace.object), rootOf(place.object)))
        {
            return false;
        }

        // from the read to the store: reads, rc's retain and the release, nothing that runs other code
        for (auto *op = read->getNextNode(); op && op != storeOp.getOperation(); op = op->getNextNode())
        {
            if (op != release.getOperation() &&
                !mlir::isa<mlir_ts::LoadOp, mlir_ts::RetainOp, mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::ConstantOp>(op) &&
                !isView(op))
            {
                return false;
            }
        }

        take.retain = retainOp;
        take.taker = storeOp;
        take.field = fieldRef;
        take.release = release;
        return true;
    }

    // Between `first` and `second`, two operations of one block in either order: nothing that runs other code, and no write
    // but into a literal being made and into locals other than `local`
    static bool onlyLiteralsWrittenBetween(mlir::Operation *first, mlir::Operation *second, mlir::Value local)
    {
        if (first->getBlock() != second->getBlock())
        {
            return false;
        }

        if (second->isBeforeInBlock(first))
        {
            std::swap(first, second);
        }

        for (auto *op = first; op != second; op = op->getNextNode())
        {
            // an element's store before its right side: the index looked at, which writes nothing, and the array of another
            // place grown, which is no write of a local
            auto callOp = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(op);
            if ((callOp && callOp.getCallee() == ".array_index_check") ||
                (growsOnly(op) && local.getDefiningOp<mlir_ts::VariableOp>() && op->getOperand(0) != local))
            {
                continue;
            }

            if (op->getNumRegions() > 0 || isCall(op) ||
                mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp, mlir_ts::SwapOp, mlir_ts::DeleteOp>(op))
            {
                return false;
            }

            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
            {
                auto into = storeOp.getReference();
                if (auto fieldRef = into.getDefiningOp<mlir_ts::PropertyRefOp>())
                {
                    into = fieldRef.getObjectRef();
                }

                if (into == local || !mlir::isa_and_nonnull<mlir_ts::VariableOp, mlir_ts::NewOp>(into.getDefiningOp()))
                {
                    return false;
                }
            }
            // reads, places, values and rc's retains; anything else may write (a push, a length set, an await)
            else if (!isView(op) && !isNumberOrTextMade(op) && !isCountOfText(op) &&
                     !mlir::isa<mlir_ts::LoadOp, mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::ElementRefOp,
                                mlir_ts::ConstantOp, mlir_ts::NullOp, mlir_ts::VariableOp, mlir_ts::NewOp, mlir_ts::NewInterfaceOp,
                                mlir_ts::AddressOfOp, mlir_ts::RetainOp, mlir_ts::CastOp, mlir_ts::CreateArrayOp, mlir_ts::DebugVariableOp>(op))
            {
                return false;
            }
        }

        return true;
    }

    // Is `value` what `other` is, read or made again in the same block out of the same places (`this.slots[b]` twice in
    // `this.slots[b].h = { v, next: this.slots[b].h }`)?
    static bool sameReadInBlock(mlir::Value value, mlir::Value other, int depth)
    {
        if (value == other)
        {
            return true;
        }

        auto *op = value.getDefiningOp();
        auto *otherOp = other.getDefiningOp();
        if (!op || !otherOp || depth > 8 || op->getName() != otherOp->getName() || value.getType() != other.getType())
        {
            return false;
        }

        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(op))
        {
            auto place = loadOp.getReference();
            return sameReadInBlock(place, mlir::cast<mlir_ts::LoadOp>(otherOp).getReference(), depth + 1) &&
                   (!place.getDefiningOp<mlir_ts::VariableOp>() ||
                    !place.getDefiningOp<mlir_ts::VariableOp>().getCaptured().value_or(false)) &&
                   onlyLiteralsWrittenBetween(op, otherOp, place);
        }

        // (a place, a constant or a number of the same parts: `g[i % 2]` of a global)
        if (!mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::ElementRefOp, mlir_ts::ConstantOp,
                       mlir_ts::CastOp, mlir_ts::AddressOfOp, mlir_ts::ArithmeticBinaryOp>(op) ||
            op->getAttrDictionary() != otherOp->getAttrDictionary() || op->getNumOperands() != otherOp->getNumOperands())
        {
            return false;
        }

        for (auto [operand, otherOperand] : llvm::zip(op->getOperands(), otherOp->getOperands()))
        {
            if (!sameReadInBlock(operand, otherOperand, depth + 1))
            {
                return false;
            }
        }

        return true;
    }

    bool OwnershipInferencePass::sameObjectInBlock(mlir::Value object, mlir::Value other)
    {
        if (sameObject(object, other) || sameReadInBlock(object, other))
        {
            return true;
        }

        // two reads of one local in a block, with no assignment of it between
        auto first = object.getDefiningOp<mlir_ts::LoadOp>();
        auto second = other.getDefiningOp<mlir_ts::LoadOp>();
        if (!first || !second || first.getReference() != second.getReference() ||
            !first.getReference().getDefiningOp<mlir_ts::VariableOp>() || first->getBlock() != second->getBlock())
        {
            return false;
        }

        if (!first->isBeforeInBlock(second))
        {
            std::swap(first, second);
        }

        for (auto *op = first->getNextNode(); op && op != second.getOperation(); op = op->getNextNode())
        {
            if (auto assigned = mlir::dyn_cast<mlir_ts::StoreOp>(op); assigned && assigned.getReference() == first.getReference())
            {
                return false;
            }

            if (op->getNumRegions() > 0 || isCall(op))
            {
                return false;
            }
        }

        return true;
    }

    bool OwnershipInferencePass::calledFieldTakeOf(mlir::Operation *read, mlir::Operation *kept, FieldTake &take)
    {
        // a field of a class object that owns what it holds: not a string, which is copied where it is
        // kept (spec 22), nor a handle, which is counted, nor a field a back-reference or a borrow is
        // stored into
        // ...or an array's element (`b[i] = new E(k, v, b[i])`, #2860)
        auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(read);
        auto fieldRef = loadOp ? loadOp.getReference() : mlir::Value();
        auto field = objectFieldOf(fieldRef);
        auto elementRefOp = fieldRef ? fieldRef.getDefiningOp<mlir_ts::ElementRefOp>() : mlir_ts::ElementRefOp();
        auto isElement = elementRefOp && mlir::isa<mlir_ts::ArrayType>(elementRefOp.getArray().getType());
        if ((!field && !isElement) || isBackReferenceField(fieldRef) || isBorrowingField(fieldRef) ||
            isCopyableValueAt(read, loadOp.getType()) || isHandle(loadOp.getResult()))
        {
            return false;
        }

        // ...that holds an object or null: one value, which ts.TakeOutOfField empties
        if (!holdsObjectOrNull(loadOp.getType()))
        {
            return false;
        }

        // The call keeps the read, given it once and nothing else uses it, but rc's retain and release of it around the call
        // (bookkeeping). One that never throws: a throw caught anywhere would find the field given up, where the other
        // models keep it.
        auto isCountOfRead = [&](mlir::Operation *op) {
            return mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp>(op) && op->getOperand(0) == loadOp.getResult() &&
                   op->getBlock() == read->getBlock();
        };
        // ...nor one that may read the place by another way, a global that holds the object: it would find it empty (#2865).
        if (!kept || !isCall(kept) || !callNoThrow(kept) || callMayReadPlaceOutside(kept, fieldRef) || mlir::isa<mlir_ts::InvokeOp, mlir_ts::InvokeHybridOp>(kept) ||
            kept->getBlock() != read->getBlock() || !read->isBeforeInBlock(kept) || !isKeptArgument(kept, loadOp.getResult()) ||
            llvm::count_if(loadOp->getUses(), [&](mlir::OpOperand &use) { return !isCountOfRead(use.getOwner()); }) != 1)
        {
            return false;
        }

        // Its other arguments hold nothing the callee could reach the value by: values with no block,
        // and the object a `new` made for a constructor. A class object, the one the field is in too, where the callee
        // reaches nothing by it (`this.root = this.insert(this.root, v)`, `t.l = this.insert(t.l, v)`): what it frees and
        // reads is under the value itself, which holds none of its owners. Not another read of the field (`f(t.l, t.l.r)`).
        for (auto arg : callArgs(kept))
        {
            if (arg == loadOp.getResult() || holdsNoBlock(arg) || isCopyableValueAt(kept, arg.getType()))
            {
                continue;
            }

            auto *def = rootOf(arg).getDefiningOp();
            if (!mlir::isa_and_nonnull<mlir_ts::NewOp>(def) &&
                !(callReachesNothingBy(kept, arg) && !isKeptArgument(kept, arg) && resultBorrowsAll(kept).empty()))
            {
                return false;
            }
        }

        // From the read to the call: reads, constants, numbers converted and views of the arguments - nothing that
        // writes or runs other code.
        for (auto *op = read->getNextNode(); op && op != kept; op = op->getNextNode())
        {
            if (!mlir::isa<mlir_ts::LoadOp, mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::ConstantOp>(op) && !isView(op) &&
                !(mlir::isa<mlir_ts::RetainOp>(op) && isCountOfRead(op)) &&
                // (`node(v, t.root, null)`: the null made an empty union)
                !mlir::isa<mlir_ts::NullOp, mlir_ts::UndefOp>(op) &&
                !(mlir::isa<mlir_ts::CastOp>(op) && holdsNoBlock(op->getOperand(0)) && holdsNoBlock(op->getResult(0))) &&
                // (`add(l.head, 1)`: the literal made a number)
                !isNumberOrTextMade(op) && !isCountOfText(op))
            {
                return false;
            }
        }

        // From the call to the refill: views of its result and rc's retain of them, then the release
        // of the same field of the same object right before the store of the result into it. A
        // constructor's result is the object `new` made, its first argument.
        auto args = callArgs(kept);
        auto callResult = kept->getNumResults() == 1                                   ? kept->getResult(0)
                          : kept->getNumResults() == 0 && !args.empty() &&
                                    mlir::isa_and_nonnull<mlir_ts::NewOp>(args.front().getDefiningOp()) ? args.front()
                                                                                                         : mlir::Value();
        if (!callResult)
        {
            return false;
        }

        mlir::Operation *next = nullptr;
        for (auto *op = kept->getNextNode(); op; op = next)
        {
            // (`t.l = insert(t.l, v)` of an optional field: where the object is without it, nothing was taken)
            next = pastOptionalFieldCheck(op);
            if (next)
            {
                continue;
            }

            next = op->getNextNode();
            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                auto place = objectFieldOf(releaseSlotOp.getSlot());
                auto storeOp = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(op->getNextNode());
                auto samePlace = isElement ? sameReadInBlock(releaseSlotOp.getSlot(), fieldRef)
                                           : place && place.sameFieldAs(field) &&
                                                 releaseSlotOp.getSlot().getType() == fieldRef.getType() &&
                                                 sameObjectInBlock(rootOf(place.object), rootOf(field.object));
                if (!samePlace || !storeOp || storeOp.getReference() != releaseSlotOp.getSlot() ||
                    rootOf(storeOp.getValue()) != callResult)
                {
                    return false;
                }

                take.taker = kept;
                take.field = fieldRef;
                take.release = op;
                return true;
            }

            // (is the optional field there?)
            if (mlir::isa<mlir_ts::InterfaceSymbolRefOp, mlir_ts::NullOp, mlir_ts::LogicalBinaryOp, mlir_ts::DialectCastOp>(op) ||
                (mlir::isa<mlir_ts::CastOp>(op) && mlir::isa<mlir_ts::OpaqueType>(op->getResult(0).getType()) &&
                 mlir::isa<mlir_ts::RefType, mlir_ts::NullType>(op->getOperand(0).getType())))
            {
                continue;
            }

            // (the element the result goes to)
            if (isElement && mlir::isa<mlir_ts::ElementRefOp>(op))
            {
                continue;
            }

            auto viewOfResult = isView(op) && rootOf(op->getResult(0)) == callResult;
            auto retainOfResult = mlir::isa<mlir_ts::RetainOp>(op) && rootOf(op->getOperand(0)) == callResult;
            if (!viewOfResult && !retainOfResult && !isCountOfText(op) && !(mlir::isa<mlir_ts::ReleaseOp>(op) && isCountOfRead(op)))
            {
                return false;
            }
        }

        return false;
    }

    bool OwnershipInferencePass::namedFieldTakeOf(mlir::Operation *read, mlir::Operation *retain,
                                                  mlir_ts::PropertyRefOp field, FieldTake &take)
    {
        // The object a `const` names is `new`'s own, or a call's own result: nothing else holds it,
        // and its releases end it. The field is left empty right at the read, so each release frees
        // nothing of what the taker has, on a path that took it or not (`c ? init : r.value`).
        // ...or the object an owning `let` holds (spec 65): every read of the local is the object, until
        // the local ends or is given another - its releases and its stores are the object's ends, the
        // store or the declaration in a loop makes it anew. Nothing else may use the local itself.
        auto object = field.getObjectRef();
        auto *producer = object.getDefiningOp();
        // made here: `new`'s own, or a call's own result - not a global (immortal under own, spec 25,
        // so a local given one is "owning" all the same) nor a parameter
        // ...or a record literal's object (`const r = { n: 1, items: [2] }`): MLIRGen's block from `ts.New`,
        // cast to the object type it is, and its own
        // ...but not a field the record only borrows (`const o = { a: c.v }; arrs.push(o.a)`,
        // OWN_RECORD_BORROWED_FIELDS_ATTR_NAME): its owner frees it, not the record's release, so nothing
        // is taken out of it - the read stays a borrow of that owner (#1361)
        auto position = static_cast<int32_t>(field.getPosition());
        auto madeHere = [&](mlir::Value value) {
            auto *definingOp = value ? value.getDefiningOp() : nullptr;
            auto literalObject = mlir::isa_and_nonnull<mlir_ts::CastOp>(definingOp) && definingOp->hasAttr(OWNED_RESULT_ATTR_NAME) &&
                                 mlir::isa<mlir_ts::ObjectType>(value.getType()) &&
                                 definingOp->getOperand(0).getDefiningOp<mlir_ts::NewOp>();
            if (literalObject && (llvm::is_contained(recordBorrowedFields(definingOp), position) ||
                                  llvm::is_contained(recordBorrowedFields(definingOp->getOperand(0).getDefiningOp()), position)))
            {
                return false;
            }

            return definingOp && ((mlir::isa<mlir_ts::NewOp>(definingOp) && definingOp->hasAttr(OWNED_RESULT_ATTR_NAME)) ||
                                  callResultIsOwn(definingOp) || literalObject);
        };
        llvm::SmallVector<mlir::Value> objects;
        llvm::SmallVector<mlir::Operation *> ends;
        llvm::SmallVector<mlir::Operation *> renewals;
        if (auto slotRead = mlir::dyn_cast<mlir_ts::LoadOp>(producer))
        {
            auto slot = slotRead.getReference().getDefiningOp<mlir_ts::VariableOp>();
            if (!slot || slot.getCaptured().value_or(false) || !isOwningVariable(slot) ||
                (slot.getInitializer() && !madeHere(slot.getInitializer())))
            {
                return false;
            }

            renewals.push_back(slot);
            for (auto *user : slot->getUsers())
            {
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                {
                    objects.push_back(loadOp.getResult());
                }
                else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == slot.getResult())
                {
                    if (!madeHere(storeOp.getValue()))
                    {
                        return false;
                    }

                    ends.push_back(user);
                    renewals.push_back(user);
                }
                else if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
                {
                    ends.push_back(user);
                }
                else if (!mlir::isa<mlir_ts::RetainSlotOp>(user))
                {
                    return false;
                }
            }
        }
        else
        {
            if (!madeHere(object))
            {
                return false;
            }

            objects.push_back(object);
            renewals.push_back(producer);
            for (auto *user : object.getUsers())
            {
                if (mlir::isa<mlir_ts::ReleaseOp>(user))
                {
                    ends.push_back(user);
                }
            }
        }

        if (ends.empty())
        {
            return false;
        }

        // taken once for each object: not again around a loop that does not make it anew
        auto *next = read->getNextNode();
        if (!next || reachableAfter(next, read, renewals))
        {
            return false;
        }

        // Nothing sees the object after the move but its ends: no method, no move of it, no read of that
        // field, nor anything made of the object before it that is used after (a borrow of it, a local
        // given it). Its other fields are its own still.
        auto seenAfter = [&](mlir::Operation *op) { return op != read && op != retain && reachableAfter(read, op, ends); };
        for (auto value : objects)
        {
            for (auto *user : value.getUsers())
            {
                if (mlir::isa<mlir_ts::ReleaseOp>(user) || user == field.getOperation())
                {
                    continue;
                }

                if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
                    propertyRefOp && propertyRefOp.getPosition() != field.getPosition())
                {
                    continue;
                }

                // the user, and what is made of its results in turn, through a local it is stored into
                llvm::SmallVector<mlir::Operation *> derived{user};
                llvm::SmallPtrSet<mlir::Operation *, 8> visited;
                while (!derived.empty())
                {
                    auto *op = derived.pop_back_val();
                    if (!visited.insert(op).second)
                    {
                        continue;
                    }

                    if (seenAfter(op))
                    {
                        return false;
                    }

                    for (auto result : op->getResults())
                    {
                        derived.append(result.getUsers().begin(), result.getUsers().end());
                    }

                    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
                    {
                        auto reference = storeOp.getReference();
                        derived.append(reference.getUsers().begin(), reference.getUsers().end());
                    }
                }
            }
        }

        auto *taker = takerOf(retain, read->getResult(0));
        if (!taker)
        {
            return false;
        }

        take.retain = retain;
        take.taker = taker;
        take.field = field.getResult();
        take.emptyAtRead = true;
        return true;
    }

    bool OwnershipInferencePass::keptParamOutlives(const Chain &chain, llvm::function_ref<bool(mlir::Operation *)> outlives)
    {
        for (auto &root : chain.roots)
        {
            auto load = keptParamLoadOf(root.first);
            if (!load)
            {
                continue;
            }

            // the moves of the parameter: what takes a read of its slot
            llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> takers;
            for (auto *user : load.getReference().getUsers())
            {
                if (mlir::isa<mlir_ts::ReleaseSlotOp>(user))
                {
                    if (outlives(user))
                    {
                        return true;
                    }

                    continue;
                }

                auto readOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                if (!readOp)
                {
                    continue;
                }

                forEachUse(readOp.getResult(), [&](mlir::Operation *use, mlir::Value used) {
                    auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(use);
                    if (mlir::isa<mlir_ts::RetainOp>(use))
                    {
                        auto *taker = takerOf(use, used);
                        takers.push_back({taker ? taker : use, used});
                    }
                    else if ((varOp && isOwningVariable(varOp)) || (isCall(use) && isKeptArgument(use, used)))
                    {
                        takers.push_back({use, used});
                    }
                });
            }

            for (auto [taker, moved] : takers)
            {
                Chain owner;
                if (!destinationChain(taker, owner))
                {
                    if (outlives(taker))
                    {
                        return true;
                    }

                    continue;
                }

                auto afterMove = [&](mlir::Operation *end) {
                    return end != taker && reachableAfter(taker, end, llvm::ArrayRef<mlir::Operation *>{}) && outlives(end);
                };

                for (auto *end : rootEnds(owner))
                {
                    if (afterMove(end))
                    {
                        return true;
                    }
                }

                for (auto *drop : run.drops)
                {
                    if (dropsChain(drop, owner, nullptr, moved) && afterMove(drop))
                    {
                        return true;
                    }
                }
            }
        }

        return false;
    }

    void OwnershipInferencePass::checkReturnedParam(mlir::Value value, llvm::SetVector<mlir::Operation *> &toErase)
    {
        llvm::SmallVector<BorrowUse> uses;
        llvm::SmallVector<mlir::Operation *> bookkeeping;
        if (auto *kept = walkBorrowed(value, {}, uses, nullptr, Keeping{&bookkeeping, true}))
        {
            reportBorrowEscapes(kept, ownerName(value), "a parameter");
            return;
        }

        toErase.insert(bookkeeping.begin(), bookkeeping.end());
    }

} // namespace own_inference
