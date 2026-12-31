// OwnershipInferencePass (see OwnershipInferencePass.h): names and diagnostics - what a value,
// a place or a call is called in an error, and the errors themselves.

#include "OwnershipInferencePass.h"

#define DEBUG_TYPE "own"

// what to do about a value several closures, or several threads, need (TSLANG_ISSUES 31)
#define CLOSURES_SHARE_NOTE "a closure that escapes owns what it captures; closures can share a value held in a const Shared<T>"

namespace own_inference
{

    std::string OwnershipInferencePass::describeCall(mlir::Operation *call)
    {
        if (auto derefOp = mlir::dyn_cast<mlir_ts::WeakRefDerefOp>(call))
        {
            // a read of a @weak field (spec 93)
            if (derefOp.getChecked())
            {
                return "the object the @" WEAK_DECORATOR " field '" +
                       weakFieldShortName(derefOp.getWeakField().value_or("")).str() + "' refers to";
            }

            return "the object a WeakRef refers to";
        }

        auto callee = calleeName(call);
        return callee.empty() ? "a call's result" : "the result of '" + callee + "'";
    }

    std::string OwnershipInferencePass::calleeName(mlir::Operation *call)
    {
        mlir::StringAttr callee;
        auto value = calleeValue(call);
        if (auto symbol = directCallee(call))
        {
            callee = symbol.getAttr();
        }
        else if (auto calleeOp = value ? value.getDefiningOp() : nullptr)
        {
            if (auto getMethodOp = mlir::dyn_cast<mlir_ts::GetMethodOp>(calleeOp))
            {
                calleeOp = getMethodOp.getBoundFunc().getDefiningOp();
            }

            if (auto refOp = mlir::dyn_cast_or_null<mlir_ts::ThisVirtualSymbolRefOp>(calleeOp))
            {
                callee = refOp.getIdentifierAttr().getAttr();
            }
            else if (auto refOp = mlir::dyn_cast_or_null<mlir_ts::VirtualSymbolRefOp>(calleeOp))
            {
                callee = refOp.getIdentifierAttr().getAttr();
            }
            else if (auto refOp = mlir::dyn_cast_or_null<mlir_ts::ThisSymbolRefOp>(calleeOp))
            {
                callee = refOp.getIdentifierAttr().getAttr();
            }
            else if (auto refOp = mlir::dyn_cast_or_null<mlir_ts::InterfaceSymbolRefOp>(calleeOp))
            {
                // a method reached through an interface (spec 31): `<interface>.<method>`
                auto method = mlir::dyn_cast<mlir::StringAttr>(refOp.getIdentifier());
                auto interfaceType = mlir::dyn_cast<mlir_ts::InterfaceType>(refOp.getInterfaceVal().getType());
                if (method && interfaceType)
                {
                    return (interfaceType.getName().getValue() + "." + method.getValue()).str();
                }
            }
        }

        // a function expression's symbol (`.f_main..feL47C14...`) is MLIRGen's, not the reader's
        return callee && !callee.getValue().starts_with(".") ? callee.getValue().str() : std::string();
    }

    std::string OwnershipInferencePass::quotedFunctionName(llvm::StringRef name)
    {
        return name.starts_with(".") ? std::string("this function expression") : ("'" + name + "'").str();
    }

    std::string OwnershipInferencePass::describePlace(mlir::Value ref)
    {
        auto path = pathOf(ref);
        if (path.empty())
        {
            return ref.getDefiningOp<mlir_ts::ElementRefOp>() ? "an element" : "a field";
        }

        return "'" + path + "'";
    }

    std::string OwnershipInferencePass::pathOf(mlir::Value ref)
    {
        auto place = placeBase(ref);
        std::string step;
        switch (place.kind)
        {
        case PlaceKind::Field: {
            auto field = fieldName(ref.getDefiningOp<mlir_ts::PropertyRefOp>());
            if (field.empty())
            {
                return {};
            }

            step = "." + field;
            break;
        }
        case PlaceKind::Element:
            step = "[]";
            break;
        case PlaceKind::SharedValue:
            step = ".value";
            break;
        case PlaceKind::InterfaceField: {
            auto field = mlir::dyn_cast<mlir::StringAttr>(ref.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>().getIdentifier());
            if (!field)
            {
                return {};
            }

            step = "." + field.getValue().str();
            break;
        }
        case PlaceKind::None:
            return {};
        }

        auto base = rootOf(place.base);
        std::string prefix;
        if (isPlace(base))
        {
            prefix = pathOf(base);
        }
        else if (auto loadOp = base.getDefiningOp<mlir_ts::LoadOp>())
        {
            auto from = loadOp.getReference();
            if (isPlace(from))
            {
                prefix = pathOf(from);
            }
            else if (auto varOp = from.getDefiningOp<mlir_ts::VariableOp>())
            {
                prefix = varName(varOp).str();
            }
            else if (auto global = from.getDefiningOp<mlir_ts::AddressOfOp>())
            {
                prefix = global.getGlobalName().str();
            }
        }
        else if (auto varOp = base.getDefiningOp<mlir_ts::VariableOp>())
        {
            prefix = varName(varOp).str();
        }
        else
        {
            prefix = ownerName(base).str();
        }

        // a name MLIRGen made up (`.a`, the array a `for...of` walks) means nothing to the reader
        if (prefix.empty() || prefix == "this value" || prefix.front() == '.')
        {
            return {};
        }

        return prefix + step;
    }

    std::string OwnershipInferencePass::fieldName(mlir_ts::PropertyRefOp propertyRefOp)
    {
        auto type = propertyRefOp.getObjectRef().getType();
        if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
        {
            type = refType.getElementType();
        }

        if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type))
        {
            type = classType.getStorageType();
        }

        auto position = propertyRefOp.getPosition();
        mlir::Attribute id;
        if (auto storageType = mlir::dyn_cast<mlir_ts::ClassStorageType>(type); storageType && position < storageType.size())
        {
            id = storageType.getId(position);
        }
        else if (auto tupleType = mlir::dyn_cast<mlir_ts::TupleType>(asStorageTuple(type)); tupleType && position < tupleType.size())
        {
            id = tupleType.getId(position);
        }

        if (auto name = mlir::dyn_cast_or_null<mlir::StringAttr>(id))
        {
            return name.str();
        }

        if (auto name = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(id))
        {
            return name.getValue().str();
        }

        return {};
    }

    llvm::StringRef OwnershipInferencePass::ownerName(mlir::Value value)
    {
        llvm::StringRef name = "this value";
        forEachUse(value, [&](mlir::Operation *user, mlir::Value) {
            if (mlir::isa<mlir_ts::DebugVariableOp>(user))
            {
                name = nameAt(user->getLoc());
            }
        });

        // a folded `const`: its value's defining op carries the name (inside the scope's location under --di)
        if (name == "this value" && value.getDefiningOp())
        {
            name = nameAt(value.getDefiningOp()->getLoc());
        }

        // ...or a cast of it the declaration made (`const i: I = new B()`): the nearest named one, as
        // casts further on may belong to later declarations (`const a: any = i`)
        llvm::SmallVector<mlir::Value> level{value};
        for (auto depth = 0; name == "this value" && !level.empty() && depth < 4; depth++)
        {
            llvm::SmallVector<mlir::Value> next;
            for (auto current : level)
            {
                for (auto *user : current.getUsers())
                {
                    // stored into a declared local (a `var`, a `let` given its value later)
                    if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getValue() == current)
                    {
                        // (not a slot MLIRGen made up, as `.return`)
                        if (auto varOp = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                            varOp && name == "this value" && !varName(varOp).starts_with("."))
                        {
                            name = varName(varOp);
                        }
                        // ...or a global
                        else if (auto global = storeOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>(); global && name == "this value")
                        {
                            name = global.getGlobalName();
                        }

                        continue;
                    }

                    if (!mlir::isa<mlir_ts::CastOp, mlir_ts::SafeCastOp, mlir_ts::NewInterfaceOp>(user))
                    {
                        continue;
                    }

                    if (name == "this value")
                    {
                        name = nameAt(user->getLoc());
                    }

                    next.push_back(user->getResult(0));
                }
            }

            level = std::move(next);
        }

        return name;
    }

    llvm::StringRef OwnershipInferencePass::varName(mlir_ts::VariableOp varOp)
    {
        return nameAt(varOp.getLoc());
    }

    llvm::StringRef OwnershipInferencePass::nameAt(mlir::Location location)
    {
        // a name MLIRGen made up (`.expr`, `.return`, the `.a` a for...of walks) means nothing to the
        // reader: such a value is described as one no variable holds
        auto name = declaredNameAt(location);
        return name.starts_with(".") ? "this value" : name;
    }

    llvm::StringRef OwnershipInferencePass::declaredNameAt(mlir::Location location)
    {
        if (auto fused = mlir::dyn_cast<mlir::FusedLocWith<mlir::LLVM::DILocalVariableAttr>>(location))
        {
            if (auto name = fused.getMetadata().getName())
            {
                return name.getValue();
            }
        }

        if (auto scoped = mlir::dyn_cast<mlir::FusedLocWith<mlir::LLVM::DIScopeAttr>>(location))
        {
            if (auto named = mlir::dyn_cast_or_null<mlir::NameLoc>(scoped.getLocations().front()))
            {
                return named.getName().getValue();
            }
        }

        // without --di, MLIRGen names a declared variable's defining op with a bare NameLoc
        if (auto named = mlir::dyn_cast<mlir::NameLoc>(location))
        {
            return named.getName().getValue();
        }

        return "this value";
    }

    llvm::StringRef OwnershipInferencePass::describe(mlir::Value value)
    {
        llvm::StringRef name = "this value";
        forEachUse(value, [&](mlir::Operation *user, mlir::Value) {
            if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user); varOp && name == "this value")
            {
                name = varName(varOp);
            }
        });

        // a folded `const` has no ts.Variable, but under --di it has a ts.DebugVariable (TSLANG 47)
        return name == "this value" ? ownerName(value) : name;
    }

    // a report noteMergedBorrow or noteUninitializedLet took: the repair counts it (markMergeShares, countUninitializedLets)
    bool OwnershipInferencePass::resolvedByShare(mlir::Operation *op)
    {
        if (!op)
        {
            return false;
        }

        if (fn.mergeShareRetains.contains(op) || llvm::any_of(op->getOperands(), [&](mlir::Value operand) {
                return fn.sharedMerges.contains(rootOf(operand));
            }))
        {
            return true;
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

        return varOp && fn.uninitializedLets.contains(varOp.getOperation());
    }

    bool OwnershipInferencePass::readOfParamPlaceUntil(mlir::Value value, mlir_ts::VariableOp record, mlir::Operation *retain)
    {
        auto read = value.getDefiningOp<mlir_ts::LoadOp>();
        if (!read || read->getBlock() != retain->getBlock() || !read->isBeforeInBlock(retain))
        {
            return false;
        }

        // the object the place is in, up to the parameter
        mlir::Value place = read.getReference();
        auto parts = 0;
        for (;; ++parts)
        {
            auto propertyRefOp = place.getDefiningOp<mlir_ts::PropertyRefOp>();
            auto elementRefOp = place.getDefiningOp<mlir_ts::ElementRefOp>();
            if (!propertyRefOp && !elementRefOp)
            {
                break;
            }

            auto holder = rootOf(propertyRefOp ? propertyRefOp->getOperand(0) : elementRefOp->getOperand(0));
            auto holderRead = holder.getDefiningOp<mlir_ts::LoadOp>();
            place = holderRead ? holderRead.getReference() : holder;
        }

        auto varOp = place.getDefiningOp<mlir_ts::VariableOp>();
        auto argument = varOp ? mlir::dyn_cast_or_null<mlir::BlockArgument>(varOp.getInitializer()) : mlir::BlockArgument();
        auto isParam = place.getDefiningOp<mlir_ts::ParamOp>() ||
                       (argument && argument.getOwner()->isEntryBlock() && !varOp.getCaptured().value_or(false));
        if (parts == 0 || !isParam || borrowedParam(value) < 0)
        {
            return false;
        }

        // a local that keeps a read for the rest of the function, with a count of its own (the ts.Retain in front of the
        // store, right before what the local held is released): what it gives back is that count, not the place's
        auto holdsWithOwnCount = [&](mlir::Value slot) {
            auto holder = slot.getDefiningOp<mlir_ts::VariableOp>();
            return holder && !holder.getCaptured().value_or(false) && llvm::all_of(holder->getUsers(), [&](mlir::Operation *user) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if (!storeOp || storeOp.getReference() != slot)
                {
                    return mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::LoadOp>(user);
                }

                auto *before = storeOp->getPrevNode();
                before = mlir::isa_and_nonnull<mlir_ts::ReleaseSlotOp>(before) ? before->getPrevNode() : before;
                auto count = mlir::dyn_cast_or_null<mlir_ts::RetainOp>(before);
                return count && count->getOperand(0) == storeOp.getValue();
            });
        };
        for (auto *between = read->getNextNode(); between && between != retain; between = between->getNextNode())
        {
            auto changes = false;
            between->walk([&](mlir::Operation *inner) {
                // (a field of the literal is given its value, after what it held - nothing yet - is released)
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(inner);
                auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(inner);
                if (storeOp || releaseSlotOp)
                {
                    auto slot = storeOp ? storeOp.getReference() : releaseSlotOp.getSlot();
                    auto refOp = slot.getDefiningOp<mlir_ts::PropertyRefOp>();
                    changes |= !(refOp && refOp->getOperand(0) == record.getResult()) && !holdsWithOwnCount(slot);
                    return;
                }

                changes |= isCall(inner) || !mlir::isa<mlir_ts::LoadOp, mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::ConstantOp,
                                                       mlir_ts::VariableOp, mlir_ts::CastOp, mlir_ts::NewOp, mlir_ts::NullOp,
                                                       mlir_ts::UndefOp, mlir_ts::OptionalValueOp,
                                                       mlir_ts::OptionalUndefOp, mlir_ts::DeconstructTupleOp, mlir_ts::RetainOp,
                                                       mlir_ts::StringCopyOp>(inner);
            });
            if (changes)
            {
                return false;
            }
        }

        return true;
    }

    bool OwnershipInferencePass::countsLiteralOfParams(mlir::Operation *retain)
    {
        auto read = rootOf(retainedValue(retain)).getDefiningOp<mlir_ts::LoadOp>();
        auto record = read ? read.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!record || isOwningVariable(record) || !record.getInitializer() ||
            !record.getInitializer().getDefiningOp<mlir_ts::ConstantOp>() || recordRetainOf(record) != retain)
        {
            return false;
        }

        // each field's value: stored once, by a store into the literal's field, of a parameter's value or a constant
        auto stores = 0;
        auto paramItself = false;
        auto partOfParam = false;
        for (auto *user : record->getUsers())
        {
            if (user == read.getOperation())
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
                if (mlir::isa<mlir_ts::LoadOp>(fieldUser))
                {
                    continue;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                if (!storeOp || storeOp.getReference() != propertyRefOp.getResult())
                {
                    return false;
                }

                // (a field of a value tuple taken apart, `{ ...fields }` of a `Partial<T>`: a part of that tuple)
                // (a string copied for this field alone: the record's count is of the string itself, and the copy goes -
                // keepCountedOps)
                auto value = storeOp.getValue();
                if (auto copyOp = value.getDefiningOp<mlir_ts::StringCopyOp>(); copyOp && value.hasOneUse())
                {
                    value = copyOp->getOperand(0);
                }

                auto root = rootOf(value);
                while (auto deconstructOp = root.getDefiningOp<mlir_ts::DeconstructTupleOp>())
                {
                    root = rootOf(deconstructOp->getOperand(0));
                }

                // ...the parameter itself, read from its slot, or a value read out of it (`h.inner`, `a[0]`): the store of
                // such a one takes no count of its own then (literalsCountedWhole). Not a call's result that borrows it
                auto read = root.getDefiningOp<mlir_ts::LoadOp>();
                auto slot = read ? read.getReference() : mlir::Value();
                auto varOp = slot ? slot.getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
                auto argument = varOp && varOp.getInitializer() ? mlir::dyn_cast<mlir::BlockArgument>(varOp.getInitializer())
                                                                : mlir::BlockArgument();
                auto isParam = (slot && slot.getDefiningOp<mlir_ts::ParamOp>()) ||
                               (argument && argument.getOwner()->isEntryBlock() && !varOp.getCaptured().value_or(false));
                if (ownsHeap(value) && !isConstantData(value))
                {
                    if (isParam && borrowedParam(root) >= 0)
                    {
                        paramItself = true;
                    }
                    else if (readOfParamPlaceUntil(root, record, retain))
                    {
                        partOfParam = true;
                    }
                    else
                    {
                        return false;
                    }
                }

                ++stores;
            }
        }

        // (`{ ...p, whole: p }`: the callers give up an argument the literal keeps, so its count is there already - with a
        // part of a parameter beside it, the record's count would be one too many)
        return stores > 0 && !(paramItself && partOfParam);
    }

    void OwnershipInferencePass::reportSecondReference(mlir::Operation *op, mlir::Value value)
    {
        noteUninitializedLet(op);
        noteMergedBorrow(op);

        // --own-fallback=count: what a closure reads out of a captured variable's cell and stores or returns
        // (`const f = () => s; return f()`) keeps rc's retain for that place, counted - one more owner of the value, which
        // the place gives back; the cell keeps its own (own fallback closures design, PR 2)
        if (countsFallback && mlir::isa<mlir_ts::RetainOp>(op))
        {
            auto read = rootOf(value ? value : retainedValue(op)).getDefiningOp<mlir_ts::LoadOp>();
            // ...only when nothing between the read and the retain may give the cell another value - a store to it, or
            // any call (another closure may assign it): the cell gave the value it held back there, and the count would
            // be of freed memory (`const t = m; m = null; return t`)
            auto unchanged = [&]() {
                if (read->getBlock() != op->getBlock() || !read->isBeforeInBlock(op))
                {
                    return false;
                }

                for (auto *between = read->getNextNode(); between && between != op; between = between->getNextNode())
                {
                    auto writes = false;
                    between->walk([&](mlir::Operation *inner) {
                        if (isCall(inner) || mlir::isa<mlir_ts::CallIndirectOp>(inner))
                        {
                            writes = true;
                        }
                        else if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(inner))
                        {
                            writes |= storeOp.getReference() == read.getReference();
                        }
                        else if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(inner))
                        {
                            writes |= releaseSlotOp.getSlot() == read.getReference();
                        }
                    });
                    if (writes)
                    {
                        return false;
                    }
                }

                return true;
            };
            if (read && isLoadedCell(read.getReference()) && ownsHeap(read.getResult()) && !isHandle(read.getResult()) &&
                unchanged())
            {
                setAttrTracked(op, OWN_COUNTED_ATTR_NAME);
                if (!dryRun)
                {
                    mlir::emitWarning(op->getLoc()) << TSLANG_CODE(20776) << "-mm=own counts this object here (--own-fallback=count): a closure "
                                                    "stores or returns the value of a variable it captured";
                }

                return;
            }
        }

        // --own-fallback=count: the retain of an object literal moved into a box that owns its fields (recordRetainOf),
        // when every field holds what this function does not own - a parameter's value or a part of one (a value tuple
        // taken apart, an argument a function used as a value cannot be told it keeps) - or a constant: rc's retain of
        // the whole record is a count of each field, which the box's release gives back; with no fresh value among them,
        // nothing is counted twice (own fallback returned records design)
        if (countsFallback && mlir::isa<mlir_ts::RetainOp>(op) && countsLiteralOfParams(op))
        {
            fn.literalsCountedWhole.insert(
                rootOf(retainedValue(op)).getDefiningOp<mlir_ts::LoadOp>().getReference().getDefiningOp());
            setAttrTracked(op, OWN_COUNTED_ATTR_NAME);
            if (!dryRun)
            {
                mlir::emitWarning(op->getLoc()) << TSLANG_CODE(20777) << "-mm=own counts this object here (--own-fallback=count): an object literal "
                                                "holds values this function does not own";
            }

            return;
        }

        if (!reporting())
        {
            return;
        }

        llvm::StringRef name = "this value";
        if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
        {
            if (auto varOp = retainSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>())
            {
                name = varName(varOp);
            }
        }
        else if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(op))
        {
            name = varName(varOp);
        }

        if (!value && mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op))
        {
            value = retainedValue(op);
        }

        // a shape beyond tier 1 (a parameter its callers cannot be told about, a closure that escapes,
        // a method read through an interface) is not a counted value's report - but for the one reportShapeOfSecondReference
        // arms again (a parameter returned: shapeSubject)
        auto subject = fn.armedSubject;
        disarmReport();
        // (never one a repair of plain own's resolves - a merge's share, a `let` declared without a value: there the
        // flag decides as plain own does, and the report is not counted)
        fn.shapeSubject = resolvedByShare(op) ? mlir::Value() : subject;
        auto shapeSubjectGone = llvm::make_scope_exit([&]() { fn.shapeSubject = {}; });
        if (!value || !reportShapeOfSecondReference(op, rootOf(value), name))
        {
            fn.armedSubject = subject;
            auto diag = op->emitError() << TSLANG_CODE(20778) << (name == "this value" ? std::string("a value") : ("'" + name + "'").str())
                        << " takes a second reference; -mm=own cannot prove a move or a borrow here yet";
            noteLostFacts(diag);
        }

        signalPassFailure();
    }

    bool OwnershipInferencePass::reportShapeOfSecondReference(mlir::Operation *op, mlir::Value root, llvm::StringRef name)
    {
        // a method read through an interface (`return o.fn`): its object is whatever the interface
        // shows, which a method value cannot own (a class's method value can: spec 89)
        // (--own-fallback=count counts it as rc does, through the tag of the interface's vtable: methodValueOf - the
        // report is offered to the count as any second reference's)
        if (auto boundOp = root.getDefiningOp<mlir_ts::CreateBoundFunctionOp>();
            !countsFallback && boundOp && boundOp.getThisVal().getDefiningOp<mlir_ts::ExtractInterfaceThisOp>())
        {
            op->emitError() << TSLANG_CODE(20779) << "a method read through an interface cannot be stored or returned under -mm=own yet: "
                          "call it where it is read, or take the method from the class";
            return true;
        }

        auto f = getFunction();

        // returned, where another return gives a borrow of an argument and this one does not, or
        // the other way round: the callers cannot be told which they get
        if (isReturned(root))
        {
            auto param = borrowedParam(root);
            if (auto *other = otherReturn(param))
            {
                auto diag = op->emitError() << TSLANG_CODE(20780) << "'" << f.getName()
                                               << "' returns a borrow of its argument on some paths and another value on "
                                                  "others; -mm=own cannot tell its callers whether they own the result";
                diag.attachNote(other->getLoc())
                    << (param >= 0 ? "returns another value here" : "returns a borrow of its argument here");
                return true;
            }
        }

        // a parameter's value, or a part of it, returned or kept: a fact its callers must know
        // (spec 15), and noteLostFacts says why they cannot
        if (auto param = borrowedParam(root); param >= 0)
        {
            // the retain of a parameter's copy for a closure's box (MLIRGen's mlirGenRetainCaptured
            // reads the slot again for the box's field), the box of a closure that escapes - a
            // parameter nothing assigns is captured by copy, and its cell used to be refused the same
            // way (decideEscaping)
            // the box's field is named after what it captures, with or without `--di`
            std::string captured;
            auto isBoxFill = [&](mlir::Operation *user) {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto propertyRefOp = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>()
                                             : mlir_ts::PropertyRefOp();
                if (!propertyRefOp || !closureOfBox(propertyRefOp.getObjectRef()) || user->getLoc() != op->getLoc())
                {
                    return false;
                }

                auto boxType = mlir::dyn_cast<mlir_ts::RefType>(propertyRefOp.getObjectRef().getType());
                auto tupleType = boxType ? mlir::dyn_cast<mlir_ts::TupleType>(boxType.getElementType()) : mlir_ts::TupleType();
                auto position = propertyRefOp.getPosition();
                if (tupleType && position < tupleType.size())
                {
                    if (auto fieldName = mlir::dyn_cast_or_null<mlir::StringAttr>(tupleType.getFieldInfo(position).id))
                    {
                        captured = fieldName.getValue().str();
                    }
                }

                return true;
            };
            auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(op);
            auto retainedRead = retainOp ? retainOp->getOperand(0).getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
            auto boxFill = retainedRead && llvm::any_of(retainedRead.getReference().getUsers(), [&](mlir::Operation *user) {
                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                return loadOp && llvm::any_of(loadOp->getUsers(), isBoxFill);
            });
            if (boxFill)
            {
                // --own-fallback=count: offered to the count - rc's retain of the parameter's copy for the box is kept, an
                // extra owner the box's release gives back, and the caller keeps its own (own fallback closures design, PR 1)
                fn.armedSubject = fn.shapeSubject;
                auto diag = op->emitError() << TSLANG_CODE(20781) << "a closure that escapes owns what it captures, but -mm=own cannot move ";
                if (captured.empty())
                {
                    diag << "this variable";
                }
                else
                {
                    diag << "'" << captured << "'";
                }

                diag << " into it: its value is the caller's";
                return true;
            }

            // --own-fallback=count: a parameter returned whose callers cannot be told the result borrows it is counted - rc's
            // retain of it for the return is kept, so each caller is given the count it releases, as under rc (USER RULING
            // 2026-12-09: the fallback is a general rule). So is a parameter kept whose callers cannot be made to give it
            // up: rc's retain for what keeps it stays, and the callers go on releasing theirs. The report is about the value
            // the check is (reportSecondReference).
            fn.armedSubject = fn.shapeSubject;

            auto diag = op->emitError() << TSLANG_CODE(20782) << "'" << (name == "this value" ? paramName(param) : name);
            if (isReturned(root))
            {
                diag << "' is a parameter, returned here, but -mm=own cannot tell the callers of "
                     << quotedFunctionName(f.getName()) << " that the result borrows it";
            }
            else
            {
                diag << "' is a parameter, kept here, but -mm=own cannot make the callers of "
                     << quotedFunctionName(f.getName()) << " give it up";
                // a generator method another module may call keeps its `this` unless it says so (TSLANG 217)
                auto makesGeneratorState = false;
                f.walk([&](mlir_ts::NewOp newOp) {
                    auto valueRefType = mlir::dyn_cast<mlir_ts::ValueRefType>(newOp.getType());
                    auto stateType = valueRefType ? mlir::dyn_cast<mlir_ts::TupleType>(valueRefType.getElementType())
                                                  : mlir_ts::TupleType();
                    if (stateType && stateType.size() > 0)
                    {
                        auto id = mlir::dyn_cast_or_null<mlir::StringAttr>(stateType.getFieldInfo(0).id);
                        makesGeneratorState = makesGeneratorState || (id && id.getValue() == GENERATOR_STEP);
                    }
                });
                if ((name == "this value" ? paramName(param) : name) == THIS_NAME && makesGeneratorState)
                {
                    diag.attachNote(f.getLoc()) << "a generator method of an exported class borrows its 'this' only when it "
                                                   "says '@" BORROWS_DECORATOR "(\"this\")'";
                }

                // an array of values that own nothing: the function may keep a copy of it, when it says so (spec 71) -
                // a rest parameter's above all, which no caller sees again (TSLANG 233: `make(L)` of a constructor that
                // keeps `...items: number[]`, given as `new (...args: number[]) => L`)
                auto inputs = f.getArgumentTypes();
                if (static_cast<size_t>(param) < inputs.size() && isCopyableArray(inputs[param]) &&
                    !f->hasAttr(OWN_DECLARED_COPIES_ATTR_NAME))
                {
                    diag.attachNote(f.getLoc()) << "'@" COPIES_DECORATOR "' on " << quotedFunctionName(f.getName())
                                                << " lets -mm=own keep a copy of it";
                }
            }

            noteLostFacts(diag);
            return true;
        }

        // a store into a local whose value is not this function's to replace: a parameter's slot, or
        // a local that owns nothing (MLIRGen's takeOwnershipOfLocal)
        auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
        if (auto slot = storeOp ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            slot && !isOwningVariable(slot) && !isResultSlot(slot))
        {
            // a parameter's slot, assigned (isParameterSlot is the unassigned one)
            auto argument = mlir::dyn_cast_or_null<mlir::BlockArgument>(slot.getInitializer());
            if (argument && argument.getOwner()->isEntryBlock() &&
                mlir::isa<mlir_ts::FuncOp>(argument.getOwner()->getParentOp()) && !countsParamCell(slot))
            {
                op->emitError() << TSLANG_CODE(20783) << "'" << varName(slot) << "' is a parameter and cannot be assigned under -mm=own yet";
                return true;
            }

            // MLIRGen makes no owner of a local declared without a value, nor of one declared in a
            // catch or finally clause, whose release would be a call inside an exception funclet
            if (!slot.getInitializer())
            {
                op->emitError() << TSLANG_CODE(20784) << "'" << varName(slot)
                                   << "' owns nothing under -mm=own (it is declared without a value, or in a catch or "
                                      "finally clause), so it cannot be given a new value here";
                return true;
            }
        }

        // merged from branches or loop iterations
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(root); argument && !argument.getOwner()->isEntryBlock())
        {
            op->emitError() << TSLANG_CODE(20785) << (name == "this value" ? std::string("a value") : ("'" + name + "'").str())
                << " is merged from several branches (`?:`, `&&`, `||`, `??`, a loop); -mm=own cannot "
                   "prove which one owns it yet";
            return true;
        }

        auto loadOp = root.getDefiningOp<mlir_ts::LoadOp>();

        // a read of a global
        if (auto addressOfOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp())
        {
            // a local that reads it: phase 3's borrow, which a call or an assignment of the global
            // may end
            if (auto retainSlotOp = mlir::dyn_cast<mlir_ts::RetainSlotOp>(op))
            {
                // --own-fallback=count: the local is counted, as under rc - its retain of what it reads is kept, and its
                // release; it holds the global's value until its last use, whatever is given to the global meanwhile.
                // The report is about the local (not one a repair of plain own's resolves: resolvedByShare).
                if (!resolvedByShare(op))
                {
                    fn.armedSubject = retainSlotOp.getSlot();
                }

                op->emitError() << TSLANG_CODE(20786) << "'" << name << "' borrows the global '" << addressOfOp.getGlobalName()
                                   << "', but -mm=own cannot prove the global keeps its value while '" << name
                                   << "' is used: a call or an assignment may overwrite it";
                return true;
            }

            op->emitError() << TSLANG_CODE(20787) << "'" << name << "' borrows the global '" << addressOfOp.getGlobalName()
                               << "' and cannot be stored, returned or captured";
            return true;
        }

        // a read of a captured variable, through its cell
        if (loadOp && isLoadedCell(loadOp.getReference()))
        {
            if (name == "this value")
            {
                op->emitError() << TSLANG_CODE(20788) << "a value that borrows a captured variable cannot be stored, returned or captured";
            }
            else
            {
                op->emitError() << TSLANG_CODE(20789) << "'" << name << "' borrows a captured variable and cannot be stored, returned or captured";
            }
            return true;
        }

        // an object literal built in a local, holding a value it owns: moved only into an owning
        // local or the result (recordRetainOf)
        auto record = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!record && storeOp)
        {
            auto propertyRefOp = storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
            record = propertyRefOp ? propertyRefOp->getOperand(0).getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        }

        if (record && !isOwningVariable(record) && record.getInitializer() &&
            record.getInitializer().getDefiningOp<mlir_ts::ConstantOp>())
        {
            op->emitError() << TSLANG_CODE(20790) << "an object literal that holds a value it owns is moved only into a local or "
                          "returned as it is; -mm=own cannot move it here yet";
            return true;
        }

        return false;
    }

    llvm::StringRef OwnershipInferencePass::paramName(int index)
    {
        llvm::StringRef name = "this value";
        getFunction()->walk([&](mlir_ts::VariableOp varOp) {
            auto argument = mlir::dyn_cast_or_null<mlir::BlockArgument>(varOp.getInitializer());
            if (argument && argument.getOwner()->isEntryBlock() && static_cast<int>(argument.getArgNumber()) == index)
            {
                name = varName(varOp);
            }
        });

        return name;
    }

    bool OwnershipInferencePass::isReturned(mlir::Value root)
    {
        auto returned = false;
        forEachUse(root, [&](mlir::Operation *user, mlir::Value used) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
            auto slot = storeOp && storeOp.getValue() == used ? storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>()
                                                              : mlir_ts::VariableOp();
            returned = returned || (slot && isResultSlot(slot));
        });

        return returned;
    }

    mlir::Operation *OwnershipInferencePass::otherReturn(int param)
    {
        mlir::Operation *found = nullptr;
        getFunction()->walk([&](mlir_ts::StoreOp storeOp) {
            auto slot = storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
            if (found || !slot || !isResultSlot(slot) || holdsNoBlock(storeOp.getValue()))
            {
                return;
            }

            auto borrows = borrowedParam(storeOp.getValue());
            if (param >= 0 ? borrows != param : borrows >= 0)
            {
                found = storeOp;
            }
        });

        return found;
    }

    void OwnershipInferencePass::noteLostFacts(mlir::InFlightDiagnostic &diag)
    {
        auto f = getFunction();
        if (auto why = f->getAttrOfType<mlir::StringAttr>(OWN_FACTS_LOST_ATTR_NAME))
        {
            diag.attachNote(f.getLoc()) << quotedFunctionName(f.getName()) << " could return a borrow or keep a parameter, but "
                                        << why.getValue();
        }
    }

    void OwnershipInferencePass::reportKeptOnSomePaths(mlir::Operation *move, mlir::Operation *exit, llvm::StringRef name)
    {
        if (!reporting())
        {
            return;
        }

        auto diag = move->emitError() << TSLANG_CODE(20791) << "'" << name
                                         << "' is moved here on some paths only; -mm=own cannot release it "
                                            "on the others yet";
        diag.attachNote(exit->getLoc()) << "returns here without moving it; the caller gave it up";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportHandleInOwningUnion(mlir::Operation *op)
    {
        auto handleIn = llvm::any_of(op->getOperandTypes(), [](mlir::Type type) {
            return MLIRTypeHelper::isSharedHandleType(type);
        });
        if (!handleIn)
        {
            return;
        }

        for (auto resultType : op->getResultTypes())
        {
            if (!MLIRTypeHelper::isSharedInOwningUnionType(resultType))
            {
                continue;
            }

            if (!reporting())
            {
                return;
            }

            auto unionType = resultType;
            if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(unionType))
            {
                unionType = optionalType.getElementType();
            }

            mlir::Type shared;
            mlir::Type owning;
            for (auto member : mlir::cast<mlir_ts::UnionType>(unionType).getTypes())
            {
                if (mlir::isa<mlir_ts::SharedType>(member))
                {
                    shared = shared ? shared : member;
                }
                else if (!owning && MLIRTypeHelper::ownsHeapMemoryOfUnionMember(member))
                {
                    owning = member;
                }
            }

            auto diag = op->emitError() << TSLANG_CODE(20792) << "a " << printed(shared) << " in a union with ";
            if (owning)
            {
                diag << "'" << printed(owning) << "', which -mm=own does not count,";
            }
            else
            {
                diag << "a member -mm=own does not count,";
            }

            diag << " is not supported";
            signalPassFailure();
            return;
        }
    }

    std::string OwnershipInferencePass::printed(mlir::Type type)
    {
        llvm::SmallString<128> text;
        llvm::raw_svector_ostream out(text);
        MLIRPrinter printer{};
        printer.printType<llvm::raw_svector_ostream>(out, type);
        return text.str().str();
    }

    void OwnershipInferencePass::reportGivenNotOwned(mlir::Operation *call, mlir::Value arg)
    {
        if (!reporting())
        {
            return;
        }

        llvm::StringRef name = ownerName(arg);
        if (auto loadOp = rootOf(arg).getDefiningOp<mlir_ts::LoadOp>())
        {
            if (auto varOp = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>())
            {
                name = varName(varOp);
            }
        }

        auto callee = calleeName(call);
        // a value no variable holds is just "an argument"
        auto argument = name == "this value" ? std::string("an argument") : ("argument '" + name + "'").str();
        auto diag = call->emitError() << TSLANG_CODE(20793) << argument << " is given to '" << (callee.empty() ? "a function" : callee)
                                              << "', which keeps it, but -mm=own cannot move it here: this "
                                                 "function does not own it";
        noteLostFacts(diag);
        signalPassFailure();
    }

    mlir_ts::StoreOp OwnershipInferencePass::captureFillOf(mlir::Operation *op)
    {
        auto isFill = [](mlir_ts::StoreOp storeOp) {
            auto propertyRefOp = storeOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
            return propertyRefOp && closureOfBox(propertyRefOp.getObjectRef());
        };

        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
        {
            return isFill(storeOp) ? storeOp : mlir_ts::StoreOp();
        }

        if (!mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainCellOp>(op))
        {
            return {};
        }

        // the retain, made where the box is filled (mlirGenResolveCapturedVars), of what goes into it
        auto fillOf = [&](mlir::Value value) {
            for (auto *user : value.getUsers())
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if (storeOp && storeOp.getValue() == value && user->getLoc() == op->getLoc() && isFill(storeOp))
                {
                    return storeOp;
                }
            }

            return mlir_ts::StoreOp();
        };

        auto value = op->getOperand(0);
        if (auto storeOp = fillOf(value))
        {
            return storeOp;
        }

        // a copy of a local: its slot is read again for the box's field
        if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
        {
            for (auto *user : loadOp.getReference().getUsers())
            {
                auto readOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                if (auto storeOp = readOp ? fillOf(readOp.getResult()) : mlir_ts::StoreOp())
                {
                    return storeOp;
                }
            }
        }

        return {};
    }

    OwnershipInferencePass::CaptureSite OwnershipInferencePass::captureSiteOf(mlir::Operation *op)
    {
        auto fill = captureFillOf(op);
        if (!fill)
        {
            return {std::string(), op->getLoc()};
        }

        auto propertyRefOp = fill.getReference().getDefiningOp<mlir_ts::PropertyRefOp>();
        CaptureSite site{fieldName(propertyRefOp), op->getLoc()};
        if (auto uses = closureOfBox(propertyRefOp.getObjectRef())->getAttrOfType<mlir::DictionaryAttr>(CAPTURE_USES_ATTR_NAME))
        {
            if (auto use = uses.getAs<mlir::LocationAttr>(site.name))
            {
                site.location = use;
            }
        }

        return site;
    }

    std::string OwnershipInferencePass::namedByCapture(llvm::StringRef name, const CaptureSite &first, const CaptureSite &second)
    {
        if (name != "this value")
        {
            return name.str();
        }

        return !first.name.empty() ? first.name : !second.name.empty() ? second.name : name.str();
    }

    void OwnershipInferencePass::reportCycleMove(mlir::Operation *cycleMove)
    {
        // the caller's `reporting()` said to report, or no check runs (asked once: a dry run counts each)
        mlir::Value value;
        mlir::Value place;
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(cycleMove))
        {
            value = storeOp.getValue();
            place = storeOp.getReference();
        }
        else if (auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(cycleMove))
        {
            value = pushOp.getItems().empty() ? mlir::Value() : pushOp.getItems().front();
            place = pushOp.getOp();
        }

        // the object moved: through the views that widen it, read out of its local
        while (value && value.getDefiningOp() &&
               (mlir::isa<mlir_ts::OptionalValueOp>(value.getDefiningOp()) ||
                (mlir::isa<mlir_ts::CastOp>(value.getDefiningOp()) && isView(value.getDefiningOp()))))
        {
            value = value.getDefiningOp()->getOperand(0);
        }

        std::string moved = "the object";
        if (value)
        {
            auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
            auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
            auto name = varOp ? varName(varOp) : describe(value);
            if (!name.empty() && name != "this value" && !name.starts_with("."))
            {
                moved = "'" + name.str() + "'";
            }
        }

        auto where = place ? describePlace(place) : std::string("a field");
        auto kept = cycleMove->getAttrOfType<mlir::LocationAttr>(OWN_CYCLE_MOVE_ATTR_NAME);
        auto self = !kept || kept == cycleMove->getLoc();
        auto diag = cycleMove->emitError() << TSLANG_CODE(20794) << "ownership cycle: "
                    << moved << " is moved into " << where << ", " << (self ? "a place in itself" : "inside an object it already owns")
                    << "; -mm=own cannot free a cycle";
        if (!self)
        {
            diag.attachNote(kept) << "it came to own that object here";
        }

        diag.attachNote() << "make a field in the cycle @" WEAK_DECORATOR ", or use --own-fallback=count (which never frees the cycle)";
        signalPassFailure();
    }

    mlir::Operation *OwnershipInferencePass::cycleMoveBefore(mlir::Operation *use, mlir::Operation *move)
    {
        auto *function = use->getParentWithTrait<mlir::OpTrait::IsIsolatedFromAbove>();
        if (!function || !move || function != move->getParentWithTrait<mlir::OpTrait::IsIsolatedFromAbove>())
        {
            return nullptr;
        }

        llvm::SmallVector<mlir::Operation *> cycleMoves;
        function->walk([&](mlir::Operation *op) {
            if (op->hasAttr(OWN_CYCLE_MOVE_ATTR_NAME))
            {
                cycleMoves.push_back(op);
            }
        });

        if (cycleMoves.empty())
        {
            return nullptr;
        }

        mlir::DominanceInfo dominance(function);
        for (auto *cycleMove : cycleMoves)
        {
            if (!dominance.properlyDominates(move, cycleMove))
            {
                continue;
            }

            if (cycleMove == use || dominance.properlyDominates(cycleMove, use))
            {
                return cycleMove;
            }

            // a read feeding the move: the object whose field it stores into
            llvm::SmallPtrSet<mlir::Operation *, 16> seen;
            llvm::SmallVector<mlir::Value> work(cycleMove->getOperands().begin(), cycleMove->getOperands().end());
            while (!work.empty())
            {
                auto *def = work.pop_back_val().getDefiningOp();
                if (!def || !seen.insert(def).second || !dominance.properlyDominates(move, def))
                {
                    continue;
                }

                if (def == use)
                {
                    return cycleMove;
                }

                work.append(def->getOperands().begin(), def->getOperands().end());
            }
        }

        return nullptr;
    }

    void OwnershipInferencePass::reportUseAfterMove(mlir::Operation *use, mlir::Operation *move, llvm::StringRef name)
    {
        noteLocalLetCandidate(move, llvm::StringRef());
        if (!reporting())
        {
            return;
        }

        auto useSite = captureSiteOf(use);
        auto moveSite = captureSiteOf(move);
        auto named = namedByCapture(name, useSite, moveSite);

        // the value moved into an object that is then moved into a field of the value itself
        // (OWN_CYCLE_MOVE_ATTR_NAME): the use reads it through that cycle - reported as the cycle, at
        // the move that closes it
        if (auto *cycleMove = cycleMoveBefore(use, move))
        {
            reportCycleMove(cycleMove);
            return;
        }

        // --own-fallback=count: a value moved into a select (`set ? n : m`) and used after it is offered to
        // countRefusedValues, which counts it with the select and the select's other value; so is one moved into a field
        // of an object literal being built (`{ start: p, .. }`), which then gets a count of its own there
        // (literalFieldStore). A move into a local, another field or a call is not: the place it moved into keeps none
        // of rc's ops for it (a `let` given it on one path only leaked what it was given on the other)
        // ...and one moved into a method value (`h.f = v.get`, `m = v.get`): under rc its retain counts the object
        // through the tag, so counted it keeps rc's ops whole (methodValueOf, own fallback method values design)
        auto movedStore = mlir::dyn_cast<mlir_ts::StoreOp>(move);
        auto intoMethodValue = (movedStore && methodValueOf(movedStore.getValue())) ||
                               (move->getNumResults() == 1 && methodValueOf(move->getResult(0)));
        if (dryRun && countsFallback && fn.armedSubject &&
            (mlir::isa<mlir::arith::SelectOp>(move) || literalFieldStore(movedStore) || intoMethodValue))
        {
            fn.usedAfterMoves.insert(fn.armedSubject);
        }

        auto diag = named == "this value"
                        ? mlir::emitError(useSite.location) << TSLANG_CODE(20795) << "a value is used here after it was moved"
                        : mlir::emitError(useSite.location) << TSLANG_CODE(20796) << "'" << named << "' is used here after its value was moved";
        diag.attachNote(moveSite.location) << "value moved here";
        if (!moveSite.name.empty())
        {
            diag.attachNote() << CLOSURES_SHARE_NOTE;
        }

        signalPassFailure();
    }

    void OwnershipInferencePass::reportMovedInLoop(mlir::Operation *move, llvm::StringRef name)
    {
        noteLocalLetCandidate(move, llvm::StringRef());
        if (!reporting())
        {
            return;
        }

        auto moveSite = captureSiteOf(move);
        auto diag = mlir::emitError(moveSite.location) << TSLANG_CODE(20797) << "'" << namedByCapture(name, moveSite, moveSite)
                                                       << "' is moved inside a loop but was made outside it; only a borrow "
                                                          "could do that, and -mm=own cannot prove one yet";
        if (!moveSite.name.empty())
        {
            diag.attachNote() << CLOSURES_SHARE_NOTE;
        }

        signalPassFailure();
    }

    void OwnershipInferencePass::reportBorrowOutlives(mlir::Operation *use, mlir::Operation *end, llvm::StringRef name, llvm::StringRef owner)
    {
        // a borrow of what a refused call gave (`const it = arr.values()` of a class array, in a global, #2065): the
        // refusal (20773) says what to change, a borrow used after its owner is released does not
        if (refusesCannotShare())
        {
            return;
        }

        if (!reporting())
        {
            return;
        }

        // (a local's release where its scope ends, at the function's exit, is no use the program wrote: the local's
        // declaration is - a for-of's held array, `for (const x of b.v)`, #1414)
        auto location = use->getLoc();
        if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(use))
        {
            if (auto varOp = releaseSlotOp->getOperand(0).getDefiningOp<mlir_ts::VariableOp>())
            {
                location = varOp->getLoc();
            }
        }

        // an owner no variable holds either: "the value it borrows"
        if (owner == "this value")
        {
            auto diag = mlir::emitError(location) << TSLANG_CODE(20798) << (name == "this value" ? std::string("a value") : ("'" + name + "'").str())
                        << " is used here after the value it borrows is released or overwritten";
            diag.attachNote(end->getLoc()) << "the value it borrows is released or overwritten here";
            signalPassFailure();
            return;
        }

        auto diag = name == "this value"
                        ? mlir::emitError(location) << TSLANG_CODE(20799) << "a value that borrows '" << owner << "' is used here after '" << owner
                                                                             << "' is released or overwritten"
                        : mlir::emitError(location) << TSLANG_CODE(20800) << "'" << name << "' borrows '" << owner << "' but is used here after '" << owner
                                                         << "' is released or overwritten";
        diag.attachNote(end->getLoc()) << "'" << owner << "' is released or overwritten here";
        signalPassFailure();
    }

    llvm::StringRef OwnershipInferencePass::weakFieldShortName(llvm::StringRef weakField)
    {
        auto dot = weakField.rfind('.');
        return dot == llvm::StringRef::npos ? weakField : weakField.drop_front(dot + 1);
    }

    void OwnershipInferencePass::reportWeakFieldCallDrops(mlir::Operation *call, mlir_ts::WeakRefDerefOp read)
    {
        if (!reporting())
        {
            return;
        }

        auto callee = calleeName(call);
        auto diag = call->emitError() << TSLANG_CODE(20801) << "'" << weakFieldShortName(read.getWeakField().value_or("")) << "' is a @" WEAK_DECORATOR
                                         << " field and " << (callee.empty() ? std::string("the call") : "'" + callee + "'")
                                         << " may free objects; the call could free the object it runs on";
        diag.attachNote(call->getLoc()) << "'@" NO_DROPS_DECORATOR "' on the method, or '@" FINAL_DECORATOR
                                        "' on its class, says it frees nothing; else read the field after the call";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportPlaceBorrowOutlives(mlir::Operation *use, mlir::Operation *drop, llvm::StringRef name,
                                   llvm::StringRef place)
    {
        if (!reporting())
        {
            return;
        }

        // a value no variable holds - a read given straight to a call, a returned field - is described
        // by what it borrows
        auto diag = name == "this value"
                        ? use->emitError() << TSLANG_CODE(20802) << "a value that borrows " << place
                                                                  << " is used here after it may be released or overwritten"
                        : use->emitError() << TSLANG_CODE(20803) << "'" << name << "' borrows " << place
                                              << " but is used here after it may be released or overwritten";
        diag.attachNote(drop->getLoc()) << "it may be released or overwritten here";
        // why a call of a method that writes nothing may: an override (TSLANG 48)
        if (auto method = drop->getAttrOfType<mlir::FlatSymbolRefAttr>(OWN_OVERRIDABLE_CALL_ATTR_NAME))
        {
            diag.attachNote(drop->getLoc())
                << "'" << method.getValue() << "' may be overridden in another module by a method that does; '@" FINAL_DECORATOR
                << "' on the method, or on its class, says it is not";
        }
        // ...or a call of a function here that reaches such a call (TSLANG 60)
        else if (auto via = drop->getAttrOfType<mlir::ArrayAttr>(OWN_OVERRIDABLE_VIA_ATTR_NAME); via && via.size() >= 2)
        {
            // `'Prop.tick' calls 'setNodeTransform', which calls 'GameWorld.setGameNodeTransform'`
            auto &note = diag.attachNote(drop->getLoc());
            note << "'" << mlir::cast<mlir::StringAttr>(via[1]).getValue() << "' calls '";
            for (auto index = 2u; index < via.size(); ++index)
            {
                note << mlir::cast<mlir::StringAttr>(via[index]).getValue() << "', which calls '";
            }

            note << mlir::cast<mlir::FlatSymbolRefAttr>(via[0]).getValue()
                 << "'; that method may be overridden in another module by a method that does; '@" << FINAL_DECORATOR
                 << "' on the method, or on its class, says it is not";
        }

        signalPassFailure();
    }

    void OwnershipInferencePass::reportPlaceBorrowerAssigned(mlir::Operation *op, llvm::StringRef name, llvm::StringRef place)
    {
        noteLocalLetCandidate(op, name);
        if (!reporting())
        {
            return;
        }

        op->emitError() << TSLANG_CODE(20804) << "'" << name << "' borrows " << place << " and cannot be assigned; -mm=own cannot prove that yet";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportMovedBorrowingLet(mlir::Operation *taker, llvm::StringRef name)
    {
        if (!reporting())
        {
            return;
        }

        taker->emitError() << TSLANG_CODE(20805) << "'" << name
                              << "' is moved here, but it is given a value it borrows elsewhere; -mm=own cannot tell whether it owns what it holds";
        signalPassFailure();
    }

    bool OwnershipInferencePass::readsBorrowingLiteral(mlir::Operation *op)
    {
        if (!countsFallback || run.borrowingLiterals.empty())
        {
            return false;
        }

        // each value the op takes that can hold the literal's box (one that owns heap memory: not a number read out of the
        // literal beside what escapes), back through the reads, casts and fields it is made of, to the literal it comes
        // out of; a walk too long to finish refuses, as counting it might crash
        llvm::SmallVector<mlir::Value> work;
        for (auto operand : op->getOperands())
        {
            if (ownsHeap(operand) ||
                mlir::isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(operand.getType()))
            {
                work.push_back(operand);
            }
        }

        llvm::SmallPtrSet<mlir::Operation *, 16> seen;
        while (!work.empty())
        {
            auto value = work.pop_back_val();
            if (run.borrowingLiterals.contains(value))
            {
                return true;
            }

            auto *def = value.getDefiningOp();
            if (!def || !seen.insert(def).second)
            {
                continue;
            }

            if (seen.size() > 256)
            {
                return true;
            }

            if (mlir::isa<mlir_ts::CastOp, mlir_ts::LoadOp, mlir_ts::PropertyRefOp, mlir_ts::CreateBoundFunctionOp>(def) || isView(def))
            {
                work.append(def->getOperands().begin(), def->getOperands().end());
            }
            else if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(def); varOp && varOp.getInitializer())
            {
                work.push_back(varOp.getInitializer());
            }

            // a block or a local filled by stores (a literal copied into the object it is given as, field by field)
            if (mlir::isa<mlir_ts::NewOp, mlir_ts::VariableOp>(def))
            {
                for (auto *user : value.getUsers())
                {
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                    auto fieldOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
                    if (storeOp && storeOp.getReference() == value)
                    {
                        work.push_back(storeOp.getValue());
                    }

                    if (!fieldOp)
                    {
                        continue;
                    }

                    for (auto *fieldUser : fieldOp->getUsers())
                    {
                        auto fieldStore = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                        if (fieldStore && fieldStore.getReference() == fieldOp.getResult())
                        {
                            work.push_back(fieldStore.getValue());
                        }
                    }
                }
            }
        }

        return false;
    }

    void OwnershipInferencePass::reportPlaceBorrowEscapes(mlir::Operation *op, llvm::StringRef name, llvm::StringRef place)
    {
        noteLocalLetCandidate(op, name);
        noteMergedBorrow(op);
        if (readsBorrowingLiteral(op) ? !reportingUncounted() : !reporting())
        {
            return;
        }

        // (--own-fallback=count: a merge whose lent results take a share each (noteMergedCalls) is resolved as plain own
        // resolves it - a count of what they borrow too would be one nothing gives back)
        if (llvm::any_of(op->getOperands(), [&](mlir::Value operand) { return fn.sharedMerges.contains(rootOf(operand)); }))
        {
            fn.armedSubject = {};
        }

        // an element of a class array pushed into the array a spread makes (`[...bodies]`): the same copy as `slice`, and the
        // same error, which says what to change (#2085)
        if (auto pushOp = mlir::dyn_cast<mlir_ts::ArrayPushOp>(op))
        {
            auto varOp = pushOp->getOperand(0).getDefiningOp<mlir_ts::VariableOp>();
            auto spread = varOp && llvm::any_of(varOp->getUsers(), [](mlir::Operation *user) {
                return user->hasAttr(SPREAD_ARRAY_LITERAL_ATTR_NAME);
            });
            auto arrayType = varOp ? mlir::dyn_cast<mlir_ts::ArrayType>(varOp.getType().getElementType()) : mlir_ts::ArrayType();
            auto classType = arrayType ? mlir::dyn_cast<mlir_ts::ClassType>(arrayType.getElementType()) : mlir_ts::ClassType();
            if (spread && classType)
            {
                auto className = classType.getName().getValue();
                op->emitError() << TSLANG_CODE(20773) << "a spread would give an element of type '" << className
                                << "' a second owner, which -mm=own cannot do; hold the elements as 'Shared<" << className << ">'";
                signalPassFailure();
                return;
            }
        }

        auto diag = name == "this value"
                        ? op->emitError() << TSLANG_CODE(20806) << "a value that borrows " << place << " cannot be stored, returned or captured"
                        : op->emitError() << TSLANG_CODE(20807) << "'" << name << "' borrows " << place << " and cannot be stored, returned or captured";
        noteLostFacts(diag);
        signalPassFailure();
    }

    void OwnershipInferencePass::reportMovedWhileBorrowed(mlir::Operation *op, llvm::StringRef owner, llvm::StringRef borrower)
    {
        if (!reporting())
        {
            return;
        }

        // no local borrows it by name: another of its reads does (TSLANG 47 named it 'another variable')
        if (borrower.empty())
        {
            op->emitError() << TSLANG_CODE(20808) << "'" << owner << "' is moved here while another read of it still borrows it; a borrowed "
                                           "value cannot be moved";
            signalPassFailure();
            return;
        }

        op->emitError() << TSLANG_CODE(20809) << "'" << owner << "' is moved here while '" << borrower
                           << "' borrows it; a borrowed value cannot be moved";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportBorrowEscapes(mlir::Operation *op, llvm::StringRef name, llvm::StringRef owner)
    {
        noteLocalLetCandidate(op, name);
        if (!reporting())
        {
            return;
        }

        // an owner no variable holds (a tuple a call returned, destructured): a temporary
        auto diag = owner == "this value"
                        ? op->emitError() << TSLANG_CODE(20810) << (name == "this value" ? std::string("a value") : ("'" + name + "'").str())
                              << " borrows a temporary and cannot be stored, returned or captured"
                        : op->emitError() << TSLANG_CODE(20811) << (name == "this value" ? std::string("a value that borrows '") : ("'" + name + "' borrows '").str())
                              << owner << (name == "this value" ? "' cannot" : "' and cannot") << " be stored, returned or captured";
        noteLostFacts(diag);
        signalPassFailure();
    }

    void OwnershipInferencePass::reportBorrowerAssigned(mlir::Operation *op, llvm::StringRef name, llvm::StringRef owner)
    {
        noteLocalLetCandidate(op, name);
        if (!reporting())
        {
            return;
        }

        op->emitError() << TSLANG_CODE(20812) << "'" << name << "' borrows '" << owner << "' and cannot be assigned; -mm=own cannot prove that yet";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportEscapingCellNotOwned(mlir::Operation *capture, mlir::Operation *escape, llvm::StringRef why)
    {
        if (!reportingUncounted())
        {
            return;
        }

        auto diag = capture->emitError() << TSLANG_CODE(20813) << "a closure that escapes owns what it captures, but -mm=own cannot move this "
                                       "variable into it: "
                    << why;
        diag.attachNote(escape->getLoc()) << "the closure escapes here";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportUsedAfterEscapingCapture(mlir::Operation *use, mlir::Operation *capture, llvm::StringRef name,
                                                                bool counted)
    {
        if (counted ? !reporting() : !reportingUncounted())
        {
            return;
        }

        auto useSite = captureSiteOf(use);
        auto captureSite = captureSiteOf(capture);
        auto diag = mlir::emitError(useSite.location) << TSLANG_CODE(20814) << "'" << namedByCapture(name, captureSite, useSite)
                                                      << "' is captured by a closure that escapes, and is still used here";
        diag.attachNote(captureSite.location) << "the closure takes it here";
        diag.attachNote() << CLOSURES_SHARE_NOTE;
        signalPassFailure();
    }

    void OwnershipInferencePass::reportClosureOutlives(mlir::Operation *use, mlir::Operation *end, llvm::StringRef closure,
                               llvm::StringRef captured)
    {
        if (!reportingUncounted())
        {
            return;
        }

        auto diag = use->emitError() << TSLANG_CODE(20815) << "'" << closure << "' borrows '" << captured << "', which it captures, but runs here after '"
                                        << captured << "' is released";
        diag.attachNote(end->getLoc()) << "'" << captured << "' is released here";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportCaptureNotOwned(mlir::Operation *op, llvm::StringRef captured)
    {
        if (!reportingUncounted())
        {
            return;
        }

        op->emitError() << TSLANG_CODE(20816) << "'" << captured << "' is captured by a closure, but -mm=own cannot tell who owns its value here";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportLeavesGenerator(mlir::Operation *made, mlir::Operation *leaves)
    {
        // --own-fallback=count (USER RULING 2026-12-09: what own refuses, the fallback leaves to rc, in every case):
        // the value leaves its generator as it may under -mm=rc, borrowing the generator's variable still, and the
        // program must not use it once the generator is gone. Said once, where it is made.
        if (countsFallback)
        {
            if (!dryRun && !quiet)
            {
                auto diag = mlir::emitWarning(made->getLoc()) << TSLANG_CODE(20817) << "-mm=own lets this value leave the generator whose variable it reads "
                                              "(--own-fallback=count), as -mm=rc does: it must not be used after the "
                                              "generator is gone";
                diag.attachNote(leaves->getLoc()) << "it leaves the generator here";
            }

            return;
        }

        if (!reporting())
        {
            return;
        }

        auto diag = made->emitError() << TSLANG_CODE(20818) << "a value that reads a variable of the generator it was made in cannot leave the "
                                    "generator: -mm=own has it borrow the variable. It can be called, kept in a "
                                    "variable of the generator, or given to a function that does not keep it";
        diag.attachNote(leaves->getLoc()) << "it leaves the generator here";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportCapturedParamAssigned(mlir::Operation *op, llvm::StringRef name)
    {
        if (!reportingUncounted())
        {
            return;
        }

        op->emitError() << TSLANG_CODE(20819) << "'" << name
                           << "' is a captured parameter and cannot be assigned under -mm=own: its value is the "
                              "caller's";
        signalPassFailure();
    }

    void OwnershipInferencePass::reportMovedOnSomePaths(mlir::Operation *move, mlir::Operation *release, llvm::StringRef name,
                                mlir::Operation *usedAt)
    {
        if (!reporting())
        {
            return;
        }

        auto moveSite = captureSiteOf(move);
        auto diag = mlir::emitError(moveSite.location) << TSLANG_CODE(20791) << "'" << namedByCapture(name, moveSite, moveSite)
                                                       << "' is moved here on some paths only; -mm=own cannot release it "
                                                          "on the others yet";
        diag.attachNote(release->getLoc()) << "released here on every path";
        if (usedAt)
        {
            diag.attachNote(usedAt->getLoc())
                << "used here, after the paths join, so it cannot be released before they do";
        }

        signalPassFailure();
    }

    void OwnershipInferencePass::noteSilentCountEvent(mlir::Operation *candidate, mlir::Operation *use, mlir::Operation *end)
    {
        if (candidate && use && end)
        {
            fn.silentCountEvents.try_emplace(candidate, SilentCountEvent{use->getLoc(), end->getLoc()});
        }
    }

    void OwnershipInferencePass::collectSilentCounts(size_t letsFrom, bool letsOnly)
    {
        auto countedUnit = [&](mlir::Value value) -> mlir::Value {
            if (!value)
            {
                return {};
            }

            auto unit = countedUnitOf(value);
            return fn.countedValues.contains(unit) ? unit : fn.countedValues.contains(value) ? value : mlir::Value();
        };

        llvm::SmallPtrSet<mlir::Operation *, 8> seen;

        // a `let` or a read used after a call that may free what it borrows, or after an overwrite (USER RULING 11-27)
        for (auto index = letsFrom; index < fn.letsUsedAfterCalls.size(); ++index)
        {
            auto *candidate = fn.letsUsedAfterCalls[index];
            // (one lent by its call is counted by --own-fallback=count, which warns there itself)
            if (auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(candidate))
            {
                if (auto init = varOp.getInitializer(); init && init.getDefiningOp() &&
                                                         fn.lentResultsCounted.contains(init.getDefiningOp()))
                {
                    continue;
                }
            }

            auto unit = candidate->getNumResults() == 1 ? countedUnit(candidate->getResult(0)) : mlir::Value();
            if (!unit || !seen.insert(candidate).second)
            {
                continue;
            }

            SilentCount count{candidate->getLoc(), "-mm=own counts this object here: it is used after it may be released "
                                                   "or overwritten", unit, std::nullopt};
            if (auto found = fn.silentCountEvents.find(candidate); found != fn.silentCountEvents.end())
            {
                count.event = std::make_pair(found->second.end, found->second.use);
            }

            fn.silentCounts.push_back(std::move(count));
        }

        if (letsOnly)
        {
            return;
        }

        // a `let` declared without a value, given a borrow (USER RULING 11-28)
        for (auto *candidate : fn.uninitializedLets)
        {
            auto unit = countedUnit(candidate->getResult(0));
            if (!unit || !seen.insert(candidate).second)
            {
                continue;
            }

            fn.silentCounts.push_back({candidate->getLoc(), "-mm=own counts this object here: a `let` declared without a "
                                                         "value is given a value it cannot own", unit, std::nullopt});
        }

        // a borrow merged with a value that owns (`c ? e : new B()`, USER RULING 11-28): the merge's share
        for (auto *retain : fn.mergeShareRetains)
        {
            if (!retain->hasAttr(OWN_MERGE_SHARE_ATTR_NAME))
            {
                continue;
            }

            // (one given to a `let` declared without a value is that `let`'s count, said above)
            if (auto retainOp = mlir::dyn_cast<mlir_ts::RetainOp>(retain))
            {
                if (auto storeOp = storeAfterRetain(retainOp))
                {
                    if (auto *slot = storeOp.getReference().getDefiningOp(); slot && fn.uninitializedLets.contains(slot))
                    {
                        continue;
                    }
                }
            }

            if (!seen.insert(retain).second)
            {
                continue;
            }

            fn.silentCounts.push_back({retain->getLoc(), "-mm=own counts this object here: it borrows on one path and owns "
                                                      "on another", countedUnitOf(retain->getOperand(0)), std::nullopt});
        }
    }

    void OwnershipInferencePass::warnSilentCounts()
    {
        for (auto &count : fn.silentCounts)
        {
            // (a value --own-fallback=count counted for a report is warned about by warnCounted, with that report)
            if (count.unit && llvm::is_contained(fn.countedOrder, count.unit))
            {
                continue;
            }

            auto diag = mlir::emitWarning(count.loc) << TSLANG_CODE(20820) << count.message;
            if (count.event)
            {
                diag.attachNote(count.event->first) << "it may be released or overwritten here";
                diag.attachNote(count.event->second) << "and is used here";
            }
        }

        fn.silentCounts.clear();
    }

    void OwnershipInferencePass::reportDecisions()
    {
        if (!report)
        {
            return;
        }

        getFunction()->walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(op) && op->hasAttr(OWN_COUNTED_ATTR_NAME))
            {
                mlir::emitRemark(op->getLoc()) << "own-report: counted";
            }
            // (every copy own makes - a string's, an `any`'s, a declared-copies array's - is a ts.StringCopy, and
            // so is one MLIRGen made)
            else if (mlir::isa<mlir_ts::StringCopyOp>(op))
            {
                mlir::emitRemark(op->getLoc()) << "own-report: copied";
            }
            // (an `assumed` one marks nothing: its callers made the value immortal, and are reported there)
            else if (auto makeImmortalOp = mlir::dyn_cast<mlir_ts::MakeImmortalOp>(op))
            {
                if (!makeImmortalOp.getAssumed())
                {
                    mlir::emitRemark(op->getLoc()) << "own-report: immortal";
                }
            }
            else if (mlir::isa<mlir_ts::MarkImmortalCellOp>(op))
            {
                mlir::emitRemark(op->getLoc()) << "own-report: immortal";
            }
        });
    }

} // namespace own_inference
