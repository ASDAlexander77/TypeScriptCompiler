// OwnershipSignaturePass (see OwnershipSignaturePass.h): an object a function takes out of a field and returns (#2873).

#include "OwnershipSignaturePass.h"

#define DEBUG_TYPE "own"

namespace own_signature
{

    // `const h = this.h; ... this.h = <another>; ... return h;`: the object leaves its field for the caller. The read takes it:
    // the field is empty from there, and the local is the object's owner, as of a call's result - so is the caller after
    // the return. (Left in the field, it was a borrow of `this` whose owner the function itself replaced: a second owner was
    // counted for the result, and a caller told it is a borrow never gave it back.)
    //
    // Nothing can see the field empty: every way on from the read gives it another value first, or is taken where the object
    // read is null, and no operation or call before that reads such a field.
    //
    // Where the field may keep the object on some way (`if (b) this.h = null; return h`), or is another object's
    // (`const h = a.h; b.h = null; return h`), the object gets one more owner at the read, counted, with a warning: the
    // function's, which it gives to the caller. What the function returns out of a field elsewhere is counted too then: a
    // result is the caller's on every way, or on none.
    class ReturnedFieldTakes
    {
      public:
        explicit ReturnedFieldTakes(mlir::ModuleOp module) : module(module)
        {
        }

        void run()
        {
            module.walk([&](mlir_ts::FuncOp funcOp) {
                llvm::SmallVector<mlir_ts::LoadOp> takes;
                llvm::SmallVector<mlir_ts::LoadOp> shares;
                funcOp.walk([&](mlir_ts::LoadOp loadOp) {
                    if (takenAndReturned(loadOp))
                    {
                        takes.push_back(loadOp);
                    }
                    else if (keptAndReturned(loadOp))
                    {
                        shares.push_back(loadOp);
                    }
                });
                if (takes.empty() && shares.empty())
                {
                    return;
                }

                // (seen before the reads are changed)
                llvm::SmallVector<std::pair<mlir_ts::LoadOp, mlir::Operation *>> others;
                funcOp.walk([&](mlir_ts::LoadOp loadOp) {
                    if (auto *count = countOfOtherResult(loadOp);
                        count && !llvm::is_contained(takes, loadOp) && !llvm::is_contained(shares, loadOp))
                    {
                        others.push_back({loadOp, count});
                    }
                });

                for (auto loadOp : takes)
                {
                    take(loadOp);
                }

                for (auto loadOp : shares)
                {
                    share(loadOp);
                }

                for (auto [loadOp, count] : others)
                {
                    count->erase();
                    loadOp->setAttr(OWN_FRESH_RESULT_ATTR_NAME, mlir::UnitAttr::get(module.getContext()));
                    takeOutOfField(loadOp, /*keeps=*/true);
                    warnCounted(loadOp, "is returned out of its field, where another result of the function is taken out of one");
                }
            });
        }

      private:
        mlir::ModuleOp module;

        // an object, an array, or one of them or null: what one owner holds
        static bool holdsBlockOrNull(mlir::Type type)
        {
            if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
            {
                type = optionalType.getElementType();
            }

            auto isBlock = [](mlir::Type each) {
                return mlir::isa<mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ObjectType, mlir_ts::ArrayType>(each);
            };
            auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type);
            if (!unionType)
            {
                return isBlock(type);
            }

            return llvm::count_if(unionType.getTypes(), isBlock) == 1 && llvm::all_of(unionType.getTypes(), [&](mlir::Type each) {
                       return isBlock(each) || mlir::isa<mlir_ts::NullType, mlir_ts::UndefinedType>(each);
                   });
        }

        // ...and an object: one that can be counted (an array cannot)
        static bool holdsObjectOrNull(mlir::Type type)
        {
            if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
            {
                type = optionalType.getElementType();
            }

            auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type);
            return holdsBlockOrNull(type) && !mlir::isa<mlir_ts::ArrayType>(type) &&
                   (!unionType || llvm::none_of(unionType.getTypes(), llvm::IsaPred<mlir_ts::ArrayType>));
        }

        static bool isReachable(mlir::Operation *from, mlir::Operation *to)
        {
            if (from->getBlock() == to->getBlock() && from->isBeforeInBlock(to))
            {
                return true;
            }

            llvm::SetVector<mlir::Block *> reached;
            reached.insert(from->getBlock()->succ_begin(), from->getBlock()->succ_end());
            for (size_t index = 0; index < reached.size(); ++index)
            {
                auto *block = reached[index];
                if (block == to->getBlock())
                {
                    return true;
                }

                reached.insert(block->succ_begin(), block->succ_end());
            }

            return false;
        }

        // A field, of a class (an inherited one is in its base class's part of the object), an object type or an interface: the
        // object, what declares the field, and which one it is there
        struct Field
        {
            mlir::Value object;
            mlir::Type owner;
            int64_t position = -1;

            explicit operator bool() const
            {
                return static_cast<bool>(object);
            }
        };

        static Field fieldOf(mlir::Value ref)
        {
            if (auto interfaceRefOp = ref.getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
                interfaceRefOp && mlir::isa<mlir_ts::RefType>(ref.getType()))
            {
                return {interfaceRefOp.getInterfaceVal(), interfaceRefOp.getInterfaceVal().getType(), interfaceRefOp.getIndex()};
            }

            auto propertyRefOp = ref.getDefiningOp<mlir_ts::PropertyRefOp>();
            if (!propertyRefOp)
            {
                return {};
            }

            auto object = propertyRefOp.getObjectRef();
            if (mlir::isa<mlir_ts::ObjectType>(object.getType()))
            {
                return {object, object.getType(), propertyRefOp.getPosition()};
            }

            auto storage = fieldOwnerStorage(propertyRefOp);
            while (auto partOp = object.getDefiningOp<mlir_ts::PropertyRefOp>())
            {
                auto partType = mlir::dyn_cast<mlir_ts::RefType>(object.getType());
                if (!partType || !mlir::isa<mlir_ts::ClassStorageType>(partType.getElementType()))
                {
                    return {};
                }

                object = partOp.getObjectRef();
            }

            return storage && mlir::isa<mlir_ts::ClassType>(object.getType()) ? Field{object, storage, propertyRefOp.getPosition()} : Field();
        }

        static bool isSameField(mlir::Value ref, mlir::Value other)
        {
            auto field = fieldOf(ref);
            auto otherField = fieldOf(other);
            return field && otherField && field.position == otherField.position && field.owner == otherField.owner &&
                   ref.getType() == other.getType() && sameObject(rootOf(field.object), rootOf(otherField.object));
        }

        // may the two be the same field of one object?
        static bool mayBeSameField(mlir::Value ref, mlir::Value other)
        {
            auto field = fieldOf(ref);
            auto otherField = fieldOf(other);
            if (!field || !otherField)
            {
                return true;
            }

            return ref.getType() == other.getType() &&
                   (field.owner != otherField.owner
                        ? !mlir::isa<mlir_ts::ClassStorageType>(field.owner) || !mlir::isa<mlir_ts::ClassStorageType>(otherField.owner)
                        : field.position == otherField.position);
        }

        // the owning local the read starts, if it has one (a `const` may be the value itself)
        static mlir_ts::VariableOp localOf(mlir_ts::LoadOp loadOp)
        {
            mlir_ts::VariableOp local;
            forEachUse(loadOp.getResult(), [&](mlir::Operation *user, mlir::Value used) {
                auto varOp = mlir::dyn_cast<mlir_ts::VariableOp>(user);
                if (varOp && varOp.getInitializer() == used && isOwningVariable(varOp))
                {
                    local = varOp;
                }
            });
            return local;
        }

        // the count the reader took of the object: the read's own retain, or its local's
        static mlir::Operation *countOf(mlir_ts::LoadOp loadOp, mlir_ts::VariableOp local)
        {
            auto next = [](mlir::Operation *op) {
                do
                {
                    op = op->getNextNode();
                } while (mlir::isa_and_nonnull<mlir_ts::DebugVariableOp>(op) || (op && isView(op)));

                return op;
            };
            auto *op = next(loadOp);
            if (!local)
            {
                auto retainOp = mlir::dyn_cast_or_null<mlir_ts::RetainOp>(op);
                return retainOp && rootOf(retainOp->getOperand(0)) == loadOp.getResult() ? op : nullptr;
            }

            op = op == local.getOperation() ? next(op) : nullptr;
            auto retainSlotOp = mlir::dyn_cast_or_null<mlir_ts::RetainSlotOp>(op);
            return retainSlotOp && retainSlotOp->getOperand(0) == local.getResult() ? op : nullptr;
        }

        // A `const` that is the value itself, read out of the field and counted by nothing: it borrows it
        static bool isBorrowingConst(mlir_ts::LoadOp loadOp)
        {
            // (named as it is, or as the view of it the declaration made: `const h = this.h!`)
            auto named = loadOp->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) || llvm::any_of(loadOp->getUsers(), [](mlir::Operation *user) {
                             return isView(user) && user->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME);
                         });
            auto released = false;
            forEachUse(loadOp.getResult(), [&](mlir::Operation *user, mlir::Value) { released |= mlir::isa<mlir_ts::ReleaseOp>(user); });
            return named && !released && !localOf(loadOp) && !countOf(loadOp, {});
        }

        // The count a returned value got for the caller, right before `result`, which gives it: of the const's own value, the
        // const's count is handed over instead
        static mlir::Operation *countForCaller(mlir_ts::LoadOp loadOp, mlir::Operation *result)
        {
            auto *op = result->getPrevNode();
            while (op && mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp>(op))
            {
                op = op->getPrevNode();
            }

            auto retainOp = mlir::dyn_cast_or_null<mlir_ts::RetainOp>(op);
            return retainOp && rootOf(retainOp->getOperand(0)) == loadOp.getResult() ? op : nullptr;
        }

        static bool givesTheConst(mlir_ts::LoadOp loadOp, mlir::Operation *result)
        {
            return rootOf(result->getOperand(0)) == loadOp.getResult();
        }

        // Where the function gives its result, on every way out from the read: a store into the slot it returns, or the
        // return itself, or the throw that leaves it. The const taken is released there, as one that holds a call's result is,
        // or handed over. False where a way out has none.
        static bool resultsAfter(mlir_ts::LoadOp loadOp, llvm::SetVector<mlir::Operation *> &results)
        {
            auto isResult = [](mlir::Operation *op) {
                if (mlir::isa<mlir_ts::ThrowCallOp>(op))
                {
                    return true;
                }

                auto returnOp = mlir::dyn_cast<mlir_ts::ReturnInternalOp>(op);
                return returnOp ? returnOp->getNumOperands() > 0 : isResultUse(op);
            };
            mlir::DominanceInfo dominance(loadOp->getParentOfType<mlir_ts::FuncOp>());
            llvm::SmallPtrSet<mlir::Block *, 16> seen;
            llvm::SmallVector<mlir::Operation *> work{loadOp->getNextNode()};
            while (!work.empty())
            {
                auto *op = work.pop_back_val();
                while (op && !isResult(op) && !op->hasTrait<mlir::OpTrait::IsTerminator>())
                {
                    op = op->getNextNode();
                }

                if (!op || (!isResult(op) && op->getNumSuccessors() == 0))
                {
                    return false;
                }

                if (isResult(op))
                {
                    if (!dominance.properlyDominates(loadOp.getOperation(), op) ||
                        givesTheConst(loadOp, op) != static_cast<bool>(countForCaller(loadOp, op)))
                    {
                        return false;
                    }

                    results.insert(op);
                    continue;
                }

                for (auto *successor : op->getSuccessors())
                {
                    // (read again in a loop: each round's value would need its own release)
                    if (successor == loadOp->getBlock())
                    {
                        return false;
                    }

                    if (seen.insert(successor).second)
                    {
                        work.push_back(&successor->front());
                    }
                }
            }

            return true;
        }

        // An operation that reads no field of an object but by a load or a call of its own
        static bool isPlain(mlir::Operation *op)
        {
            if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(op))
            {
                auto in = castOp.getIn().getType();
                return isView(op) || holdsNoBlock(op->getResult(0)) || holdsNoBlock(castOp.getIn()) || !ownsHeap(op->getLoc(), in) ||
                       mlir::isa<mlir_ts::BooleanType>(castOp.getType()) || isCopyableString(in) ||
                       castOp.getIn().getDefiningOp<mlir_ts::ConstantOp>();
            }

            return mlir::isa<mlir_ts::LoadOp, mlir_ts::StoreOp, mlir_ts::PropertyRefOp, mlir_ts::InterfaceSymbolRefOp, mlir_ts::ElementRefOp,
                             mlir_ts::ConstantOp, mlir_ts::NullOp, mlir_ts::UndefOp, mlir_ts::OptionalUndefOp, mlir_ts::DefaultOp,
                             mlir_ts::VariableOp, mlir_ts::ParamOp, mlir_ts::NewOp, mlir_ts::CreateArrayOp, mlir_ts::NewArrayOp,
                             mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp,
                             mlir_ts::ArithmeticUnaryOp, mlir_ts::ArithmeticBinaryOp, mlir_ts::LogicalBinaryOp, mlir_ts::DialectCastOp,
                             mlir_ts::AddressOfOp, mlir_ts::LengthOfOp, mlir_ts::DebugVariableOp, mlir_ts::StringConcatOp,
                             mlir_ts::HasValueOp, mlir_ts::ValueOp,
                             mlir_ts::CreateUnionInstanceOp, mlir_ts::OptionalValueOp, mlir_ts::ReleaseContentsOp,
                             mlir::cf::BranchOp, mlir::cf::CondBranchOp, mlir_ts::ReturnInternalOp>(op);
        }

        // Does the function a call names, or one it calls, do anything but plain operations, or read such a field?
        bool mayReadField(mlir::Operation *callOp, mlir::Value place, int depth)
        {
            auto symbolCallOp = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(callOp);
            auto funcOp = symbolCallOp ? mlir::SymbolTable::lookupNearestSymbolFrom<mlir_ts::FuncOp>(callOp, symbolCallOp.getCalleeAttr())
                                       : mlir_ts::FuncOp();
            if (!funcOp || funcOp.isDeclaration() || depth > 4)
            {
                return true;
            }

            auto result = funcOp->walk([&](mlir::Operation *op) {
                if (op == funcOp.getOperation())
                {
                    return mlir::WalkResult::advance();
                }

                auto reads = isCall(op) ? mayReadField(op, place, depth + 1) : !isPlain(op) || touches(op, place);
                return reads ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
            });
            return result.wasInterrupted();
        }

        // Does `op` read or write what may be the field?
        static bool touches(mlir::Operation *op, mlir::Value place)
        {
            auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(op);
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
            auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op);
            auto ref = loadOp          ? loadOp.getReference()
                       : storeOp       ? storeOp.getReference()
                       : releaseSlotOp ? releaseSlotOp.getSlot()
                                       : mlir::Value();
            if (!ref)
            {
                return false;
            }

            // (the whole of an object read at once is a load of its storage, through a cast that is not plain)
            return fieldOf(ref) && mayBeSameField(ref, place);
        }

        bool takenAndReturned(mlir_ts::LoadOp loadOp)
        {
            auto place = loadOp.getReference();
            if (loadOp->hasAttr(OWN_FRESH_RESULT_ATTR_NAME) || !fieldOf(place) || !holdsBlockOrNull(loadOp.getType()) ||
                isHandle(loadOp.getResult()) || !loadOp->getParentOfType<mlir_ts::FuncOp>())
            {
                return false;
            }

            auto local = localOf(loadOp);
            llvm::SetVector<mlir::Operation *> results;
            if ((local && local.getCaptured().value_or(false)) || !reachesResult(loadOp.getResult()) ||
                (!countOf(loadOp, local) && !(isBorrowingConst(loadOp) && resultsAfter(loadOp, results))))
            {
                return false;
            }

            auto assigned = local && llvm::any_of(local->getUsers(), [&](mlir::Operation *user) {
                                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                                return storeOp && storeOp.getReference() == local.getResult();
                            });
            // the object read, or what the local holds: the same while nothing assigns it
            auto isTheObject = [&](mlir::Value value) {
                auto root = rootOf(value);
                auto ofLocal = root.getDefiningOp<mlir_ts::LoadOp>();
                return root == loadOp.getResult() || (local && !assigned && ofLocal && ofLocal.getReference() == local.getResult());
            };

            auto refilled = false;
            llvm::SmallPtrSet<mlir::Block *, 16> seen;
            llvm::SmallVector<mlir::Operation *> work{loadOp->getNextNode()};
            while (!work.empty())
            {
                auto wayEnds = false;
                auto *op = work.pop_back_val();
                for (; op && !op->hasTrait<mlir::OpTrait::IsTerminator>(); op = op->getNextNode())
                {
                    // the refill: the release of what the field holds, right before the store
                    if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op);
                        releaseSlotOp && isSameField(releaseSlotOp.getSlot(), place))
                    {
                        auto storeOp = mlir::dyn_cast_or_null<mlir_ts::StoreOp>(op->getNextNode());
                        if (!storeOp || storeOp.getReference() != releaseSlotOp.getSlot())
                        {
                            return false;
                        }

                        refilled = wayEnds = true;
                        break;
                    }

                    if (isCall(op))
                    {
                        if (mayReadField(op, place, 0))
                        {
                            return false;
                        }

                        continue;
                    }

                    // (a field of the object taken: `this.h = h.next`)
                    auto innerLoad = mlir::dyn_cast<mlir_ts::LoadOp>(op);
                    auto innerField = innerLoad ? fieldOf(innerLoad.getReference()) : Field();
                    if (!isPlain(op) || (touches(op, place) && !(innerField && isTheObject(innerField.object))))
                    {
                        return false;
                    }
                }

                if (wayEnds)
                {
                    continue;
                }

                if (!mlir::isa_and_nonnull<mlir::cf::BranchOp, mlir::cf::CondBranchOp>(op))
                {
                    return false;
                }

                auto condBrOp = mlir::dyn_cast<mlir::cf::CondBranchOp>(op);
                for (unsigned index = 0; index < op->getNumSuccessors(); index++)
                {
                    // the way taken where the object is null: the field was null, and is
                    if (condBrOp && condBrOp.getTrueDest() != condBrOp.getFalseDest())
                    {
                        mlir::Value condition = condBrOp.getCondition();
                        while (auto castOp = condition.getDefiningOp<mlir_ts::DialectCastOp>())
                        {
                            condition = castOp.getIn();
                        }

                        auto empty = testedEmpty(condition, index == 0);
                        if (empty && isTheObject(empty))
                        {
                            continue;
                        }
                    }

                    auto *successor = op->getSuccessor(index);
                    if (seen.insert(successor).second)
                    {
                        work.push_back(&successor->front());
                    }
                }
            }

            return refilled;
        }

        // A const read out of a field and returned, where the function gives such a field another value between the two
        bool keptAndReturned(mlir_ts::LoadOp loadOp)
        {
            auto place = loadOp.getReference();
            llvm::SetVector<mlir::Operation *> results;
            if (loadOp->hasAttr(OWN_FRESH_RESULT_ATTR_NAME) || !fieldOf(place) || !holdsObjectOrNull(loadOp.getType()) ||
                isHandle(loadOp.getResult()) || !isBorrowingConst(loadOp) || !reachesResult(loadOp.getResult()) ||
                !resultsAfter(loadOp, results))
            {
                return false;
            }

            auto result = loadOp->getParentOfType<mlir_ts::FuncOp>()->walk([&](mlir_ts::ReleaseSlotOp releaseSlotOp) {
                auto refills = fieldOf(releaseSlotOp.getSlot()) && mayBeSameField(releaseSlotOp.getSlot(), place) &&
                               isReachable(loadOp, releaseSlotOp) && llvm::any_of(results, [&](mlir::Operation *each) {
                                   return givesTheConst(loadOp, each) && isReachable(releaseSlotOp, each);
                               });
                return refills ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
            });
            return result.wasInterrupted();
        }

        // An object read out of a field only to be returned (`return this.h`, a const of it): the count it got for the caller
        static mlir::Operation *countOfOtherResult(mlir_ts::LoadOp loadOp)
        {
            if (loadOp->hasAttr(OWN_FRESH_RESULT_ATTR_NAME) || !fieldOf(loadOp.getReference()) ||
                !holdsObjectOrNull(loadOp.getType()) || isHandle(loadOp.getResult()) || localOf(loadOp))
            {
                return nullptr;
            }

            mlir::Operation *count = nullptr;
            for (auto *user : loadOp->getUsers())
            {
                if (mlir::isa<mlir_ts::ReleaseOp>(user))
                {
                    return nullptr;
                }

                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if (storeOp && storeOp.getValue() == loadOp.getResult() && reachesResult(loadOp.getResult()))
                {
                    if (count)
                    {
                        return nullptr;
                    }

                    count = countForCaller(loadOp, storeOp);
                }
            }

            return count;
        }

        void warnCounted(mlir_ts::LoadOp loadOp, llvm::StringRef why)
        {
            auto diag = mlir::emitWarning(loadOp->getLoc())
                        << TSLANG_CODE(20835) << "-mm=own counts this object here; a cycle through it is never freed";
            diag.attachNote(loadOp->getLoc()) << "the object " << why;
        }

        void share(mlir_ts::LoadOp loadOp)
        {
            handOver(loadOp);
            takeOutOfField(loadOp, /*keeps=*/true);
            warnCounted(loadOp, "is returned, and the field it was read from may be given another value before that, or keep it");
        }

        // The local, or the const, is the object's owner: it is released where the function ends, or given to the caller
        void handOver(mlir_ts::LoadOp loadOp)
        {
            llvm::SetVector<mlir::Operation *> results;
            if (auto *count = countOf(loadOp, localOf(loadOp)))
            {
                count->erase();
            }
            else if (resultsAfter(loadOp, results))
            {
                for (auto *result : results)
                {
                    if (auto *count = countForCaller(loadOp, result))
                    {
                        count->erase();
                    }
                    else
                    {
                        mlir::OpBuilder(result).create<mlir_ts::ReleaseOp>(loadOp->getLoc(), loadOp.getResult());
                    }
                }
            }

            loadOp->setAttr(OWN_FRESH_RESULT_ATTR_NAME, mlir::UnitAttr::get(module.getContext()));
        }

        void take(mlir_ts::LoadOp loadOp)
        {
            handOver(loadOp);
            takeOutOfField(loadOp, /*keeps=*/false);
        }

        // The field is emptied right after the read, or it keeps the object, which gets an owner more
        void takeOutOfField(mlir_ts::LoadOp loadOp, bool keeps)
        {
            mlir::OpBuilder builder(module.getContext());
            builder.setInsertionPointAfter(loadOp);
            mlir::Value object = fieldOf(loadOp.getReference()).object;
            if (mlir::isa<mlir_ts::InterfaceType>(object.getType()))
            {
                object = builder.create<mlir_ts::ExtractInterfaceThisOp>(loadOp->getLoc(), mlir_ts::OpaqueType::get(module.getContext()), object)
                             .getResult();
            }

            auto takeOp = builder.create<mlir_ts::TakeOutOfFieldOp>(loadOp->getLoc(), object, loadOp.getReference());
            if (auto interfaceRefOp = loadOp.getReference().getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
                interfaceRefOp && interfaceRefOp.getOptional().value_or(false))
            {
                takeOp->setAttr(OWN_FIELD_MAY_BE_MISSING_ATTR_NAME, builder.getUnitAttr());
            }

            if (keeps)
            {
                takeOp->setAttr(OWN_FIELD_KEEPS_VALUE_ATTR_NAME, builder.getUnitAttr());
            }
        }
    };

    void takeReturnedFields(mlir::ModuleOp module)
    {
        ReturnedFieldTakes(module).run();
    }

} // namespace own_signature
