// OwnershipSignaturePass (see OwnershipSignaturePass.h): globals - what an initializer moves in,
// immortal globals (spec 25), globals given a borrow, calls in a global's initializer, the globals a
// call may assign.

#include "OwnershipSignaturePass.h"

#define DEBUG_TYPE "own"

namespace own_signature
{

    // A function value's box (a bound or hybrid function) that a global's initializer gives only to
    // calls - as an argument, or as a field of a record literal that is only an argument - and gives
    // back once, after them: a temporary the initializer makes and drops itself, as a function body
    // does (moveIntoGlobals, TSLANG 190)
    static bool isGivenOnlyToCalls(mlir::Value root)
    {
        if (!mlir::isa<mlir_ts::BoundFunctionType, mlir_ts::HybridFunctionType>(root.getType()))
        {
            return false;
        }

        llvm::SmallVector<mlir::Operation *> calls;
        mlir::Operation *release = nullptr;
        auto onlyCalls = true;
        auto takesAsArgument = [](mlir::Operation *user, mlir::Value used) {
            return isCall(user) && llvm::is_contained(callArgs(user), used);
        };
        forEachUse(root, [&](mlir::Operation *user, mlir::Value used) {
            if (mlir::isa<mlir_ts::RetainOp>(user))
            {
                return;
            }

            if (mlir::isa<mlir_ts::ReleaseOp>(user))
            {
                release = user;
                return;
            }

            if (takesAsArgument(user, used))
            {
                calls.push_back(user);
                return;
            }

            // a record literal made for the call, which only the call reads
            if (auto tupleOp = mlir::dyn_cast<mlir_ts::CreateTupleOp>(user); tupleOp && !tupleOp->use_empty())
            {
                for (auto &tupleUse : tupleOp->getUses())
                {
                    // ...or put in a block on the stack for it (object-literal references: a conversion's copy, which
                    // borrows what it holds - MLIRGenImpl::cast), seen as its object only by the call
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(tupleUse.getOwner());
                    auto stackBox = storeOp && storeOp.getValue() == tupleUse.get()
                                        ? storeOp.getReference().getDefiningOp<mlir_ts::NewOp>()
                                        : mlir_ts::NewOp();
                    if (stackBox && stackBox.getStackAlloc().value_or(false))
                    {
                        for (auto *boxUser : stackBox->getUsers())
                        {
                            if (boxUser == storeOp.getOperation())
                            {
                                continue;
                            }

                            auto viewOp = mlir::dyn_cast<mlir_ts::CastOp>(boxUser);
                            if (!viewOp || !llvm::all_of(viewOp->getUses(), [&](mlir::OpOperand &viewUse) {
                                    return takesAsArgument(viewUse.getOwner(), viewUse.get());
                                }))
                            {
                                onlyCalls = false;
                                return;
                            }

                            for (auto *call : viewOp->getUsers())
                            {
                                calls.push_back(call);
                            }
                        }

                        continue;
                    }

                    if (!takesAsArgument(tupleUse.getOwner(), tupleUse.get()))
                    {
                        onlyCalls = false;
                        return;
                    }

                    calls.push_back(tupleUse.getOwner());
                }

                return;
            }

            onlyCalls = false;
        });

        return onlyCalls && release && !calls.empty() && llvm::all_of(calls, [&](mlir::Operation *call) {
                   return call->getBlock() == release->getBlock() && call->isBeforeInBlock(release);
               });
    }

    bool OwnershipSignaturePass::movesIntoResult(mlir::Value value)
    {
        return llvm::all_of(value.getUses(), [](mlir::OpOperand &use) {
            auto *user = use.getOwner();
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::GlobalResultOp>(user))
            {
                return true;
            }

            // given to `new Shared(x)`: it moves into the handle's block, which owns it from then on
            // whatever becomes of the handle - rc counts the handle (spec 23.2, 26)
            if (auto sharedNewOp = mlir::dyn_cast<mlir_ts::SharedNewOp>(user))
            {
                return sharedNewOp.getValue() == use.get();
            }

            if ((isView(user) && use.getOperandNumber() == 0) || mlir::isa<mlir_ts::CreateArrayOp>(user))
            {
                return movesIntoResult(user->getResult(0));
            }

            // `any` seen as `unknown` is the same box (the cast lowers to nothing): `let u: unknown = 7.5`
            if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(user);
                castOp && mlir::isa<mlir_ts::AnyType, mlir_ts::UnknownType>(castOp.getIn().getType()) &&
                mlir::isa<mlir_ts::UnknownType>(castOp.getType()))
            {
                return movesIntoResult(castOp.getResult());
            }

            // copied into a block `ts.New` made, which itself moves in: an object literal's box
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && use.getOperandNumber() == 0)
            {
                auto block = storeOp.getReference();
                return block.getDefiningOp<mlir_ts::NewOp>() &&
                       llvm::all_of(block.getUses(), [&](mlir::OpOperand &blockUse) {
                           return blockUse.getOwner() == storeOp.getOperation() ||
                                  (isView(blockUse.getOwner()) && movesIntoResult(blockUse.getOwner()->getResult(0)));
                       });
            }

            return false;
        });
    }

    bool OwnershipSignaturePass::holdsOnlyConstants(mlir::Value value)
    {
        auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
        auto varOp = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!varOp || !varOp.getInitializer() || !varOp.getInitializer().getDefiningOp<mlir_ts::ConstantOp>())
        {
            return false;
        }

        return llvm::all_of(varOp->getUsers(), [](mlir::Operation *user) {
            if (mlir::isa<mlir_ts::LoadOp>(user))
            {
                return true;
            }

            auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            return propertyRefOp && llvm::all_of(propertyRefOp->getUsers(), [&](mlir::Operation *fieldUser) {
                       auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(fieldUser);
                       return mlir::isa<mlir_ts::LoadOp>(fieldUser) ||
                              (storeOp && storeOp.getReference() == propertyRefOp.getResult() &&
                               holdsNoBlock(storeOp.getValue()));
                   });
        });
    }

    bool OwnershipSignaturePass::mayRunAgain(mlir::Operation *op)
    {
        for (auto *at = op; at && !mlir::isa<mlir_ts::FuncOp>(at); at = at->getParentOp())
        {
            if (mlir::isa<mlir::LoopLikeOpInterface>(at))
            {
                return true;
            }

            auto *block = at->getBlock();
            if (!block)
            {
                return true; // not in a function: nothing is known of how often it runs
            }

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
        }

        return false;
    }

    void OwnershipSignaturePass::findImmortalGlobals(mlir::ModuleOp module)
    {
        // the static constructors, which run once before the program
        llvm::StringSet<> constructors;
        module.walk([&](mlir_ts::GlobalConstructorOp constructorOp) { constructors.insert(constructorOp.getGlobalName()); });

        // a static's address taken out of a class's vtable (`k.w = x`, `k: typeof K`) and written
        // through: it may be any class's static the vtable slot holds, so no static is immortal.
        // MLIRGen makes a `ts.ThisVirtualSymbolRef` only for a method (a bound function, never a
        // `!ts.ref`), so no program reaches this through one today; it is listed for an IR that would.
        auto vtableWritten = false;
        module.walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::VirtualSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(op) &&
                mlir::isa<mlir_ts::RefType>(op->getResult(0).getType()) &&
                !llvm::all_of(op->getUsers(), [](mlir::Operation *user) { return mlir::isa<mlir_ts::LoadOp>(user); }))
            {
                vtableWritten = true;
            }
        });

        auto uses = mlir::SymbolTable::getSymbolUses(&module.getBodyRegion());
        if (!uses)
        {
            return; // an op this pass cannot read symbols through: nothing is known never written
        }

        llvm::StringMap<llvm::SmallVector<mlir::Operation *>> usesOf;
        for (auto &use : *uses)
        {
            usesOf[use.getSymbolRef().getRootReference().getValue()].push_back(use.getUser());
        }

        // a function run once: a static constructor, the program's `main` that nothing calls (a script's top level), or one that
        // is called at one place, once, by such a function - a class's static constructor called by the file's code, after
        // what is written before the class (#2301)
        std::function<bool(mlir_ts::FuncOp)> isRunOnce = [&](mlir_ts::FuncOp funcOp) {
            if (!funcOp)
            {
                return false;
            }

            auto users = usesOf.lookup(funcOp.getSymName());
            if (constructors.contains(funcOp.getSymName()) || (funcOp.getSymName() == MAIN_ENTRY_NAME && users.empty()))
            {
                return true;
            }

            // (a call names it itself, or by a reference to it that only the call reads)
            auto *callOp = users.size() == 1 ? users.front() : nullptr;
            auto calls = false;
            if (auto symbolRefOp = mlir::dyn_cast_or_null<mlir_ts::SymbolRefOp>(callOp))
            {
                callOp = symbolRefOp->hasOneUse() ? *symbolRefOp->getUsers().begin() : nullptr;
                auto indirectOp = mlir::dyn_cast_or_null<mlir_ts::CallIndirectOp>(callOp);
                calls = indirectOp && indirectOp.getCallee() == symbolRefOp.getResult();
            }
            else if (auto callee = callOp ? directCallee(callOp) : mlir::FlatSymbolRefAttr())
            {
                calls = callee.getValue() == funcOp.getSymName();
            }

            auto caller = calls ? callOp->getParentOfType<mlir_ts::FuncOp>() : mlir_ts::FuncOp();
            return caller && caller != funcOp && !mayRunAgain(callOp) && isRunOnce(caller);
        };

        // each candidate with the value its initializer gives it, and the store that does, if any
        llvm::MapVector<mlir_ts::GlobalOp, std::pair<mlir::Value, mlir_ts::StoreOp>> candidates;
        auto mth = typeHelper(&getContext());
        module.walk([&](mlir_ts::GlobalOp globalOp) {
            // a class's object, or an array (TSLANG 61: `const CUBE_VERTICES = [...]`, read into
            // `[CUBE_VERTICES, PLANE_VERTICES]`): one block the global keeps, whose elements stay the
            // array's, freed as any place's old value is when overwritten
            // (or an object, object-literal references: `const bird1: BirdType = { wings: 2 }`, one block as a class's is)
            auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(globalOp.getType());
            auto isObject = objectType && mlir::isa<mlir_ts::TupleType>(objectType.getStorageType());
            if (!(mlir::isa<mlir_ts::ClassType, mlir_ts::ArrayType>(globalOp.getType()) || isObject) ||
                !mth.ownsHeapMemory(globalOp.getLoc(), globalOp.getType()) ||
                globalOp->hasAttr("export") || globalOp->hasAttr("import") || globalOp->hasAttr(DLL_EXPORT) ||
                globalOp->hasAttr(DLL_IMPORT) || !globalOp.getInitializerRegion().hasOneBlock())
            {
                return;
            }

            auto resultOp = mlir::dyn_cast<mlir_ts::GlobalResultOp>(globalOp.getInitializerBlock()->getTerminator());
            if (!resultOp || resultOp->getNumOperands() != 1)
            {
                return;
            }

            mlir_ts::StoreOp initStore;
            for (auto *user : usesOf.lookup(globalOp.getSymName()))
            {
                // its vtable's entry, which only a `ts.VirtualSymbolRef` reads (vtableWritten)
                if (mlir::isa<mlir_ts::SymbolRefOp>(user) && user->getParentOfType<mlir_ts::GlobalOp>())
                {
                    if (vtableWritten)
                    {
                        return;
                    }

                    continue;
                }

                if (mlir::isa<mlir_ts::VirtualSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(user))
                {
                    continue; // only loaded, or vtableWritten
                }

                auto addressOfOp = mlir::dyn_cast<mlir_ts::AddressOfOp>(user);
                if (!addressOfOp)
                {
                    return;
                }

                auto released = false;
                auto stored = false;
                for (auto *addressUser : addressOfOp->getUsers())
                {
                    // (and what --di says of it for the debugger, which reads nothing: `for (const it of G)` names
                    // the array it walks - with it, `G` was not immortal in a debug build, and `b.set(G)` refused)
                    if (mlir::isa<mlir_ts::LoadOp, mlir_ts::DebugVariableOp>(addressUser))
                    {
                        continue;
                    }

                    // the old value, the default, given up before the store
                    if (mlir::isa<mlir_ts::ReleaseSlotOp>(addressUser))
                    {
                        released = true;
                        continue;
                    }

                    // the one store, in a function run once
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(addressUser);
                    auto funcOp = storeOp ? storeOp->getParentOfType<mlir_ts::FuncOp>() : mlir_ts::FuncOp();
                    auto runsOnce = isRunOnce(funcOp);
                    if (initStore || !storeOp || storeOp.getReference() != addressOfOp.getResult() ||
                        storeOp.getValue() == addressOfOp.getResult() || !runsOnce || mayRunAgain(storeOp))
                    {
                        return;
                    }

                    initStore = storeOp;
                    stored = true;
                }

                if (released && !stored)
                {
                    return;
                }
            }

            // a static's region yields only its default, which the store replaces
            if (initStore && !regionYieldsDefault(globalOp))
            {
                return;
            }

            candidates[globalOp] = {initStore ? initStore.getValue() : resultOp->getOperand(0), initStore};
        });

        // given a fresh object, nothing, or another immortal global's value: in module order, until
        // no more are found
        llvm::StringSet<> immortal;
        auto madeHere = [&](mlir::Value value) {
            auto root = rootOf(value);
            // a class's `..new` (a regular expression literal is `RegExp..new`) makes the object as
            // `ts.New` does: a library's is a declaration, which runOnOperation marks fresh only after
            // this runs
            auto *def = root.getDefiningOp();
            auto callee = def ? directCallee(def) : mlir::FlatSymbolRefAttr();
            auto constructs = callee && callee.getValue().ends_with("." NEW_METHOD_NAME);
            if (!def || (isCall(def) ? !constructs : !isFresh(root)))
            {
                return false;
            }

            // and not given back before the global takes it
            auto released = false;
            forEachUse(root, [&](mlir::Operation *user, mlir::Value) { released = released || mlir::isa<mlir_ts::ReleaseOp>(user); });
            return !released;
        };
        // isImmortalGlobalRead, of the globals found so far: none is marked yet
        auto readsImmortal = [&](mlir::Value value) {
            auto addressOfOp = globalReadOf(value);
            return addressOfOp && immortal.contains(addressOfOp.getGlobalName());
        };

        for (auto found = true; found;)
        {
            found = false;
            for (auto &[globalOp, init] : candidates)
            {
                auto value = init.first;
                if (!immortal.contains(globalOp.getSymName()) && (madeHere(value) || holdsNoBlock(value) || readsImmortal(value)))
                {
                    immortal.insert(globalOp.getSymName());
                    found = true;
                }
            }
        }

        auto unit = mlir::UnitAttr::get(&getContext());
        for (auto &[globalOp, init] : candidates)
        {
            if (!immortal.contains(globalOp.getSymName()))
            {
                continue;
            }

            globalOp->setAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME, unit);
            if (init.second)
            {
                init.second->setAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME, unit);
            }

            for (auto *user : usesOf.lookup(globalOp.getSymName()))
            {
                if (mlir::isa<mlir_ts::AddressOfOp>(user))
                {
                    user->setAttr(OWN_IMMORTAL_GLOBAL_ATTR_NAME, unit);
                }
            }
        }
    }

    void OwnershipSignaturePass::moveIntoGlobals(mlir::ModuleOp module)
    {
        module.walk([&](mlir_ts::GlobalOp globalOp) {
            llvm::SmallVector<mlir_ts::RetainOp> retains;
            globalOp.walk([&](mlir_ts::RetainOp retainOp) { retains.push_back(retainOp); });
            for (auto retainOp : retains)
            {
                // a handle's retain is rc's: the global's count, which own leaves in place (spec 23.2)
                if (touchesHandle(retainOp))
                {
                    continue;
                }

                auto value = retainOp.getReference();

                // an immortal global's value (spec 25): owned by no one, held by any number
                if (isImmortalGlobalRead(value))
                {
                    retainOp.erase();
                    continue;
                }

                // data nothing owns - null on the way of `c ? mk() : null` that does not make one,
                // wherever it goes - takes nothing
                if (isConstantData(value) && !mlir::isa<mlir::BlockArgument>(value))
                {
                    retainOp.erase();
                    continue;
                }

                // nothing in the region gives the block back, or takes a second reference to it:
                // the global is its one owner
                auto released = false;
                auto releasedOnce = 0;
                auto retained = 0;
                // read only by a concatenation, which copies what it reads into a string of its own, or
                // given to a call as an argument: ownGlobalInitializerCalls, run after the facts, moves it
                // into a callee that keeps it (the release goes), and refuses a callee whose result
                // borrows it
                auto onlyConcatenated = true;
                forEachUse(rootOf(value), [&](mlir::Operation *user, mlir::Value used) {
                    released = released || mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp>(user);
                    releasedOnce += mlir::isa<mlir_ts::ReleaseOp>(user);
                    retained += mlir::isa<mlir_ts::RetainOp>(user);
                    onlyConcatenated = onlyConcatenated &&
                                       (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::ArithmeticBinaryOp, mlir_ts::StringConcatOp>(user) ||
                                        (isCall(user) && llvm::is_contained(callArgs(user), used)));
                });

                if (retained == 1 && !released && (isFresh(value) || holdsOnlyConstants(value) || isConstantData(value)) && movesIntoResult(value))
                {
                    retainOp.erase();
                    continue;
                }

                // a temporary the initializer makes, reads and gives back itself (TSLANG 85: the inner
                // sum of `"a" + "b" + "c"`): rc's retain is the reference the value arrives with, which
                // the release then gives back, as in a function body
                if (retained == 1 && releasedOnce == 1 && onlyConcatenated && isFresh(value) &&
                    mlir::isa<mlir_ts::StringType>(value.getType()))
                {
                    retainOp.erase();
                    continue;
                }

                // ...and so is the box of an adapted function value (functionValueAdapter, TSLANG 190:
                // `const kept = call({ x: (n: number) => n + 1 }, 4)`), given to calls only - as an
                // argument, or as a field of a record literal that is only an argument - and given back
                // after them. ownGlobalInitializerCalls moves it into a callee that keeps it and refuses
                // a callee whose result borrows it, as for any other argument
                if (retained == 1 && releasedOnce == 1 && isFresh(value) && isGivenOnlyToCalls(rootOf(value)))
                {
                    retainOp.erase();
                    continue;
                }

                // ...or moved into an array literal that owns what it holds (a call's rest array,
                // ownNewArrayArguments): the literal is its one owner, and gives it back with itself
                auto movedIntoOwnedLiteral = true;
                auto literals = 0;
                forEachUse(rootOf(value), [&](mlir::Operation *user, mlir::Value) {
                    if (mlir::isa<mlir_ts::RetainOp>(user))
                    {
                        return;
                    }

                    auto takenByLiteral = mlir::isa<mlir_ts::CreateArrayOp>(user) && user->hasAttr(OWNED_RESULT_ATTR_NAME);
                    literals += takenByLiteral;
                    movedIntoOwnedLiteral = movedIntoOwnedLiteral && takenByLiteral;
                });
                if (retained == 1 && !released && literals == 1 && movedIntoOwnedLiteral && isFresh(value))
                {
                    retainOp.erase();
                    continue;
                }

                retainOp.emitError() << TSLANG_CODE(20837) << "the initializer of global '"
                    << globalOp.getSymName() << "' takes a second reference; -mm=own cannot prove a move or a borrow here yet";
                signalPassFailure();
            }
        });
    }

    void OwnershipSignaturePass::rejectBorrowedGlobalInitializers(mlir::ModuleOp module)
    {
        module.walk([&](mlir_ts::GlobalOp globalOp) {
            // the region's result, wherever its block is: an interface made of a class object picks its vtable in a
            // branch on null, so the GlobalResult is in the last of several blocks - looked for in the first only,
            // `let a: I = h.v` was never asked and made the global a second owner of h.v (a use after free once
            // either side was assigned again)
            mlir_ts::GlobalResultOp resultOp;
            globalOp.getInitializerRegion().walk([&](mlir_ts::GlobalResultOp found) { resultOp = found; });
            if (!resultOp || resultOp->getNumOperands() != 1)
            {
                return;
            }

            auto value = resultOp->getOperand(0);
            while (value.getDefiningOp() && isView(value.getDefiningOp()))
            {
                value = value.getDefiningOp()->getOperand(0);
            }

            auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>();
            auto *place = loadOp ? loadOp.getReference().getDefiningOp() : nullptr;
            // an immortal global's value (spec 25) is owned by no one: any number of globals hold it
            if (!place || !mlir::isa<mlir_ts::AddressOfOp, mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp>(place) ||
                isHandle(value) || isConstantData(value) || isImmortalGlobalRead(value) ||
                !ownsHeap(value.getLoc(), value.getType()))
            {
                return;
            }

            // --own-fallback=count (USER RULING 2026-11-30): the global is one more owner, counted in the header word
            if (countsFallback)
            {
                mlir::OpBuilder builder(resultOp);
                auto retainOp = builder.create<mlir_ts::RetainOp>(resultOp.getLoc(), resultOp->getOperand(0));
                retainOp->setAttr(OWN_COUNTED_ATTR_NAME, builder.getUnitAttr());
                // (a method of the object, `let f = G.v.get`: the method value carries the object's tag, so the retain is
                // an extra owner of the object - OWN_COUNTED_BOUND_ATTR_NAME; untagged it counted nothing)
                auto result = resultOp->getOperand(0);
                while (auto castOp = result.getDefiningOp<mlir_ts::CastOp>())
                {
                    result = castOp.getIn();
                }

                if (mlir::isa_and_nonnull<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(result.getDefiningOp()))
                {
                    result.getDefiningOp()->setAttr(OWN_COUNTED_BOUND_ATTR_NAME, builder.getUnitAttr());
                }

                (mlir::emitWarning(resultOp.getLoc()) << TSLANG_CODE(20838) << "-mm=own counts this object here (--own-fallback=count); a cycle through "
                                                     "it is never freed")
                        .attachNote(resultOp.getLoc())
                    << "the initializer of global '" << globalOp.getSymName() << "' reads a value another owner keeps";
                return;
            }

            resultOp.emitError() << TSLANG_CODE(20839) << "the initializer of global '"
                << globalOp.getSymName()
                << "' reads a value another owner keeps; -mm=own cannot make a global a second owner";
            signalPassFailure();
        });
    }

    void OwnershipSignaturePass::pinAssignedGlobals()
    {
        // the module's top-level code, which runs once
        llvm::DenseSet<mlir::Operation *> topLevel;
        getOperation().walk([&](mlir_ts::GlobalConstructorOp constructorOp) {
            if (auto funcOp = functions.lookup(constructorOp.getGlobalName()))
            {
                topLevel.insert(funcOp);
            }
        });
        // (a program's, which nothing calls)
        if (auto mainFunc = functions.lookup(MAIN_ENTRY_NAME); mainFunc && mlir::SymbolTable::symbolKnownUseEmpty(mainFunc, getOperation()))
        {
            topLevel.insert(mainFunc);
        }

        llvm::StringSet<> writtenInFunctions;
        getOperation().walk([&](mlir_ts::AddressOfOp addressOfOp) {
            for (auto &use : addressOfOp->getUses())
            {
                auto *user = use.getOwner();
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                auto isSlotOfTopLevel = topLevel.contains(user->getParentOfType<mlir_ts::FuncOp>())
                    && (mlir::isa<mlir_ts::ReleaseSlotOp, mlir_ts::RetainSlotOp>(user)
                        || (storeOp && storeOp.getReference() == addressOfOp.getResult() && storeOp.getValue() != addressOfOp.getResult()));
                if (!mlir::isa<mlir_ts::LoadOp>(user) && !isSlotOfTopLevel)
                {
                    writtenInFunctions.insert(addressOfOp.getGlobalName());
                }
            }
        });

        getOperation().walk([&](mlir_ts::AddressOfOp addressOfOp) {
            auto globalOp = globals.lookup(addressOfOp.getGlobalName());
            auto linkage = globalOp ? globalOp.getLinkageAttr() : mlir::Attribute();
            auto ofThisModule = linkage == mlir::LLVM::LinkageAttr::get(&getContext(), mlir::LLVM::Linkage::Private)
                || linkage == mlir::LLVM::LinkageAttr::get(&getContext(), mlir::LLVM::Linkage::Internal);
            if (ofThisModule
                && (!writtenGlobals.contains(addressOfOp.getGlobalName()) || !writtenInFunctions.contains(addressOfOp.getGlobalName())))
            {
                addressOfOp->setAttr(OWN_NOT_ASSIGNED_BY_CALLS_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
            }
        });

        llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Call *>> callsIn;
        for (auto &call : calls)
        {
            callsIn[call.op->getParentOfType<mlir_ts::FuncOp>()].push_back(&call);
        }

        llvm::DenseMap<mlir::Operation *, llvm::SetVector<mlir::StringRef>> assigns;
        llvm::DenseSet<mlir::Operation *> assignsAny;
        for (auto &entry : functions)
        {
            auto funcOp = entry.second;
            funcOp.walk([&](mlir::Operation *op) {
                mlir::Value slot;
                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
                {
                    slot = storeOp.getReference();
                }
                else if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
                {
                    slot = releaseSlotOp.getSlot();
                }

                if (auto addressOfOp = slot ? slot.getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp())
                {
                    assigns[funcOp].insert(addressOfOp.getGlobalName());
                }
            });
        }

        // what a call may assign, from what its callees do so far
        auto assignedBy = [&](Call &call, llvm::SetVector<mlir::StringRef> &globals) {
            if (!callMayDrop(call.callees))
            {
                return false;
            }

            if (!call.callees.known)
            {
                return true;
            }

            auto any = false;
            for (auto callee : call.callees.funcs)
            {
                any |= assignsAny.contains(callee);
                if (auto found = assigns.find(callee); found != assigns.end())
                {
                    globals.insert(found->second.begin(), found->second.end());
                }
            }

            return any;
        };

        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto &entry : functions)
            {
                auto funcOp = entry.second;
                for (auto *call : callsIn[funcOp])
                {
                    llvm::SetVector<mlir::StringRef> globals;
                    if (assignedBy(*call, globals))
                    {
                        changed |= assignsAny.insert(funcOp).second;
                    }

                    for (auto global : globals)
                    {
                        changed |= assigns[funcOp].insert(global);
                    }
                }
            }
        }

        for (auto &call : calls)
        {
            llvm::SetVector<mlir::StringRef> globals;
            if (assignedBy(call, globals))
            {
                call.op->setAttr(OWN_ASSIGNS_ANY_GLOBAL_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
                continue;
            }

            if (globals.empty())
            {
                continue;
            }

            llvm::SmallVector<mlir::Attribute> names;
            for (auto global : globals)
            {
                names.push_back(mlir::StringAttr::get(&getContext(), global));
            }

            call.op->setAttr(OWN_ASSIGNS_GLOBALS_ATTR_NAME, mlir::ArrayAttr::get(&getContext(), names));
        }
    }

    void OwnershipSignaturePass::rejectGlobalArgumentsDropped()
    {
        for (auto &call : calls)
        {
            if (!callMayDrop(call.callees))
            {
                continue;
            }

            for (auto argument : callArgs(call.op))
            {
                // a method's object: `this` of the method bound to it, by its class, an interface value or an optional
                // chain (`G.m()`, `G?.m()`, #1252). An interface's method whose implementations are not all seen here
                // (an object another module made) is taken to give no global a new value, as before #1252: refusing
                // every such call refused programs that cannot (`c.inc()` of an imported object literal). Under rc the
                // caller holds the value across it anyway (holdGlobalArguments).
                if (auto object = methodObjectOf(argument); object != argument)
                {
                    if (mlir::isa<mlir_ts::InterfaceType>(rootOf(object).getType()) && !call.callees.known)
                    {
                        continue;
                    }

                    argument = object;
                }

                // an immortal global (spec 25) is written by its initializer only, and that runs once
                // (a static's is a store in its static constructor, outside any loop, which
                // writtenGlobals counts), and no release frees its block
                if (isHandle(argument) || isImmortalGlobalRead(argument) || !ownsHeap(call.op->getLoc(), argument.getType()))
                {
                    continue;
                }

                auto loadOp = rootOf(argument).getDefiningOp<mlir_ts::LoadOp>();
                auto global = loadOp ? loadOp.getReference().getDefiningOp<mlir_ts::AddressOfOp>() : mlir_ts::AddressOfOp();
                if (!global || !writtenGlobals.contains(global.getGlobalName()) || global->hasAttr(OWN_NOT_ASSIGNED_BY_CALLS_ATTR_NAME))
                {
                    continue;
                }

                // only a store to the global releases its block: a callee that assigns other globals, and
                // none it cannot name (pinAssignedGlobals, run before), leaves this one's value as it is
                if (!call.op->hasAttr(OWN_ASSIGNS_ANY_GLOBAL_ATTR_NAME))
                {
                    auto assigned = call.op->getAttrOfType<mlir::ArrayAttr>(OWN_ASSIGNS_GLOBALS_ATTR_NAME);
                    if (!assigned || !llvm::is_contained(assigned.getValue(), mlir::StringAttr::get(&getContext(), global.getGlobalName())))
                    {
                        continue;
                    }
                }

                // --own-fallback=count: the read is counted across the call by inference, in the function that makes it
                // (checkGlobalRead), or refused there with this error. Not a call outside a function: nothing infers it.
                if (countsFallback && call.op->getParentOfType<mlir_ts::FuncOp>())
                {
                    call.op->setAttr(OWN_GLOBAL_ARGUMENT_LENT_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
                    continue;
                }

                call.op->emitError() << TSLANG_CODE(20822) << "a value read out of the global '"
                    << global.getGlobalName()
                    << "' is lent to a call that may release or overwrite it; -mm=own cannot prove it outlives the call";
                signalPassFailure();
            }
        }
    }

    void OwnershipSignaturePass::moveTemporaryIntoGlobalMethodValues(mlir::ModuleOp module)
    {
        module.walk([&](mlir_ts::GlobalOp globalOp) {
            mlir_ts::GlobalResultOp resultOp;
            globalOp.getInitializerRegion().walk([&](mlir_ts::GlobalResultOp found) { resultOp = found; });
            if (!resultOp || resultOp->getNumOperands() != 1)
            {
                return;
            }

            // the result, through casts: a method of a class object (a view of it, isView)
            auto value = resultOp->getOperand(0);
            while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
            {
                value = castOp.getIn();
            }

            auto *methodOp = value.getDefiningOp();
            if (!mlir::isa_and_nonnull<mlir_ts::ThisSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>(methodOp) || !isView(methodOp) ||
                methodOp->hasAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME))
            {
                return;
            }

            // ...of an object the initializer makes and owns: a `new`, or a call whose result is the caller's
            auto object = rootOf(methodOp->getOperand(0));
            auto *objectDef = object.getDefiningOp();
            auto made = mlir::isa_and_nonnull<mlir_ts::NewOp>(objectDef) && objectDef->hasAttr(OWNED_RESULT_ATTR_NAME);
            if (!made && objectDef && isCall(objectDef))
            {
                made = isFresh(object);
            }

            if (!made || objectDef->getParentOfType<mlir_ts::GlobalOp>() != globalOp)
            {
                return;
            }

            // ...given back once by the initializer, and taken by nothing else
            mlir_ts::ReleaseOp releaseOp;
            auto releases = 0;
            auto taken = false;
            forEachUse(object, [&](mlir::Operation *user, mlir::Value used) {
                if (auto release = mlir::dyn_cast<mlir_ts::ReleaseOp>(user))
                {
                    releaseOp = release;
                    ++releases;
                    return;
                }

                // (a call that only borrows it - its constructor, a method called on it - leaves it here; the GlobalResult,
                // reached through the method value - a view of it - is the move itself)
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                taken = taken || mlir::isa<mlir_ts::RetainOp>(user) || (storeOp && storeOp.getValue() == used);
                if (isCall(user))
                {
                    auto args = callArgs(user);
                    auto facts = callFacts(resolve(user));
                    for (auto index = 0; index < static_cast<int>(args.size()); ++index)
                    {
                        taken = taken || (args[index] == used && llvm::is_contained(facts.owned, index));
                    }
                }
            });
            if (releases != 1 || taken)
            {
                return;
            }

            releaseOp.erase();
            methodOp->setAttr(OWN_BOUND_OWNS_OBJECT_ATTR_NAME, mlir::UnitAttr::get(&getContext()));
        });
    }

    void OwnershipSignaturePass::ownGlobalInitializerCalls(mlir::ModuleOp module)
    {
        module.walk([&](mlir_ts::GlobalOp globalOp) {
            // collected first: a move erases a release the walk has not reached yet
            llvm::SmallVector<mlir::Operation *> calls;
            globalOp.walk([&](mlir::Operation *op) {
                if (isCall(op))
                {
                    calls.push_back(op);
                }
            });

            // the results that are the initializer's own: a chain's calls, in order, each given the one
            // before it (`new Bag().add(a).add(b)`)
            llvm::SmallPtrSet<mlir::Value, 4> ownedResults;
            for (auto *op : calls)
            {
                auto callees = resolve(op);
                auto facts = callFacts(callees);
                auto calleeName = callees.funcs.empty() ? llvm::StringRef("the callee") : callees.funcs.front().getSymName();
                if (!facts.borrows.empty() && takeOverTemporaryReceiver(op, callees, facts, ownedResults))
                {
                    ownedResults.insert(op->getResult(0));
                }
                else if (!facts.borrows.empty())
                {
                    // --own-fallback=count: a result that is what the global holds (its GlobalResult, through views) is
                    // given a count of its own - the global is one more owner, as under rc, and the owner it borrows
                    // from (a field, the initializer's temporary) only gives back its count (USER RULING 2026-12-09:
                    // the fallback is a general rule; as for a value another owner keeps, USER RULING 2026-11-30).
                    // Not a string's: a string is copied, never counted.
                    auto result = op->getNumResults() == 1 ? op->getResult(0) : mlir::Value();
                    auto held = result && llvm::any_of(result.getUsers(), [&](mlir::Operation *user) {
                        for (auto *at = user; at; at = at->getNumResults() == 1 && isView(at) && !at->getResult(0).use_empty()
                                                             ? *at->getResult(0).getUsers().begin()
                                                             : nullptr)
                        {
                            if (mlir::isa<mlir_ts::GlobalResultOp>(at))
                            {
                                return true;
                            }
                        }

                        return false;
                    });
                    if (countsFallback && held && ownsHeap(op->getLoc(), result.getType()) &&
                        !mlir::isa<mlir_ts::StringType>(result.getType()))
                    {
                        mlir::OpBuilder builder(op);
                        builder.setInsertionPointAfter(op);
                        auto retainOp = builder.create<mlir_ts::RetainOp>(op->getLoc(), result);
                        retainOp->setAttr(OWN_COUNTED_ATTR_NAME, builder.getUnitAttr());
                        (mlir::emitWarning(op->getLoc()) << TSLANG_CODE(20840) << "-mm=own counts this object here (--own-fallback=count); a cycle "
                                                        "through it is never freed")
                                .attachNote(op->getLoc())
                            << "the initializer of global '" << globalOp.getSymName() << "' holds the result of '"
                            << calleeName << "', which borrows its argument";
                        ownedResults.insert(result);
                    }
                    else
                    {
                        op->emitError() << TSLANG_CODE(20841) << "the initializer of global '"
                            << globalOp.getSymName() << "' holds the result of '" << calleeName
                            << "', which borrows its argument; a global cannot hold a borrow under -mm=own";
                        signalPassFailure();
                        continue;
                    }
                }

                // (a counted result's call too: what it keeps is moved into it - `SHARED.add(new V(1))`)

                auto args = callArgs(op);
                llvm::SmallPtrSet<mlir::Value, 4> given;
                for (auto index : facts.owned)
                {
                    if (index < 0 || index >= static_cast<int32_t>(args.size()) ||
                        !given.insert(rootOf(args[index])).second || !moveIntoCallee(op, args[index]))
                    {
                        op->emitError() << TSLANG_CODE(20842) << "the initializer of global '"
                            << globalOp.getSymName() << "' gives '" << calleeName
                            << "' a value it keeps, but -mm=own cannot move it there";
                        signalPassFailure();
                        break;
                    }
                }
            }
        });
    }

    bool OwnershipSignaturePass::takeOverTemporaryReceiver(mlir::Operation *call, const Callees &callees, const Facts &facts,
                                                           const llvm::SmallPtrSetImpl<mlir::Value> &ownedResults)
    {
        // a result that is the one argument it borrows, itself (spec 78), as transferTemporaryReceivers
        // takes it in a function body: `this` returned by `add(s: string): this`
        auto args = callArgs(call);
        if (!facts.itself || facts.record || facts.borrows.size() != 1 || call->getNumResults() != 1)
        {
            return false;
        }

        auto index = facts.borrows.front();
        if (index < 0 || static_cast<size_t>(index) >= args.size() || llvm::is_contained(facts.owned, index))
        {
            return false;
        }

        // a method called through the object's vtable or by its symbol, returning the object it is bound
        // to. A function returning its parameter (`id(new V(1))`) stays an error here (#638): only a
        // chain's `this` is taken over.
        // Called directly (`ts.SymbolCallInternal`, by now), the object is the first argument, and the
        // callee a method of its class (`Bag.add`).
        auto object = boundThis(args[index]);
        if (!object && index == 0)
        {
            auto classType = mlir::dyn_cast<mlir_ts::ClassType>(args[index].getType());
            auto prefix = classType ? (classType.getName().getValue() + ".").str() : std::string();
            auto isMethod = classType && !callees.funcs.empty() && llvm::all_of(callees.funcs, [&](mlir_ts::FuncOp funcOp) {
                                return funcOp.getSymName().starts_with(prefix);
                            });
            object = isMethod ? args[index] : mlir::Value();
        }

        if (!object || !mlir::isa<mlir_ts::ClassType>(object.getType()))
        {
            return false;
        }

        auto receiver = rootOf(object);

        // the initializer's own: made here (`new Bag()`), or the result of a call taken over before - made immortal there
        // too when a method keeps it for good (`add(): this { bags.push(this); ... }`, decideKeptForGood, #1273)
        auto made = receiver;
        if (auto makeImmortalOp = receiver.getDefiningOp<mlir_ts::MakeImmortalOp>())
        {
            made = rootOf(makeImmortalOp.getValue());
        }

        auto *producer = made.getDefiningOp();
        if (!producer || producer->getBlock() != call->getBlock() || !(isFresh(made) || ownedResults.contains(made)))
        {
            return false;
        }

        // given to nothing after the call but its releases; a use before it has its own uses before it
        // too, or the call itself (rc's header of a new object, the method bound to it)
        llvm::SmallVector<mlir::Operation *> releases;
        std::function<bool(mlir::Operation *, int)> before = [&](mlir::Operation *other, int depth) {
            return depth < 4 && other->getBlock() == call->getBlock() && other->isBeforeInBlock(call) &&
                   llvm::all_of(other->getUsers(), [&](mlir::Operation *use) { return use == call || before(use, depth + 1); });
        };
        auto temporary = llvm::all_of(receiver.getUsers(), [&](mlir::Operation *user) {
            if (user == call)
            {
                return true;
            }

            if (mlir::isa<mlir_ts::ReleaseOp>(user) && user->getBlock() == call->getBlock() && call->isBeforeInBlock(user))
            {
                releases.push_back(user);
                return true;
            }

            return before(user, 0);
        });
        if (!temporary)
        {
            return false;
        }

        // the result is the object itself, the initializer's: its releases are the result's to make
        for (auto *release : releases)
        {
            release->erase();
        }

        return true;
    }

    bool OwnershipSignaturePass::moveIntoCallee(mlir::Operation *call, mlir::Value value)
    {
        auto root = rootOf(value);
        // (immortal, kept for good by a callee: no one frees it, its releases skip it - decideKeptForGood, #1273)
        if (isConstantData(root) || root.getDefiningOp<mlir_ts::MakeImmortalOp>())
        {
            return true;
        }

        if (!isFresh(root) || root.getDefiningOp()->getBlock() != call->getBlock())
        {
            return false;
        }

        mlir::Operation *release = nullptr;
        auto usedAfter = false;
        forEachUse(root, [&](mlir::Operation *user, mlir::Value) {
            if (user == call)
            {
                return;
            }

            if (user->getBlock() != call->getBlock())
            {
                usedAfter = true;
            }
            else if (call->isBeforeInBlock(user))
            {
                usedAfter = usedAfter || release || !mlir::isa<mlir_ts::ReleaseOp>(user);
                release = mlir::isa<mlir_ts::ReleaseOp>(user) ? user : release;
            }
        });

        if (usedAfter)
        {
            return false;
        }

        if (release)
        {
            release->erase();
        }

        return true;
    }

} // namespace own_signature
