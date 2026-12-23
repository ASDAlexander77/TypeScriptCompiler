#include "mlir/Pass/Pass.h"

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/Passes.h"
#include "TypeScript/Defines.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"

#include <map>
#include <set>

#define DEBUG_TYPE "pass"

namespace mlir_ts = mlir::typescript;

namespace
{

// A tuple is a value: a variable, a parameter, a field or an element given one holds a copy, where TypeScript's is the same
// tuple. A write to an element of such a copy is seen by nothing else that holds the tuple: it was lost, with no message
// (#2395). USER RULING 2026-12-22: tuples stay values, and a write that would be lost is a compile error.
//
// The write is lost when the tuple it is made to came out of a place the program still uses: `const r = v; r[0] = 1` with
// `v` read after. A tuple made for the holder (`[1, 2]`, `[...v]`, what a function made), and one whose variable is never
// used again (`function mk() { const t = ...; return t; }`, the accumulator of a `reduce`), is the holder's alone.
//
// It asks this of the module as MLIRGen made it, before anything is lowered, in every memory model: every copy is a load of
// a whole tuple there, and every write a store through a reference into one. Places are told apart by the variable, the
// global, the field of a type and the element of an array type, whatever the object: what is not known of a function's
// callers counts as a copy. What a callee that is not known returns - one of another module - is the caller's own
// (#2410): most such functions make the tuple they return, and whether one was accepted depended on its module being
// compiled in. A write through a reference to no known place is left as it is.
class LostTupleWritePass : public mlir::PassWrapper<LostTupleWritePass, mlir::OperationPass<mlir::ModuleOp>>
{
    using Path = llvm::SmallVector<int64_t, 4>;

    // a place that holds tuples: a variable, a parameter or a global (its operation), or, by its type, a field's object or
    // an array's elements
    struct Place
    {
        const void *key = nullptr;
        mlir::Operation *op = nullptr;
        Path path;

        explicit operator bool() const { return key != nullptr; }
    };

    struct StoreInto
    {
        mlir::Value value;
        Path path;
        mlir::Operation *by;
    };

    llvm::DenseMap<const void *, llvm::SmallVector<StoreInto, 2>> stores;
    llvm::StringMap<mlir_ts::FuncOp> functions;
    // by what follows the last dot of their names, the dot with it
    llvm::StringMap<llvm::SmallVector<mlir_ts::FuncOp, 2>> methods;
    llvm::StringMap<mlir_ts::GlobalOp> globals;
    llvm::StringMap<llvm::SmallVector<mlir::Operation *, 2>> callsOf;
    llvm::StringSet<> addressTaken;
    llvm::SmallVector<mlir::Operation *> indirectCalls;
    llvm::DenseMap<mlir::Type, llvm::SmallVector<mlir_ts::CaptureOp, 1>> captures;
    std::set<std::pair<const void *, std::vector<int64_t>>> placesAsked;
    std::set<std::pair<const void *, std::vector<int64_t>>> valuesAsked;

  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LostTupleWritePass)

    llvm::StringRef getArgument() const final { return "ts-lost-tuple-write"; }
    llvm::StringRef getDescription() const final { return "Refuse a write to an element of a tuple that is a copy"; }

    void runOnOperation() override
    {
        auto module = getOperation();

        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> writes;
        module.walk([&](mlir::Operation *op) {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
            {
                addElementWrite(op, storeOp.getReference(), writes);
            }
            else if (auto incDecOp = mlir::dyn_cast<mlir_ts::IncDecOp>(op))
            {
                if (auto loadOp = incDecOp.getOperand1().getDefiningOp<mlir_ts::LoadOp>())
                {
                    addElementWrite(op, loadOp.getReference(), writes);
                }
            }
        });

        if (writes.empty())
        {
            return;
        }

        collect(module);

        auto failed = false;
        for (auto &[op, reference] : writes)
        {
            auto place = placeOf(reference);
            if (!place)
            {
                continue;
            }

            // (the element written is of the tuple, whichever it is)
            place.path.pop_back();
            placesAsked.clear();
            valuesAsked.clear();
            if (isCopyIn(place, place.path))
            {
                mlir::emitError(op->getLoc())
                    << TSLANG_CODE(20895)
                    << "this write would be lost: a tuple is a value, and this one is a copy of a tuple that is used elsewhere. "
                       "Write to the place that holds the tuple, or give this one a tuple of its own ('[...t]')";
                failed = true;
            }
            else if (auto copy = copyMissing(op, place))
            {
                auto diag = mlir::emitError(op->getLoc())
                    << TSLANG_CODE(20896)
                    << "this write would be lost for a copy of the tuple that is used after it: a tuple is a value. "
                       "Make the copy after the write, or make it a tuple of its own ('[...t]')";
                diag.attachNote(copy->getLoc()) << "the copy is made here";
                failed = true;
            }
        }

        if (failed)
        {
            signalPassFailure();
        }
    }

  private:
    static bool isTuple(mlir::Type type) { return mlir::isa<mlir_ts::TupleType, mlir_ts::ConstTupleType>(type); }

    static mlir::Type refElement(mlir::Type type)
    {
        if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
        {
            return refType.getElementType();
        }

        if (auto valueRefType = mlir::dyn_cast<mlir_ts::ValueRefType>(type))
        {
            return valueRefType.getElementType();
        }

        return mlir::Type();
    }

    // a write to an element of a tuple held by reference
    static void addElementWrite(mlir::Operation *op, mlir::Value reference,
                                llvm::SmallVectorImpl<std::pair<mlir::Operation *, mlir::Value>> &writes)
    {
        auto propertyRefOp = reference.getDefiningOp<mlir_ts::PropertyRefOp>();
        if (!propertyRefOp)
        {
            return;
        }

        auto held = mlir::dyn_cast_or_null<mlir_ts::TupleType>(refElement(propertyRefOp.getObjectRef().getType()));
        if (held && held.size() > 0)
        {
            writes.push_back({op, reference});
        }
    }

    void collect(mlir::ModuleOp module)
    {
        module.walk([&](mlir_ts::FuncOp funcOp) {
            auto name = funcOp.getSymName();
            functions[name] = funcOp;
            if (auto dot = name.rfind('.'); dot != llvm::StringRef::npos)
            {
                methods[name.substr(dot)].push_back(funcOp);
            }
        });
        module.walk([&](mlir_ts::GlobalOp globalOp) { globals[globalOp.getSymName()] = globalOp; });
        module.walk([&](mlir_ts::CaptureOp captureOp) {
            captures[stripped(captureOp->getResult(0).getType())].push_back(captureOp);
        });

        module.walk([&](mlir::Operation *op) {
            llvm::TypeSwitch<mlir::Operation *>(op)
                .Case<mlir_ts::StoreOp>([&](auto storeOp) { addStore(storeOp, storeOp.getReference(), storeOp.getValue()); })
                .Case<mlir_ts::VariableOp>([&](auto variableOp) {
                    if (variableOp.getInitializer())
                    {
                        stores[op].push_back({variableOp.getInitializer(), {}, op});
                    }
                })
                .Case<mlir_ts::CreateArrayOp>([&](auto createArrayOp) {
                    for (auto item : createArrayOp.getItems())
                    {
                        stores[elementsOf(createArrayOp.getType())].push_back({item, {}, op});
                    }
                })
                .Case<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>([&](auto pushOp) {
                    for (auto item : pushOp.getItems())
                    {
                        stores[elementsOf(refElement(pushOp.getOp().getType()))].push_back({item, {}, op});
                    }
                })
                .Case<mlir_ts::CaptureOp>([&](auto captureOp) {
                    // (one captured by value is the closure's copy; one by reference is the variable's: placeOf)
                    for (auto [position, captured] : llvm::enumerate(op->getOperands()))
                    {
                        if (!refElement(captured.getType()))
                        {
                            stores[stripped(op->getResult(0).getType()).getAsOpaquePointer()].push_back(
                                {captured, {static_cast<int64_t>(position)}, op});
                        }
                    }
                })
                .Case<mlir_ts::GlobalResultOp>([&](auto resultOp) {
                    if (auto globalOp = op->getParentOfType<mlir_ts::GlobalOp>(); globalOp && op->getNumOperands() == 1)
                    {
                        stores[globalOp.getOperation()].push_back({op->getOperand(0), {}, op});
                    }
                })
                .Case<mlir_ts::SymbolRefOp>([&](auto symbolRefOp) {
                    // (a class's vtable names its methods: their calls name them too)
                    if (op->getParentOfType<mlir_ts::GlobalOp>())
                    {
                        return;
                    }

                    for (auto &use : op->getUses())
                    {
                        if (!isCallee(use))
                        {
                            addressTaken.insert(symbolRefOp.getIdentifier());
                        }
                    }
                })
                .Default([](auto) {});

            if (mlir::isa<mlir_ts::CallOp, mlir_ts::CallIndirectOp>(op))
            {
                auto callees = calleesOf(op);
                for (auto funcOp : callees)
                {
                    callsOf[funcOp.getSymName()].push_back(op);
                }

                if (callees.empty())
                {
                    indirectCalls.push_back(op);
                }
            }
        });
    }

    static bool isCallee(mlir::OpOperand &use)
    {
        auto *user = use.getOwner();
        if (mlir::isa<mlir_ts::CallIndirectOp>(user))
        {
            return use.getOperandNumber() == 0;
        }

        // (an extension's function, `a.reduce`, bound to the object it is called on)
        if (mlir::isa<mlir_ts::CreateExtensionFunctionOp, mlir_ts::CreateBoundFunctionOp>(user))
        {
            return llvm::all_of(user->getResult(0).getUsers(), llvm::IsaPred<mlir_ts::GetMethodOp, mlir_ts::GetThisOp>);
        }

        return false;
    }

    // The functions a call names: a function, a method, or for a virtual call every method of the name. None for a
    // function value.
    llvm::SmallVector<mlir_ts::FuncOp, 2> calleesOf(mlir::Operation *op)
    {
        llvm::StringRef name;
        auto isVirtual = false;
        if (auto callOp = mlir::dyn_cast<mlir_ts::CallOp>(op))
        {
            name = callOp.getCallee();
        }
        else if (auto callIndirectOp = mlir::dyn_cast<mlir_ts::CallIndirectOp>(op))
        {
            auto callee = callIndirectOp.getCallee();
            if (auto getMethodOp = callee.getDefiningOp<mlir_ts::GetMethodOp>())
            {
                callee = getMethodOp.getBoundFunc();
                if (mlir::isa_and_nonnull<mlir_ts::CreateExtensionFunctionOp, mlir_ts::CreateBoundFunctionOp>(callee.getDefiningOp()))
                {
                    callee = callee.getDefiningOp()->getOperand(1);
                }
            }

            if (auto *calleeOp = callee.getDefiningOp())
            {
                llvm::TypeSwitch<mlir::Operation *>(calleeOp)
                    .Case<mlir_ts::SymbolRefOp, mlir_ts::ThisSymbolRefOp>([&](auto refOp) { name = refOp.getIdentifier(); })
                    .Case<mlir_ts::VirtualSymbolRefOp, mlir_ts::ThisVirtualSymbolRefOp>([&](auto refOp) {
                        name = refOp.getIdentifier();
                        isVirtual = true;
                    });
            }
        }

        llvm::SmallVector<mlir_ts::FuncOp, 2> callees;
        if (name.empty())
        {
            return callees;
        }

        if (!isVirtual)
        {
            if (auto funcOp = functions.lookup(name))
            {
                callees.push_back(funcOp);
            }

            return callees;
        }

        auto dot = name.rfind('.');
        return dot == llvm::StringRef::npos ? callees : methods.lookup(name.substr(dot));
    }

    // the function values a call of one may run: those given somewhere that return what it returns
    llvm::SmallVector<mlir_ts::FuncOp, 2> valuesCalled(mlir::Operation *op)
    {
        llvm::SmallVector<mlir_ts::FuncOp, 2> callees;
        for (auto &name : addressTaken)
        {
            auto funcOp = functions.lookup(name.getKey());
            if (funcOp && llvm::equal(funcOp.getFunctionType().getResults(), op->getResultTypes()))
            {
                callees.push_back(funcOp);
            }
        }

        return callees;
    }

    static mlir::OperandRange argumentsOf(mlir::Operation *op)
    {
        return mlir::isa<mlir_ts::CallIndirectOp>(op) ? op->getOperands().drop_front() : op->getOperands();
    }

    void addStore(mlir::Operation *op, mlir::Value reference, mlir::Value value)
    {
        if (auto place = placeOf(reference))
        {
            stores[place.key].push_back({value, place.path, op});
        }
    }

    // (the array's type, not its element's: that one is the place of the fields of the objects it holds)
    static const void *elementsOf(mlir::Type arrayType)
    {
        if (auto array = mlir::dyn_cast_or_null<mlir_ts::ArrayType>(arrayType))
        {
            return mlir_ts::ArrayType::get(array.getElementType()).getAsOpaquePointer();
        }

        if (auto constArray = mlir::dyn_cast_or_null<mlir_ts::ConstArrayType>(arrayType))
        {
            return mlir_ts::ArrayType::get(constArray.getElementType()).getAsOpaquePointer();
        }

        return nullptr;
    }

    // an object is where its fields are, however it is held
    static mlir::Type stripped(mlir::Type type)
    {
        for (;;)
        {
            if (auto element = refElement(type); element && !mlir::isa<mlir_ts::RefType>(element))
            {
                type = element;
                continue;
            }

            if (auto objectType = mlir::dyn_cast<mlir_ts::ObjectType>(type))
            {
                type = objectType.getStorageType();
                continue;
            }

            return type;
        }
    }

    // the place a reference is into, and the elements on the way to it
    Place placeOf(mlir::Value reference)
    {
        auto *op = reference.getDefiningOp();
        if (!op)
        {
            return {};
        }

        if (mlir::isa<mlir_ts::VariableOp, mlir_ts::ParamOp>(op))
        {
            return {op, op, {}};
        }

        if (auto addressOfOp = mlir::dyn_cast<mlir_ts::AddressOfOp>(op))
        {
            auto globalOp = globals.lookup(addressOfOp.getGlobalName());
            return globalOp ? Place{globalOp.getOperation(), globalOp.getOperation(), {}} : Place{};
        }

        if (auto newOp = mlir::dyn_cast<mlir_ts::NewOp>(op))
        {
            return {stripped(newOp.getType()).getAsOpaquePointer(), nullptr, {}};
        }

        if (auto elementRefOp = mlir::dyn_cast<mlir_ts::ElementRefOp>(op))
        {
            return {elementsOf(elementRefOp.getArray().getType()), nullptr, {}};
        }

        if (auto propertyRefOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(op))
        {
            auto object = propertyRefOp.getObjectRef();
            Place place;
            if (mlir::isa<mlir_ts::RefType>(object.getType()) && isTuple(refElement(object.getType())))
            {
                place = placeOf(object);
            }

            if (!place)
            {
                place = Place{stripped(object.getType()).getAsOpaquePointer(), nullptr, {}};
            }

            place.path.push_back(propertyRefOp.getPosition());
            return place;
        }

        // a variable a closure captured by reference: what the closure was made with
        if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(op); loadOp && mlir::isa<mlir_ts::RefType>(loadOp.getType()))
        {
            if (auto propertyRefOp = loadOp.getReference().getDefiningOp<mlir_ts::PropertyRefOp>())
            {
                auto found = captures.find(stripped(propertyRefOp.getObjectRef().getType()));
                if (found != captures.end() && found->second.size() == 1
                    && propertyRefOp.getPosition() < found->second.front()->getNumOperands())
                {
                    auto captured = found->second.front()->getOperand(propertyRefOp.getPosition());
                    return captured.getDefiningOp() == op ? Place{} : placeOf(captured);
                }
            }
        }

        return {};
    }

    // is the tuple at `path` in the place a copy of one that is used elsewhere
    bool isCopyIn(const Place &place, llvm::ArrayRef<int64_t> path)
    {
        if (!placesAsked.insert({place.key, path.vec()}).second)
        {
            return false;
        }

        if (auto paramOp = mlir::dyn_cast_or_null<mlir_ts::ParamOp>(place.op))
        {
            if (isCopyGiven(paramOp, path))
            {
                return true;
            }
        }

        auto found = stores.find(place.key);
        if (found == stores.end())
        {
            return false;
        }

        // (a copy of the list: asking may add to the map)
        auto into = found->second;
        return llvm::any_of(into, [&](const StoreInto &store) {
            return store.path.size() <= path.size() && llvm::equal(store.path, path.take_front(store.path.size()))
                && isCopy(store.value, path.drop_front(store.path.size()), store.by);
        });
    }

    // does a call give the parameter a tuple the caller uses after
    bool isCopyGiven(mlir_ts::ParamOp paramOp, llvm::ArrayRef<int64_t> path)
    {
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(paramOp.getArgValue());
        auto funcOp = paramOp->getParentOfType<mlir_ts::FuncOp>();
        if (!argument || !funcOp || argument.getOwner() != &funcOp.getBody().front())
        {
            return true;
        }

        auto isGiven = [&](mlir::Operation *call, int64_t number) {
            auto arguments = argumentsOf(call);
            return number >= 0 && number < static_cast<int64_t>(arguments.size()) && isCopy(arguments[number], path, call);
        };

        int64_t number = argument.getArgNumber();
        auto name = funcOp.getSymName();
        if (llvm::any_of(callsOf[name], [&](mlir::Operation *call) { return isGiven(call, number); }))
        {
            return true;
        }

        // (a generic function's specialization is called where it was made)
        if (funcOp.isPublic() && !funcOp->hasAttr("specialization"))
        {
            return true;
        }

        if (!addressTaken.contains(name))
        {
            return false;
        }

        // a function value: called wherever a value is called with a tuple of this type
        auto called = false;
        for (auto *call : indirectCalls)
        {
            auto arguments = argumentsOf(call);
            for (int64_t i = 0; i < static_cast<int64_t>(arguments.size()); i++)
            {
                if (arguments[i].getType() == argument.getType())
                {
                    called = true;
                    if (isGiven(call, i))
                    {
                        return true;
                    }
                }
            }
        }

        return !called;
    }

    // Is the value's tuple at `path` used after the operation that took it? What a `const` holds is no variable's, but the
    // value itself: `const v = [1, 2]; a.push(v); a[0][0] = 5; v[0]`.
    static bool isValueUsedAfter(mlir::Value value, llvm::ArrayRef<int64_t> path, mlir::Operation *by)
    {
        if (!mlir::isa<mlir_ts::TupleType, mlir_ts::ConstTupleType, mlir_ts::OptionalType, mlir_ts::UnionType>(value.getType()))
        {
            return false;
        }

        llvm::SmallVector<mlir::Operation *> uses;
        auto taken = 0;
        for (auto &use : value.getUses())
        {
            auto *user = use.getOwner();
            if (user == by)
            {
                taken++;
                continue;
            }

            // (a safe cast's second operand only names the value the first came out of)
            if (mlir::isa<mlir_ts::RetainOp, mlir_ts::ReleaseOp, mlir_ts::DebugVariableOp, mlir_ts::HasValueOp>(user)
                || (mlir::isa<mlir_ts::SafeCastOp>(user) && use.getOperandNumber() == 1)
                || (user->use_empty() && mlir::isMemoryEffectFree(user)))
            {
                continue;
            }

            // (another element of it is another value)
            if (auto extractOp = mlir::dyn_cast<mlir_ts::ExtractPropertyOp>(user))
            {
                auto position = extractOp.getPosition();
                auto common = std::min(position.size(), path.size());
                if (!llvm::equal(position.take_front(common), path.take_front(common)))
                {
                    continue;
                }
            }

            uses.push_back(user);
        }

        // (one operation may put it in two places, `[v, v]`, and so does one that runs again)
        if (taken > 1)
        {
            return true;
        }

        uses.push_back(by);
        return runsAfter(by, {}, uses, value.getDefiningOp()->getBlock());
    }

    // is the value's tuple at `path`, taken by an operation, a copy of one that is used elsewhere
    bool isCopy(mlir::Value value, llvm::ArrayRef<int64_t> path, mlir::Operation *by)
    {
        if (!valuesAsked.insert({value.getAsOpaquePointer(), path.vec()}).second)
        {
            return false;
        }

        auto *op = value.getDefiningOp();
        if (!op)
        {
            return true;
        }

        if (!mlir::isa<mlir_ts::UndefOp, mlir_ts::NullOp, mlir_ts::DefaultOp, mlir_ts::OptionalUndefOp>(op)
            && isValueUsedAfter(value, path, by))
        {
            return true;
        }

        auto with = [&](int64_t position, llvm::ArrayRef<int64_t> rest) {
            Path longer{position};
            longer.append(rest.begin(), rest.end());
            return longer;
        };

        return llvm::TypeSwitch<mlir::Operation *, bool>(op)
            .Case<mlir_ts::ConstantOp, mlir_ts::UndefOp, mlir_ts::NullOp, mlir_ts::DefaultOp, mlir_ts::OptionalUndefOp>(
                [](auto) { return false; })
            .Case<mlir_ts::CreateTupleOp>([&](auto createTupleOp) {
                return !path.empty() && path.front() < static_cast<int64_t>(createTupleOp.getItems().size())
                    && isCopy(createTupleOp.getItems()[path.front()], path.drop_front(), op);
            })
            .Case<mlir_ts::ExtractPropertyOp>([&](auto extractOp) {
                Path longer(extractOp.getPosition().begin(), extractOp.getPosition().end());
                longer.append(path.begin(), path.end());
                return isCopy(extractOp.getObject(), longer, op);
            })
            .Case<mlir_ts::DeconstructTupleOp>([&](auto deconstructOp) {
                return isCopy(op->getOperand(0), with(mlir::cast<mlir::OpResult>(value).getResultNumber(), path), op);
            })
            .Case<mlir_ts::LoadOp>([&](auto loadOp) {
                auto place = placeOf(loadOp.getReference());
                if (!mlir::isa_and_nonnull<mlir_ts::VariableOp, mlir_ts::ParamOp>(place.op) || isUsedAfter(place.op, loadOp))
                {
                    return true;
                }

                Path longer(place.path);
                longer.append(path.begin(), path.end());
                return isCopyIn(place, longer);
            })
            .Case<mlir_ts::CastOp, mlir_ts::SafeCastOp, mlir_ts::OptionalValueOp, mlir_ts::ValueOp, mlir_ts::CreateUnionInstanceOp,
                  mlir_ts::GetValueFromUnionOp>([&](auto) {
                auto from = op->getOperand(0);
                // (a box holds its tuple: what is read out of it is a copy)
                return mlir::isa<mlir_ts::AnyType, mlir_ts::OpaqueType, mlir_ts::UnknownType>(from.getType()) || isCopy(from, path, op);
            })
            .Case<mlir_ts::IfOp>([&](auto ifOp) {
                auto number = mlir::cast<mlir::OpResult>(value).getResultNumber();
                return llvm::any_of(op->getRegions(), [&](mlir::Region &region) {
                    return !region.empty() && region.front().getTerminator()->getNumOperands() > number
                        && isCopy(region.front().getTerminator()->getOperand(number), path, region.front().getTerminator());
                });
            })
            .Case<mlir_ts::CallOp, mlir_ts::CallIndirectOp>([&](auto) {
                auto callees = calleesOf(op);
                if (callees.empty())
                {
                    callees = valuesCalled(op);
                }

                return llvm::any_of(callees, [&](mlir_ts::FuncOp funcOp) {
                    auto returnsCopy = false;
                    funcOp.walk([&](mlir_ts::ReturnValOp returnOp) {
                        returnsCopy = returnsCopy || isCopy(returnOp.getOperand(), path, returnOp);
                    });
                    return returnsCopy;
                });
            })
            .Default([](auto) { return true; });
    }

    // The copy, made before the write and used after it, of the tuple written (`const old = v; v[0] = 1; old[0]`): the
    // load it was made by. Asked of a variable's or a parameter's tuple, and of a global's in one function.
    mlir::Operation *copyMissing(mlir::Operation *write, const Place &place)
    {
        if (!place.op)
        {
            return nullptr;
        }

        llvm::SmallVector<mlir::Value> references;
        if (auto globalOp = mlir::dyn_cast<mlir_ts::GlobalOp>(place.op))
        {
            write->getParentOfType<mlir_ts::FuncOp>().walk([&](mlir_ts::AddressOfOp addressOfOp) {
                if (addressOfOp.getGlobalName() == globalOp.getSymName())
                {
                    references.push_back(addressOfOp.getReference());
                }
            });
        }
        else
        {
            references.push_back(place.op->getResult(0));
        }

        for (auto reference : references)
        {
            for (auto *user : reference.getUsers())
            {
                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user);
                if (loadOp && isKeptPast(loadOp.getResult(), write, place)
                    && runsAfter(loadOp, references, write))
                {
                    return loadOp;
                }
            }
        }

        return nullptr;
    }

    // is the tuple put into another place, which is used after the write
    bool isKeptPast(mlir::Value value, mlir::Operation *write, const Place &from)
    {
        auto isUsed = [&](const Place &into) {
            if (!into || into.key == from.key)
            {
                return false;
            }

            return !mlir::isa_and_nonnull<mlir_ts::VariableOp, mlir_ts::ParamOp>(into.op) || isUsedAfter(into.op, write);
        };

        return llvm::any_of(value.getUses(), [&](mlir::OpOperand &use) {
            auto *op = use.getOwner();
            return llvm::TypeSwitch<mlir::Operation *, bool>(op)
                .Case<mlir_ts::StoreOp>([&](auto storeOp) {
                    return use.getOperandNumber() == 0 && isUsed(placeOf(storeOp.getReference()));
                })
                .Case<mlir_ts::VariableOp>([&](auto) { return isUsed({op, op, {}}); })
                .Case<mlir_ts::ArrayPushOp, mlir_ts::ArrayUnshiftOp>([&](auto) { return use.getOperandNumber() > 0; })
                .Case<mlir_ts::CreateTupleOp, mlir_ts::CreateArrayOp, mlir_ts::OptionalValueOp, mlir_ts::CreateUnionInstanceOp>(
                    [&](auto) { return isKeptPast(op->getResult(0), write, from); })
                .Default([](auto) { return false; });
        });
    }

    // may the variable be used after this operation - and before it is given another tuple
    static bool isUsedAfter(mlir::Operation *variable, mlir::Operation *after)
    {
        auto reference = variable->getResult(0);
        if (llvm::any_of(reference.getUsers(), llvm::IsaPred<mlir_ts::CaptureOp>))
        {
            return true;
        }

        // (what counts the references is no use, nor is giving it another tuple)
        llvm::SmallVector<mlir::Operation *> uses;
        for (auto &use : reference.getUses())
        {
            auto *user = use.getOwner();
            if (!mlir::isa<mlir_ts::RetainSlotOp, mlir_ts::ReleaseSlotOp, mlir_ts::RetainCellOp, mlir_ts::ReleaseCellOp>(user)
                && !(mlir::isa<mlir_ts::StoreOp>(user) && use.getOperandNumber() == 1))
            {
                uses.push_back(user);
            }
        }

        return runsAfter(after, reference, uses);
    }

    // may one of these run after the operation, before the place of these references is given another tuple
    static bool runsAfter(mlir::Operation *after, llvm::ArrayRef<mlir::Value> references,
                          llvm::ArrayRef<mlir::Operation *> asked, mlir::Block *home = nullptr)
    {
        auto isGivenAnother = [&](mlir::Operation *op) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op);
            return storeOp && llvm::is_contained(references, storeOp.getReference());
        };

        // (one in a loop's body, after the place is given another there, is not asked of the tuple it had)
        auto isAsked = [&](mlir::Operation *op) {
            return llvm::any_of(asked, [&](mlir::Operation *one) {
                if (!op->isAncestor(one))
                {
                    return false;
                }

                for (auto *at = one; at != op; at = at->getParentOp())
                {
                    for (auto *before = at->getPrevNode(); before; before = before->getPrevNode())
                    {
                        if (isGivenAnother(before))
                        {
                            return false;
                        }
                    }
                }

                return true;
            });
        };

        if (references.size() == 1 && !references.front().getDefiningOp<mlir_ts::AddressOfOp>())
        {
            home = references.front().getDefiningOp()->getBlock();
        }

        for (auto *at = after; at && !mlir::isa<mlir_ts::FuncOp>(at); at = at->getParentOp())
        {
            // (none of them after it in the last block to look at: nothing to scan the block for, #2406)
            if (at->getBlock() == home && llvm::none_of(asked, [&](mlir::Operation *one) {
                    auto *in = home->findAncestorOpInBlock(*one);
                    return in && at->isBeforeInBlock(in);
                }))
            {
                return false;
            }

            // in the block, what follows
            for (auto *next = at->getNextNode(); next; next = next->getNextNode())
            {
                if (isGivenAnother(next))
                {
                    return false;
                }

                if (isAsked(next))
                {
                    return true;
                }

                if (mlir::isa<mlir_ts::ReturnOp, mlir_ts::ReturnValOp, mlir_ts::ThrowOp>(next))
                {
                    return false;
                }
            }

            // (control within one region's blocks, and a loop's next turn)
            if (at->getBlock() == home)
            {
                return false;
            }

            auto *parent = at->getParentOp();
            auto turnsAgain = at->getParentRegion()->getBlocks().size() > 1
                || mlir::isa<mlir_ts::WhileOp, mlir_ts::DoWhileOp, mlir_ts::ForOp>(parent);
            if (turnsAgain && isAsked(parent))
            {
                return true;
            }
        }

        return false;
    }
};

} // namespace

std::unique_ptr<mlir::Pass> mlir_ts::createLostTupleWritePass()
{
    return std::make_unique<LostTupleWritePass>();
}
