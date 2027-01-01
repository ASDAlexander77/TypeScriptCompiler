#include "TypeScript/Config.h"
#include "TypeScript/DataStructs.h"
#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/TypeScriptPassContext.h"

#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace ::typescript;

#include "TypeScript/MLIRLogic/MLIRHelper.h"
#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"
#include "TypeScript/MLIRLogic/MLIRRTTIHelperVC.h"

#include "OwnershipFacts.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <optional>

#define DEBUG_TYPE "pass"

namespace mlir_ts = mlir::typescript;

// Under -mm=rc and own, what a frame owns - its locals, the temporaries and folded `const`s it holds,
// a parameter's copy - is given back where the code that owns it ends: at a scope exit, a `return`,
// a `break`, a `throw`. An exception that unwinds out of a call skips all of those, and outside a
// `try` (whose cleanup region gives back its body's scope) nothing gave it back: each throw through
// such a frame leaked what the frame held (`const s = "x" + i; f(i);` with `f` throwing, 2M times:
// 178 MB under rc, 49 MB under gc).
//
// Here - after own's inference and stack promotion, before the inliner (which leaves alone a function
// with landing pads), so what is released is what the code finally releases - a call that may throw
// and is followed, on every path out of it, by the release of something it already holds gets a
// landing pad that does those releases. The pad does what the normal path would have done next, and
// nothing else: a release is copied only when no path from the call to it retains, releases or
// overwrites the same thing first (or, under own, may move it), so the pad cannot free what the
// normal path would not.
//
// - A plain call - in the function's own code or in a catch clause - becomes an invoke into a
//   cleanup pad that does the releases and lets the exception go on out of the function. In a catch
//   clause the catch is ended on the way (ItaniumEndCatchPass; on Windows the pad is a cleanup
//   funclet inside the clause's catch funclet, EH_PAD_PARENT_ATTR_NAME).
// - An invoke - a call in a `try`, or in a catch clause with a cleanup around it - keeps its pad
//   but goes through the releases first. Only what nothing reachable from that pad uses again is
//   released: the handler there, the code after it and a loop back round must be done with it.
//   On Windows the releases are a cleanup funclet beside that pad, unwinding to it (and an invoke
//   that leaves its funclet is left alone: every way out of a funclet must go to one pad). On
//   Linux they follow a copy of the pad's landing pad, then join the rest of the pad.
//
// Which calls may throw is found over the module: a function may throw when its body has a `throw`,
// or calls one that may. Two kinds of call are taken not to, by ruling (2026-11-18): the methods of a
// null interface's vtable (NULL_INTERFACE_VTABLE_ATTR_NAME), whose TypeError is a fault like a crash
// rather than an exception a frame has to give its memory back for - which keeps the ray tracer's
// interface calls free of pads; and a declared function whose name has no `.` (a C function such as
// `sqrt`, the runtime's). An indirect call may reach any function whose address is taken and whose
// signature matches, `this` aside, but one nothing in the module reaches (reachedSymbols) - and a keys adapter of the
// default library, which the module does not have (isKeysAdapterSignature). The analysis only decides
// where pads are added, never removes one:
// a call wrongly taken not to throw keeps the leak it had.
//
// Not covered: calls inside a cleanup (a `finally`, a `using`'s disposal: an exception thrown while
// another unwinds), and releases that differ between the paths out of a call (each path's own).
namespace
{

class UnwindReleasePass : public mlir::PassWrapper<UnwindReleasePass, mlir::OperationPass<mlir::ModuleOp>>
{
    CompileOptions compileOptions;

    llvm::StringMap<mlir_ts::FuncOp> functions;
    llvm::DenseSet<mlir::Operation *> addressTaken;
    llvm::DenseSet<mlir::Operation *> mayThrow;
    // the getters and setters that fill an interface's field, by its name
    llvm::StringMap<llvm::SmallVector<mlir_ts::FuncOp, 2>> accessorsOf;
    // the module names keys adapters the default library has (ANY_KEYS_LIBRARY_ADAPTERS_ATTR_NAME)
    bool takesLibraryKeysAdapters = false;
    int nextTryId = 0x40000000;

  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnwindReleasePass)

    explicit UnwindReleasePass(CompileOptions compileOptions) : compileOptions(compileOptions)
    {
    }

    llvm::StringRef getArgument() const final
    {
        return "unwind-release";
    }

    void runOnOperation() final
    {
        // last, after the releases the exception paths get here are copied (and on wasm, which gets none)
        auto emptied = llvm::make_scope_exit([&]() { emptyBorrowedObjectFields(getOperation()); });
        // ...and what ownership inference said each call moves, read here only (touches)
        auto movesDropped = llvm::make_scope_exit([&]() {
            if (compileOptions.memoryModel == MemoryModelOwn)
            {
                getOperation().walk([](mlir::Operation *op) { 
                    op->removeAttr(OWN_CALL_MOVES_ATTR_NAME);
                    op->removeAttr(OWN_FRESH_TEMPORARY_ATTR_NAME);
                });
            }
        });

        if (!compileOptions.tracksOwnership() || compileOptions.isWasm)
        {
            return;
        }

        auto module = getOperation();
        computeMayThrow(module);

        // (what an `await` runs is a coroutine of its own, not a ts.Func: `await f(new C())` holds the C there, #2694)
        llvm::SmallVector<mlir::FunctionOpInterface> funcs;
        module.walk([&](mlir::FunctionOpInterface funcOp) {
            if (!funcOp.isDeclaration() && (mlir::isa<mlir_ts::FuncOp>(funcOp.getOperation()) || isCoroutine(funcOp)))
            {
                funcs.push_back(funcOp);
            }
        });

        for (auto funcOp : funcs)
        {
            processFunction(module, funcOp);
        }
    }

  private:
    static bool isCoroutine(mlir::FunctionOpInterface funcOp)
    {
        return !funcOp.getFunctionBody().empty() && !funcOp.getFunctionBody().front().getOps<mlir::async::CoroBeginOp>().empty();
    }

    // where what the body holds may be put: a coroutine's body begins where it is resumed first
    static mlir::Block &bodyStartOf(mlir::FunctionOpInterface funcOp)
    {
        auto &entryBlock = funcOp.getFunctionBody().front();
        auto suspendOp = mlir::dyn_cast<mlir::async::CoroSuspendOp>(entryBlock.getTerminator());
        return suspendOp ? *suspendOp.getResumeDest() : entryBlock;
    }

    // -mm=own, a borrowing object (OWN_BORROWED_OBJECT_FIELDS_ATTR_NAME, TSLANG 228): the fields its constructor
    // stored a value it does not own into are emptied, without a release, right before each end of the object -
    // its release, the release of its stack copy's contents (stack promotion: at each return, and where it is made
    // again in a loop), the release of the local that holds it, and the copies of those on the exception paths
    // made above - so that its end leaves what they hold to its owner
    static void emptyBorrowedObjectFields(mlir::ModuleOp module)
    {
        auto borrowedOf = [](mlir::Value value) -> std::pair<mlir::Value, llvm::ArrayRef<int32_t>> {
            while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
            {
                value = castOp.getIn();
            }

            // (a read of the local declared with it)
            if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
            {
                if (auto varOp = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>(); varOp && varOp.getInitializer())
                {
                    value = varOp.getInitializer();
                    while (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
                    {
                        value = castOp.getIn();
                    }
                }
            }

            auto newOp = value.getDefiningOp<mlir_ts::NewOp>();
            auto attr = newOp ? newOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_BORROWED_OBJECT_FIELDS_ATTR_NAME)
                              : mlir::DenseI32ArrayAttr();
            return attr ? std::make_pair(newOp.getResult(), attr.asArrayRef()) : std::make_pair(mlir::Value(), llvm::ArrayRef<int32_t>());
        };

        llvm::SmallVector<mlir::Operation *> ends;
        module.walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseContentsOp>(op) && borrowedOf(op->getOperand(0)).first)
            {
                ends.push_back(op);
                return;
            }

            // the local the object is held in: its initializer, or a value stored into it
            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                auto varOp = releaseSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
                if (varOp && varOp.getInitializer() && borrowedOf(varOp.getInitializer()).first)
                {
                    ends.push_back(op);
                }
            }
        });

        for (auto *end : ends)
        {
            mlir::OpBuilder builder(end);
            mlir::Value object;
            llvm::ArrayRef<int32_t> fields;
            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(end))
            {
                auto varOp = releaseSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
                fields = borrowedOf(varOp.getInitializer()).second;
                auto slotType = mlir::cast<mlir_ts::RefType>(varOp.getType()).getElementType();
                object = builder.create<mlir_ts::LoadOp>(end->getLoc(), slotType, releaseSlotOp.getSlot());
            }
            else
            {
                std::tie(object, fields) = borrowedOf(end->getOperand(0));
            }

            auto classType = mlir::dyn_cast<mlir_ts::ClassType>(object.getType());
            auto storageType = classType ? mlir::dyn_cast<mlir_ts::ClassStorageType>(classType.getStorageType())
                                         : mlir_ts::ClassStorageType();
            if (!storageType)
            {
                continue;
            }

            for (auto field : fields)
            {
                if (field < 0 || static_cast<size_t>(field) >= storageType.getFields().size())
                {
                    continue;
                }

                auto fieldType = storageType.getFields()[field].type;
                auto fieldRef = builder.create<mlir_ts::PropertyRefOp>(end->getLoc(), mlir_ts::RefType::get(fieldType), object,
                                                                       builder.getI32IntegerAttr(field));
                auto empty = builder.create<mlir_ts::DefaultOp>(end->getLoc(), fieldType);
                builder.create<mlir_ts::StoreOp>(end->getLoc(), empty, fieldRef);
            }
        }

        emptyBorrowedCaptureFields(module);
    }

    // -mm=own, an object literal of its own whose arrows' `.captured` box borrows what they capture
    // (OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME, spec 67): the box's borrowing fields are emptied, without a release,
    // right before each end of the literal - its release, the release of the local holding it - so that its end
    // gives back the literal and its box, and leaves what the box borrowed to its owners
    static void emptyBorrowedCaptureFields(mlir::ModuleOp module)
    {
        auto literalOf = [](mlir::Value value) -> mlir_ts::NewOp {
            for (auto depth = 0; depth < 8 && value; depth++)
            {
                if (auto castOp = value.getDefiningOp<mlir_ts::CastOp>())
                {
                    value = castOp.getIn();
                    continue;
                }

                if (auto loadOp = value.getDefiningOp<mlir_ts::LoadOp>())
                {
                    auto varOp = loadOp.getReference().getDefiningOp<mlir_ts::VariableOp>();
                    value = varOp ? varOp.getInitializer() : mlir::Value();
                    continue;
                }

                break;
            }

            auto newOp = value ? value.getDefiningOp<mlir_ts::NewOp>() : mlir_ts::NewOp();
            return newOp && newOp->hasAttr(OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME) ? newOp : mlir_ts::NewOp();
        };

        llvm::SmallVector<std::pair<mlir::Operation *, mlir_ts::NewOp>> ends;
        module.walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseContentsOp>(op))
            {
                if (auto newOp = literalOf(op->getOperand(0)))
                {
                    ends.push_back({op, newOp});
                }

                return;
            }

            if (auto releaseSlotOp = mlir::dyn_cast<mlir_ts::ReleaseSlotOp>(op))
            {
                auto varOp = releaseSlotOp.getSlot().getDefiningOp<mlir_ts::VariableOp>();
                if (auto newOp = varOp && varOp.getInitializer() ? literalOf(varOp.getInitializer()) : mlir_ts::NewOp())
                {
                    ends.push_back({op, newOp});
                }
            }
        });

        for (auto [end, newOp] : ends)
        {
            auto fields = newOp->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME).asArrayRef();
            auto valueRefType = mlir::dyn_cast<mlir_ts::ValueRefType>(newOp.getType());
            auto literalType = valueRefType ? mlir::dyn_cast<mlir_ts::TupleType>(valueRefType.getElementType()) : mlir_ts::TupleType();
            if (fields.empty() || !literalType || fields.front() < 0 ||
                static_cast<size_t>(fields.front()) >= literalType.getFields().size())
            {
                continue;
            }

            auto loc = end->getLoc();
            mlir::OpBuilder builder(end);
            // the literal's block, reached through the one value every end of it names: what `ts.New` made
            auto literalRef = builder.create<mlir_ts::CastOp>(loc, mlir_ts::RefType::get(literalType), newOp.getResult());
            auto boxType = literalType.getFields()[fields.front()].type;
            auto boxRefType = mlir::dyn_cast<mlir_ts::RefType>(boxType);
            auto cellType = boxRefType ? mlir::dyn_cast<mlir_ts::TupleType>(boxRefType.getElementType()) : mlir_ts::TupleType();
            if (!cellType)
            {
                literalRef->erase();
                continue;
            }

            auto boxFieldRef = builder.create<mlir_ts::PropertyRefOp>(loc, mlir_ts::RefType::get(boxType), literalRef,
                                                                      builder.getI32IntegerAttr(fields.front()));
            auto box = builder.create<mlir_ts::LoadOp>(loc, boxType, boxFieldRef);

            // the stack copy's reset where the literal is made (stack promotion) runs the first time over the zeroed
            // slot: no box yet to empty
            auto releaseContentsOp = mlir::dyn_cast<mlir_ts::ReleaseContentsOp>(end);
            if (releaseContentsOp && releaseContentsOp.getReset())
            {
                auto *before = end->getBlock();
                auto *after = before->splitBlock(end);
                auto *emptyBlock = new mlir::Block();
                after->getParent()->getBlocks().insert(after->getIterator(), emptyBlock);

                builder.setInsertionPointToEnd(before);
                auto boxPtr = builder.create<mlir_ts::CastOp>(loc, mlir_ts::OpaqueType::get(builder.getContext()), box);
                auto hasBox = builder.create<mlir_ts::CastOp>(loc, mlir_ts::BooleanType::get(builder.getContext()), boxPtr);
                auto hasBoxI1 = builder.create<mlir_ts::DialectCastOp>(loc, builder.getI1Type(), hasBox);
                builder.create<mlir::cf::CondBranchOp>(loc, hasBoxI1, emptyBlock, after);

                builder.setInsertionPointToStart(emptyBlock);
                auto branchOp = builder.create<mlir::cf::BranchOp>(loc, after);
                builder.setInsertionPoint(branchOp);
            }

            for (auto field : fields.drop_front())
            {
                if (field < 0 || static_cast<size_t>(field) >= cellType.getFields().size())
                {
                    continue;
                }

                auto fieldType = cellType.getFields()[field].type;
                auto fieldRef = builder.create<mlir_ts::PropertyRefOp>(loc, mlir_ts::RefType::get(fieldType), box,
                                                                       builder.getI32IntegerAttr(field));
                auto empty = builder.create<mlir_ts::DefaultOp>(loc, fieldType);
                builder.create<mlir_ts::StoreOp>(loc, empty, fieldRef);
            }
        }
    }

    // ---- which calls may throw ----

    static bool isRethrow(mlir::Operation *throwOp)
    {
        auto exception = throwOp->getOperand(0);
        return exception.getDefiningOp<mlir_ts::NullOp>() != nullptr;
    }

    static mlir::ArrayRef<mlir::Type> inputsOf(mlir::Type type)
    {
        if (auto funcType = mlir::dyn_cast<mlir_ts::FunctionType>(type))
        {
            return funcType.getInputs();
        }

        if (auto hybridType = mlir::dyn_cast<mlir_ts::HybridFunctionType>(type))
        {
            return hybridType.getInputs();
        }

        if (auto boundType = mlir::dyn_cast<mlir_ts::BoundFunctionType>(type))
        {
            return boundType.getInputs();
        }

        return {};
    }

    static mlir::ArrayRef<mlir::Type> resultsOf(mlir::Type type)
    {
        if (auto funcType = mlir::dyn_cast<mlir_ts::FunctionType>(type))
        {
            return funcType.getResults();
        }

        if (auto hybridType = mlir::dyn_cast<mlir_ts::HybridFunctionType>(type))
        {
            return hybridType.getResults();
        }

        if (auto boundType = mlir::dyn_cast<mlir_ts::BoundFunctionType>(type))
        {
            return boundType.getResults();
        }

        return {};
    }

    static bool isObjectLike(mlir::Type type)
    {
        return mlir::isa<mlir_ts::OpaqueType, mlir_ts::ClassType, mlir_ts::InterfaceType, mlir_ts::ObjectType,
                         mlir_ts::RefType, mlir_ts::ValueRefType>(type);
    }

    // the signature a function can be reached by through a pointer of `calleeType`: the same
    // parameters and results, `this` aside (a vtable types it opaque, the method its own class). A function value
    // (`f: () => void`) may be a closure, whose function has one parameter more in front: the box of what it captured.
    // Not matched, a call of a callback that captures was taken not to throw, and no frame gave anything back
    static bool signatureMatches(mlir::Type calleeType, mlir_ts::FuncOp funcOp)
    {
        auto callInputs = inputsOf(calleeType);
        auto callResults = resultsOf(calleeType);
        auto funcType = funcOp.getFunctionType();
        auto funcInputs = funcType.getInputs();
        if (mlir::isa<mlir_ts::HybridFunctionType>(calleeType) && funcInputs.size() == callInputs.size() + 1 &&
            isObjectLike(funcInputs.front()))
        {
            funcInputs = funcInputs.drop_front();
        }

        // (`const f = () => { ... }` has no result, and is a `() => void` as it is)
        auto withoutVoid = [](mlir::ArrayRef<mlir::Type> results) {
            return results.size() == 1 && mlir::isa<mlir_ts::VoidType>(results.front()) ? results.drop_front() : results;
        };
        callResults = withoutVoid(callResults);
        auto funcResults = withoutVoid(funcType.getResults());
        if (callInputs.size() != funcInputs.size() || callResults.size() != funcResults.size())
        {
            return false;
        }

        for (auto [index, pair] : llvm::enumerate(llvm::zip(callInputs, funcInputs)))
        {
            auto [callInput, funcInput] = pair;
            if (callInput != funcInput && !(index == 0 && isObjectLike(callInput) && isObjectLike(funcInput)))
            {
                return false;
            }
        }

        return llvm::equal(callResults, funcResults);
    }

    // the signature of a keys adapter (TYPE_DESCR_KEYS): `(box: any, op: number, key: any, value: any) => any`
    static bool isKeysAdapterSignature(mlir::Type calleeType)
    {
        auto inputs = inputsOf(calleeType);
        auto results = resultsOf(calleeType);
        return inputs.size() == 4 && results.size() == 1 && mlir::isa<mlir_ts::AnyType>(inputs[0]) &&
               mlir::isa<mlir_ts::NumberType>(inputs[1]) && mlir::isa<mlir_ts::AnyType>(inputs[2]) &&
               mlir::isa<mlir_ts::AnyType>(inputs[3]) && mlir::isa<mlir_ts::AnyType>(results[0]);
    }

    bool calleeMayThrow(llvm::StringRef name)
    {
        auto it = functions.find(name);
        return it != functions.end() && mayThrow.contains(it->second);
    }

    bool callMayThrow(mlir::Operation *op)
    {
        // `box.name`, `box.name = v` of an interface's field a class fills with accessors: the access calls one
        if (mayCallInterfaceAccessor(op))
        {
            auto isLoad = mlir::isa<mlir_ts::LoadOp>(op);
            auto refOp = (isLoad ? mlir::cast<mlir_ts::LoadOp>(op).getReference() : mlir::cast<mlir_ts::StoreOp>(op).getReference())
                             .getDefiningOp<mlir_ts::InterfaceSymbolRefOp>();
            auto fieldAttr = mlir::dyn_cast<mlir::StringAttr>(refOp.getIdentifier());
            auto found = fieldAttr ? accessorsOf.find(fieldAttr.getValue()) : accessorsOf.end();
            return found != accessorsOf.end() && llvm::any_of(found->second, [&](mlir_ts::FuncOp accessor) {
                       return mayThrow.contains(accessor) && accessor.getName().rsplit('.').second.starts_with(isLoad ? "get_" : "set_");
                   });
        }

        if (auto symbolCall = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(op))
        {
            return calleeMayThrow(symbolCall.getCallee());
        }

        if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op))
        {
            if (auto callee = invokeOp.getCallee())
            {
                return calleeMayThrow(*callee);
            }
        }

        if (mlir::isa<mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(op) && op->getNumOperands() > 0)
        {
            auto calleeType = op->getOperand(0).getType();
            // the library's adapters throw as those made here do, and are no functions of the module to be found among
            // the candidates: only a descriptor names them, once lowered (keysAdapterNameOf)
            if (takesLibraryKeysAdapters && isKeysAdapterSignature(calleeType))
            {
                return true;
            }

            for (auto *candidate : addressTaken)
            {
                auto funcOp = mlir::cast<mlir_ts::FuncOp>(candidate);
                if (mayThrow.contains(candidate) && signatureMatches(calleeType, funcOp))
                {
                    return true;
                }
            }
        }

        return false;
    }

    // The functions and globals of the module something can reach: not an instance of a generic no code names, nor an
    // adapter of `any` for a type nothing boxes (its descriptor names it, TypeDescriptorOpLowering), and what only those
    // name. They are not in the object, and which of them are here depends on how an import was declared (#2626).
    static llvm::SmallVector<mlir::Operation *> reachedSymbols(mlir::ModuleOp module)
    {
        llvm::StringMap<mlir::Operation *> symbols;
        llvm::StringMap<llvm::SmallVector<llvm::StringRef, 2>> adapters;
        llvm::StringSet<> adapterNames;
        for (auto *attrName : {ANY_CALL_ADAPTERS_ATTR_NAME, ANY_KEYS_ADAPTERS_ATTR_NAME})
        {
            if (auto named = module->getAttrOfType<mlir::DictionaryAttr>(attrName))
            {
                for (auto entry : named)
                {
                    auto adapter = mlir::cast<mlir::StringAttr>(entry.getValue()).getValue();
                    adapters[entry.getName().getValue()].push_back(adapter);
                    adapterNames.insert(adapter);
                }
            }
        }

        llvm::SmallVector<mlir::Operation *> reached;
        llvm::DenseSet<mlir::Operation *> seen;
        auto reach = [&](mlir::Operation *op) {
            if (seen.insert(op).second)
            {
                reached.push_back(op);
            }
        };

        for (auto &op : *module.getBody())
        {
            auto name = mlir::SymbolTable::getSymbolName(&op);
            if (!name)
            {
                reach(&op);
                continue;
            }

            symbols[name.getValue()] = &op;
            auto globalOp = mlir::dyn_cast<mlir_ts::GlobalOp>(op);
            auto onlyIfNamed = op.hasAttr("specialization") || adapterNames.contains(name.getValue()) ||
                               (globalOp && (globalOp.getLinkage() == mlir::LLVM::Linkage::LinkonceODR ||
                                             globalOp.getLinkage() == mlir::LLVM::Linkage::Private ||
                                             globalOp.getLinkage() == mlir::LLVM::Linkage::Internal));
            if (!onlyIfNamed)
            {
                reach(&op);
            }
        }

        auto reachName = [&](llvm::StringRef name) {
            if (auto found = symbols.find(name); found != symbols.end())
            {
                reach(found->second);
            }
        };

        mlir::AttrTypeWalker walker;
        walker.addWalk([&](mlir::SymbolRefAttr symbol) { reachName(symbol.getRootReference().getValue()); });
        for (size_t index = 0; index < reached.size(); index++)
        {
            reached[index]->walk([&](mlir::Operation *op) {
                walker.walk(op->getAttrDictionary());
                if (auto descriptorOp = mlir::dyn_cast<mlir_ts::TypeDescriptorOp>(op))
                {
                    auto found = adapters.find(std::to_string(MLIRHelper::hashOfType(descriptorOp.getDescriptorType())));
                    if (found != adapters.end())
                    {
                        llvm::for_each(found->second, reachName);
                    }
                }
            });
        }

        return reached;
    }

    void computeMayThrow(mlir::ModuleOp module)
    {
        functions.clear();
        addressTaken.clear();
        mayThrow.clear();
        takesLibraryKeysAdapters = module->hasAttr(ANY_KEYS_LIBRARY_ADAPTERS_ATTR_NAME);

        module.walk([&](mlir_ts::FuncOp funcOp) { functions[funcOp.getName()] = funcOp; });
        // (the cell of a class's accessors for an interface's field: `<class>.<interface>..vtbl.<field>.accessor`)
        accessorsOf.clear();
        module.walk([&](mlir_ts::GlobalOp globalOp) {
            auto name = globalOp.getSymName();
            if (!name.consume_back(".accessor"))
            {
                return;
            }

            auto &accessors = accessorsOf[name.rsplit('.').second];
            globalOp->walk([&](mlir_ts::SymbolRefOp symbolRefOp) {
                if (auto it = functions.find(symbolRefOp.getIdentifier()); it != functions.end())
                {
                    accessors.push_back(it->second);
                }
            });
        });
        auto reached = reachedSymbols(module);
        auto walkReached = [&](auto &&visit) {
            for (auto *op : reached)
            {
                op->walk(visit);
            }
        };

        walkReached([&](mlir_ts::SymbolRefOp symbolRefOp) {
            auto it = functions.find(symbolRefOp.getIdentifier());
            if (it != functions.end())
            {
                addressTaken.insert(it->second);
            }
        });
        // ...and a function an object literal's constant holds: a generator's next() is a field of its object,
        // called through it (and through the thunk a Generator<T> has for it). Not seen, a call that reaches it
        // was taken not to throw, and a frame a generator's exception went through gave back nothing: `function
        // run() { const g = gen(); return sum(g); }`, 80 bytes each time `gen` threw.
        walkReached([&](mlir_ts::ConstantOp constantOp) {
            constantOp.getValue().walk([&](mlir::Attribute nested) {
                if (auto symbolRef = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(nested))
                {
                    auto it = functions.find(symbolRef.getValue());
                    if (it != functions.end())
                    {
                        addressTaken.insert(it->second);
                    }
                }
            });
        });

        for (auto &entry : functions)
        {
            auto funcOp = entry.second;
            // (but not the stub a write through an interface calls when the object has no place for the optional
            // field (mlirGenThrowIfNoPlace): made as a null vtable's methods are, its TypeError is an ordinary
            // exception a program catches (`throws(() => { yj.o = "a"; })`), not a fault - USER RULING 2026-11-30.
            // Taken not to throw, the any-keys adapter's frame gave nothing back on such a write)
            if (funcOp->hasAttr(NULL_INTERFACE_VTABLE_ATTR_NAME) && funcOp.getName() != ".optional_field.no_place")
            {
                continue;
            }

            if (funcOp.isDeclaration())
            {
                if (funcOp.getName().contains('.'))
                {
                    mayThrow.insert(funcOp);
                }

                continue;
            }

            auto throws = funcOp->walk([](mlir::Operation *op) {
                                    auto *dialect = op->getDialect();
                                    if ((mlir::isa<mlir_ts::ThrowCallOp, mlir_ts::ThrowUnwindOp>(op) && !isRethrow(op)) ||
                                        (dialect && dialect->getNamespace() == "async"))
                                    {
                                        return mlir::WalkResult::interrupt();
                                    }

                                    return mlir::WalkResult::advance();
                                }).wasInterrupted();
            if (throws)
            {
                mayThrow.insert(funcOp);
            }
        }

        for (auto changed = true; changed;)
        {
            changed = false;
            for (auto &entry : functions)
            {
                auto funcOp = entry.second;
                if (funcOp.isDeclaration() || mayThrow.contains(funcOp) || funcOp->hasAttr(NULL_INTERFACE_VTABLE_ATTR_NAME))
                {
                    continue;
                }

                auto calls = funcOp->walk([&](mlir::Operation *op) {
                                       return callMayThrow(op) ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
                                   }).wasInterrupted();
                if (calls)
                {
                    mayThrow.insert(funcOp);
                    changed = true;
                }
            }
        }
    }

    // ---- the releases a call that throws owes ----

    // the object a call constructs: a call of a constructor on what a heap `ts.New` (owned, not on the stack) just
    // made, or none
    static mlir::Value constructedObject(mlir::Operation *call)
    {
        mlir::Value object;
        // (a call's callee, and an invoke's - a SymbolRefAttr there)
        if (auto callee = call->getAttrOfType<mlir::SymbolRefAttr>("callee"))
        {
            if (!callee.getLeafReference().getValue().ends_with(".constructor") || call->getNumOperands() == 0)
            {
                return mlir::Value();
            }

            object = call->getOperand(0);
        }
        // (the method of the object, bound to it: CallIndirect(GetMethod(ThisSymbolRef @X.constructor), this, ...))
        else if (auto callIndirectOp = mlir::dyn_cast<mlir_ts::CallIndirectOp>(call))
        {
            auto getMethodOp = callIndirectOp.getCallee().getDefiningOp<mlir_ts::GetMethodOp>();
            auto thisSymbolRefOp =
                getMethodOp ? getMethodOp->getOperand(0).getDefiningOp<mlir_ts::ThisSymbolRefOp>() : mlir_ts::ThisSymbolRefOp();
            if (!thisSymbolRefOp || !thisSymbolRefOp.getIdentifier().ends_with(".constructor"))
            {
                return mlir::Value();
            }

            object = thisSymbolRefOp.getThisVal();
        }
        else
        {
            return mlir::Value();
        }

        auto newOp = object.getDefiningOp<mlir_ts::NewOp>();
        if (!newOp || newOp.getStackAlloc().value_or(false) || !newOp->hasAttr(OWNED_RESULT_ATTR_NAME))
        {
            return mlir::Value();
        }

        return object;
    }

    // what a release gives back, and how
    // (and the release of what an object on the stack holds where its scope ends - `const k = new K()` promoted to the
    // frame: an exception out of a call before it left the fields K holds to no one, #1413. Not the one that clears
    // the object as it is made, `reset`)
    static bool isContentsRelease(mlir::Operation *op)
    {
        auto releaseContentsOp = mlir::dyn_cast<mlir_ts::ReleaseContentsOp>(op);
        return releaseContentsOp && !releaseContentsOp.getReset();
    }

    static mlir::Value resourceOf(mlir::Operation *op)
    {
        if (mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp, mlir_ts::ReleaseCellOp>(op) || isContentsRelease(op))
        {
            return op->getOperand(0);
        }

        return mlir::Value();
    }

    static bool isRelease(mlir::Operation *op)
    {
        return mlir::isa<mlir_ts::ReleaseOp, mlir_ts::ReleaseSlotOp, mlir_ts::ReleaseCellOp>(op) || isContentsRelease(op);
    }

    // a release that is the giving-up half of an overwrite: a store to the same slot follows in the block
    static bool isHandOver(mlir::Operation *releaseOp)
    {
        auto slot = resourceOf(releaseOp);
        for (auto *op = releaseOp->getNextNode(); op; op = op->getNextNode())
        {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
            {
                if (storeOp.getReference() == slot)
                {
                    return true;
                }
            }

            if (isRelease(op) && resourceOf(op) == slot)
            {
                return false;
            }
        }

        return false;
    }

    // Does `op`, on the way from the call to the release of `resource`, change what the release
    // would give back?
    bool touches(mlir::Operation *op, mlir::Value resource)
    {
        // (a stack object made again, `reset`, in a loop: what it held is the last turn's, given back already)
        if (isRelease(op) || mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp, mlir_ts::RetainCellOp, mlir_ts::ReleaseContentsOp>(op))
        {
            return op->getOperand(0) == resource;
        }

        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
        {
            if (storeOp.getReference() == resource)
            {
                return true;
            }

            // under own a value stored somewhere is moved there
            return compileOptions.memoryModel == MemoryModelOwn && storeOp.getValue() == resource;
        }

        // under own a value passed to a call may be moved into it: one its callee keeps, where ownership inference said
        // which those are (OWN_CALL_MOVES_ATTR_NAME), any otherwise. A value only lent to it is still the frame's (#1302)
        if (compileOptions.memoryModel == MemoryModelOwn &&
            mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(op))
        {
            if (auto moves = op->getAttrOfType<mlir::DenseI32ArrayAttr>(OWN_CALL_MOVES_ATTR_NAME))
            {
                return llvm::any_of(moves.asArrayRef(), [&](int32_t index) {
                    return index >= 0 && static_cast<unsigned>(index) < op->getNumOperands() && op->getOperand(index) == resource;
                });
            }

            return llvm::is_contained(op->getOperands(), resource);
        }

        return false;
    }

    // where a call in a `try` goes on: an invoke, and an access of an interface's field that may call its accessor
    static mlir::Block *normalDestOf(mlir::Operation *op)
    {
        auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op);
        auto edgeOp = mlir::dyn_cast<mlir_ts::AccessorUnwindEdgeOp>(op);
        return invokeOp ? invokeOp.getNormalDest() : edgeOp ? edgeOp.getNormalDest() : nullptr;
    }

    static mlir::Block *unwindDestOf(mlir::Operation *op)
    {
        auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op);
        auto edgeOp = mlir::dyn_cast<mlir_ts::AccessorUnwindEdgeOp>(op);
        return invokeOp ? invokeOp.getUnwindDest() : edgeOp ? edgeOp.getUnwindDest() : nullptr;
    }

    // the access `op` ends the block of, or `op` itself
    static mlir::Operation *accessOf(mlir::Operation *op)
    {
        return mlir::isa<mlir_ts::AccessorUnwindEdgeOp>(op) && op->getPrevNode() ? op->getPrevNode() : op;
    }

    // The release of `resource` every normal path out of `call` reaches, with nothing on the way
    // changing it - the first one found stands for them all - or none.
    // `starts`: the blocks the paths begin at, where not right after `call`.
    mlir::Operation *releaseAfter(mlir::Operation *call, mlir::Value resource, llvm::ArrayRef<mlir::Block *> starts = {})
    {
        mlir::Operation *found = nullptr;
        auto *callBlock = call->getBlock();
        llvm::SmallPtrSet<mlir::Block *, 16> visited;
        auto callBlockReentered = false;
        llvm::SmallVector<mlir::Operation *> worklist;
        if (!starts.empty())
        {
            for (auto *start : starts)
            {
                if (visited.insert(start).second)
                {
                    worklist.push_back(&start->front());
                }
            }
        }
        else if (auto *normalDest = normalDestOf(call))
        {
            worklist.push_back(&normalDest->front());
        }
        else
        {
            worklist.push_back(call->getNextNode());
        }

        auto enqueue = [&](mlir::Block *successor) {
            if (successor == callBlock)
            {
                // back round a loop: its start up to the call is all that is not walked yet
                if (!callBlockReentered)
                {
                    callBlockReentered = true;
                    worklist.push_back(&successor->front());
                }

                return;
            }

            if (visited.insert(successor).second)
            {
                worklist.push_back(&successor->front());
            }
        };

        while (!worklist.empty())
        {
            // (an overwrite of the slot - the release that gives up what it held, then the store - leaves it holding
            // what the local owns: a release of the slot copied into the pad gives back whatever it holds when the call
            // throws. Taken for a change, a call before `p = mkK()` got no pad, and its exception leaked the object,
            // #1409)
            mlir::Operation *overwriteStore = nullptr;
            for (auto *op = worklist.pop_back_val(); op; op = op->getNextNode())
            {
                if (op == call)
                {
                    break;
                }

                if (isRelease(op) && resourceOf(op) == resource && !isHandOver(op))
                {
                    found = found ? found : op;
                    break;
                }

                if (mlir::isa<mlir_ts::ReleaseSlotOp>(op) && resourceOf(op) == resource && isHandOver(op))
                {
                    for (auto *next = op->getNextNode(); next; next = next->getNextNode())
                    {
                        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(next); storeOp && storeOp.getReference() == resource)
                        {
                            overwriteStore = next;
                            break;
                        }
                    }

                    continue;
                }

                if (op == overwriteStore)
                {
                    overwriteStore = nullptr;
                    continue;
                }

                if (touches(op, resource))
                {
                    return nullptr;
                }

                if (!op->hasTrait<mlir::OpTrait::IsTerminator>())
                {
                    continue;
                }

                // (a `throw` into a handler of this function: its own business too, heldAtThrow)
                if (mlir::isa<mlir_ts::ThrowUnwindOp>(op))
                {
                    break;
                }

                // a way out with the resource not yet given back
                if (op->getNumSuccessors() == 0)
                {
                    if (mlir::isa<mlir_ts::UnreachableOp>(op))
                    {
                        break;
                    }

                    return nullptr;
                }

                if (auto *normalDest = normalDestOf(op))
                {
                    // only the normal way on: an exception out of a later call is its own business
                    enqueue(normalDest);
                    break;
                }

                for (auto *successor : op->getSuccessors())
                {
                    enqueue(successor);
                }

                break;
            }
        }

        return found;
    }

    // rc: the count a `throw` takes for what it throws, right in front of it - what the frame holds of that is still owed
    static mlir::Operation *countOfThrown(mlir::Operation *throwOp)
    {
        auto *before = throwOp->getPrevNode();
        return before && mlir::isa<mlir_ts::RetainOp>(before) && throwOp->getNumOperands() > 0 &&
                       before->getOperand(0) == throwOp->getOperand(0)
                   ? before
                   : nullptr;
    }

    // Is what is thrown `names`, or made of one of them with no value of its own in between (a cast of it)?
    static bool throwsIt(mlir::Operation *throwOp, llvm::ArrayRef<mlir::Value> names)
    {
        if (countOfThrown(throwOp))
        {
            return false;
        }

        llvm::SmallVector<mlir::Value> worklist(throwOp->getOperands());
        llvm::SmallPtrSet<mlir::Operation *, 8> seen;
        while (!worklist.empty())
        {
            auto value = worklist.pop_back_val();
            if (llvm::is_contained(names, value))
            {
                return true;
            }

            auto *op = value.getDefiningOp();
            if (op && !op->hasAttr(OWNED_RESULT_ATTR_NAME) && !mlir::isa<mlir_ts::StringCopyOp>(op) && seen.insert(op).second)
            {
                worklist.append(op->operand_begin(), op->operand_end());
            }
        }

        return false;
    }

    // Is what `names` name left to the handler at `dest`, for it or what follows it uses one of them? If not, the pad
    // in front of the handler gives it back
    bool leftToHandler(mlir::Block *dest, llvm::ArrayRef<mlir::Value> names)
    {
        return llvm::any_of(names, [&](mlir::Value name) { return usedAgainFrom(dest, name); });
    }

    // ...at every way into the handler of `pad`, which was left it by each
    mlir::Operation *heldAtPadOf(mlir::Block *pad, mlir::Value resource, llvm::ArrayRef<mlir::Value> names, int depth)
    {
        constexpr auto maxDepth = 4;
        if (depth > maxDepth)
        {
            return nullptr;
        }

        auto *definingOp = resource.getDefiningOp();
        mlir::Operation *release = nullptr;
        for (auto *pred : pad->getPredecessors())
        {
            auto *from = pred->getTerminator();
            auto *access = accessOf(from);
            mlir::Operation *found = nullptr;
            if (!leftToHandler(pad, names))
            {
                return nullptr;
            }

            if (mlir::isa<mlir_ts::ThrowUnwindOp>(from))
            {
                found = throwsIt(from, names) ? nullptr : heldAtThrow(from, resource, names, depth + 1);
            }
            else if (unwindDestOf(from) == pad && from != definingOp &&
                     !(access != from && (access == definingOp || touches(access, resource))))
            {
                found = releaseAfter(from, resource);
            }

            if (!found)
            {
                return nullptr;
            }

            release = release ? release : found;
        }

        return release;
    }

    // The same for a `throw` into a handler of this function (`try { if (c) throw 1; } finally { .. }`): no normal path
    // leads on from it, so what it holds is what was held at the branch that led to it, as the other ways on from there
    // say by releasing it, and nothing between the branch and the `throw` touched. A `throw` in a handler (the exception none
    // of its clauses takes, in Linux's layout) has only what the pad that leads there left to the handler, which is what the
    // handler uses by one of its `names`: the rest is given back on the way in.
    mlir::Operation *heldAtThrow(mlir::Operation *throwOp, mlir::Value resource, llvm::ArrayRef<mlir::Value> names, int depth = 0)
    {
        // (each step up walks the ways on from there again)
        constexpr auto maxBranches = 8;
        auto *definingOp = resource.getDefiningOp();
        auto *from = throwOp;
        auto *ownCount = countOfThrown(throwOp);
        llvm::SmallPtrSet<mlir::Block *, 8> seen;
        for (auto branches = 0; branches < maxBranches;)
        {
            auto *block = from->getBlock();
            if (!seen.insert(block).second)
            {
                return nullptr;
            }

            for (auto *op = from; op; op = op->getPrevNode())
            {
                if (op == definingOp || (op != ownCount && touches(op, resource)))
                {
                    return nullptr;
                }
            }

            if (resource.getParentBlock() == block)
            {
                return nullptr;
            }

            // a handler several calls lead to: held at each of them
            auto *pred = block->getSinglePredecessor();
            if (!pred)
            {
                return landingPadOf(block) ? heldAtPadOf(block, resource, names, depth) : nullptr;
            }

            from = pred->getTerminator();
            if (landingPadOf(block))
            {
                // (an access that threw gave no value, and may have taken the one it was to store)
                auto *access = accessOf(from);
                if (access != from && (access == definingOp || touches(access, resource)))
                {
                    return nullptr;
                }

                if (!mlir::isa<mlir_ts::InvokeOp, mlir_ts::AccessorUnwindEdgeOp, mlir_ts::ThrowUnwindOp>(from) ||
                    !leftToHandler(block, names))
                {
                    return nullptr;
                }
            }

            if (normalDestOf(from))
            {
                continue;
            }

            llvm::SmallVector<mlir::Block *> others;
            llvm::copy_if(from->getSuccessors(), std::back_inserter(others), [&](mlir::Block *successor) { return successor != block; });
            if (others.empty())
            {
                continue;
            }

            if (auto *release = releaseAfter(from, resource, others))
            {
                return release;
            }

            branches++;
        }

        return nullptr;
    }

    // ---- where a call is ----

    static mlir_ts::LandingPadOp landingPadOf(mlir::Block *block)
    {
        if (block->empty() || block->getNumArguments() > 0)
        {
            return mlir_ts::LandingPadOp();
        }

        return mlir::dyn_cast<mlir_ts::LandingPadOp>(block->front());
    }

    static int intAttrOf(mlir::Operation *op, llvm::StringRef name)
    {
        auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
        return attr ? (int)attr.getInt() : 0;
    }

    // the blocks a normal path out of `block` goes on to: an invoke's unwind edge, a cleanup's
    // or a throw's are not ones
    static void normalSuccessors(mlir::Block *block, llvm::SmallVectorImpl<mlir::Block *> &successors)
    {
        auto *terminator = block->getTerminator();
        if (auto *normalDest = normalDestOf(terminator))
        {
            successors.push_back(normalDest);
            return;
        }

        if (mlir::isa<mlir_ts::EndCleanupOp, mlir_ts::ThrowUnwindOp>(terminator))
        {
            return;
        }

        for (auto *successor : terminator->getSuccessors())
        {
            successors.push_back(successor);
        }
    }

    // What runs each block: the landing pad whose code it is - a catch clause, up to the end of
    // the catch, or a cleanup - reached from the pad along normal paths; none for the
    // function's own code. A block two pads reach is `ambiguous`.
    struct Handlers
    {
        llvm::DenseMap<mlir::Block *, mlir::Block *> padOf;
        llvm::DenseSet<mlir::Block *> ambiguous;
    };

    static void findHandlers(mlir::Region &region, Handlers &handlers)
    {
        for (auto &padBlock : region)
        {
            if (!landingPadOf(&padBlock))
            {
                continue;
            }

            llvm::SmallPtrSet<mlir::Block *, 16> visited;
            llvm::SmallVector<mlir::Block *> worklist{&padBlock};
            while (!worklist.empty())
            {
                auto *block = worklist.pop_back_val();
                if (!visited.insert(block).second)
                {
                    continue;
                }

                auto [it, inserted] = handlers.padOf.try_emplace(block, &padBlock);
                if (!inserted && it->second != &padBlock)
                {
                    handlers.ambiguous.insert(block);
                }

                auto ended = llvm::any_of(*block, [](mlir::Operation &op) { return mlir::isa<mlir_ts::EndCatchOp>(op); });
                if (!ended)
                {
                    normalSuccessors(block, worklist);
                }
            }
        }
    }

    // A call that may throw, with the pad its unwind goes to now: none for a plain call, whose
    // exception leaves the function.
    struct Site
    {
        mlir::Operation *call;
        mlir::Block *dest;
        // Windows: the funclet the new pad is made in (EH_PAD_PARENT_ATTR_NAME), 0 for none
        int parentPadId;
    };

    // Where a pad can be put for `call`, given what runs its block. Not in a cleanup (an
    // exception thrown while one unwinds), nor where the code's handler is not clear.
    std::optional<Site> siteOf(mlir::Operation *call, Handlers &handlers)
    {
        auto *block = call->getBlock();
        if (handlers.ambiguous.contains(block))
        {
            return std::nullopt;
        }

        // after the end of a catch, in the block that ends it: the code after the clause
        for (auto *op = call->getPrevNode(); op; op = op->getPrevNode())
        {
            if (mlir::isa<mlir_ts::EndCatchOp>(op))
            {
                return std::nullopt;
            }
        }

        // Windows: the funclet the call runs in - its catch clause's pad, or none
        auto funcletPadId = 0;
        if (auto *padBlock = handlers.padOf.lookup(block))
        {
            auto landingPadOp = landingPadOf(padBlock);

            // A cleanup's code - a finally's unwind copy, a disposal - runs while an exception
            // unwinds, and one thrown from it takes over: a plain call there gets a pad as anywhere
            // else (on Windows, nested in the cleanup's funclet when it has an id to name). An
            // invoke there goes to the cleanup's retry machinery, and is left alone.
            if (landingPadOp.getCleanup() && unwindDestOf(call))
            {
                return std::nullopt;
            }

            if (compileOptions.isWindows)
            {
                funcletPadId = intAttrOf(landingPadOp, EH_PAD_ID_ATTR_NAME);
                if (!funcletPadId)
                {
                    return std::nullopt;
                }
            }
        }

        auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(call);
        auto *dest = unwindDestOf(call);
        if (!dest)
        {
            return Site{call, nullptr, funcletPadId};
        }

        auto destPadOp = landingPadOf(dest);
        if (!destPadOp || (invokeOp && !invokeOp.getUnwindDestOperands().empty()))
        {
            return std::nullopt;
        }

        if (compileOptions.isWindows)
        {
            // the new pad is the destination's sibling, cleanupret unwinding to it; an invoke that
            // leaves its funclet is left as it is - every way out of a funclet must go to the same pad
            auto parentPadId = intAttrOf(destPadOp, EH_PAD_PARENT_ATTR_NAME);
            if (parentPadId != funcletPadId)
            {
                return std::nullopt;
            }

            return Site{call, dest, parentPadId};
        }

        return Site{call, dest, 0};
    }

    // The values used on any path from `dest`, the pad an existing invoke unwinds to: what the
    // handler there, the code after it, or a loop back round may still use.
    llvm::DenseSet<mlir::Value> &usedFrom(mlir::Block *dest)
    {
        auto [it, inserted] = usedFromDest.try_emplace(dest);
        if (!inserted)
        {
            return it->second;
        }

        auto &used = it->second;
        llvm::SmallPtrSet<mlir::Block *, 16> visited;
        llvm::SmallVector<mlir::Block *> worklist{dest};
        while (!worklist.empty())
        {
            auto *block = worklist.pop_back_val();
            if (!visited.insert(block).second)
            {
                continue;
            }

            for (auto &op : *block)
            {
                op.walk([&](mlir::Operation *nested) {
                    for (auto operand : nested->getOperands())
                    {
                        used.insert(operand);
                    }
                });
            }

            for (auto *successor : block->getSuccessors())
            {
                worklist.push_back(successor);
            }
        }

        return used;
    }

    // Is `value` used on a path from `dest` before it is made again? The handler of a `try` in a loop goes back
    // round the loop, where the same op makes the next turn's value and uses that: not a use of the one the
    // call held when it threw (usedFrom alone counted it, so no temporary of a loop's body was given back by
    // a call that threw into a catch of the same function - `try { f("x" + i); } catch {}`, 80 bytes a turn).
    bool usedAgainFrom(mlir::Block *dest, mlir::Value value)
    {
        if (!usedFrom(dest).contains(value))
        {
            return false;
        }

        // -mm=own: a merge's value (a block argument) is made again where control enters its block - the
        // literal a conditional expression's branch holds past it (OwnedReturnConsumptionPass's
        // holdPastConditional), merged with undefined, in a loop around a `try`
        auto *definingOp = value.getDefiningOp();
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
        auto *argumentBlock = argument && compileOptions.memoryModel == MemoryModelOwn ? argument.getOwner() : nullptr;
        if (!definingOp && !argumentBlock)
        {
            return true;
        }

        llvm::SmallPtrSet<mlir::Block *, 16> visited;
        llvm::SmallVector<mlir::Block *> worklist{dest};
        while (!worklist.empty())
        {
            auto *block = worklist.pop_back_val();
            if (!visited.insert(block).second || block == argumentBlock)
            {
                continue;
            }

            auto madeAgain = false;
            for (auto &op : *block)
            {
                if (&op == definingOp)
                {
                    madeAgain = true;
                    break;
                }

                auto used = false;
                op.walk([&](mlir::Operation *nested) { used = used || llvm::is_contained(nested->getOperands(), value); });
                if (used)
                {
                    return true;
                }
            }

            if (!madeAgain)
            {
                for (auto *successor : block->getSuccessors())
                {
                    worklist.push_back(successor);
                }
            }
        }

        return false;
    }

    // The names a resource goes by: a value, the slots it is stored into and what is loaded from
    // them; a slot, what is stored into it and loaded from it. A hold kept both as a value and in a
    // slot of its own (OwnedReturnConsumptionPass::holdGlobalArguments) is released through either.
    // `apart`: ops whose slot is no name of it (Kept::apart).
    static llvm::SmallVector<mlir::Value> aliasesOf(mlir::Value resource, llvm::ArrayRef<mlir::Operation *> apart = {})
    {
        llvm::SmallVector<mlir::Value> aliases{resource};
        llvm::SmallVector<mlir::Value> slots;
        if (mlir::isa<mlir_ts::RefType>(resource.getType()))
        {
            slots.push_back(resource);
        }

        for (auto *user : resource.getUsers())
        {
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && !llvm::is_contained(apart, user))
            {
                if (storeOp.getValue() == resource)
                {
                    // a slot that takes a count of its own right after the store (ts.RetainSlot: an owned local given
                    // a call's result, `const a = make(1)`, a for-of's `.b`) holds the value with that count: the
                    // handler's ReleaseSlot gives back the slot's, and the value's own is still owed. Taken as a name
                    // of the value, an invoke in a `try` gave back nothing for it on a throw into the catch
                    if (auto *next = storeOp->getNextNode();
                        next && mlir::isa<mlir_ts::RetainSlotOp>(next) && next->getOperand(0) == storeOp.getReference())
                    {
                        continue;
                    }

                    slots.push_back(storeOp.getReference());
                    aliases.push_back(storeOp.getReference());
                }
                else
                {
                    aliases.push_back(storeOp.getValue());
                }
            }
        }

        for (auto slot : slots)
        {
            for (auto *user : slot.getUsers())
            {
                if (auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(user))
                {
                    aliases.push_back(loadOp.getResult());
                }
            }
        }

        return aliases;
    }

    // a value with a count of its own, or a number: reading it reads nothing of what it was made from
    static bool standsAlone(mlir::Value value)
    {
        if (mlir::isa<mlir_ts::NumberType, mlir_ts::BooleanType, mlir_ts::ByteType, mlir_ts::CharType, mlir::IntegerType,
                      mlir::FloatType, mlir::IndexType, mlir_ts::NullType, mlir_ts::UndefinedType>(value.getType()))
        {
            return true;
        }

        auto *op = value.getDefiningOp();
        return (op && op->hasAttr(OWNED_RESULT_ATTR_NAME)) || llvm::any_of(value.getUsers(), [](mlir::Operation *user) {
                   return mlir::isa<mlir_ts::RetainOp, mlir_ts::RetainSlotOp>(user);
               });
    }

    // does a closure count what it captured? (-mm=own: it may own its box and only borrow what is in it)
    static bool countsCaptures(mlir::Operation *op)
    {
        return op->hasAttr(OWNS_CAPTURE_ATTR_NAME) && !op->hasAttr(OWN_BORROWS_CAPTURES_ATTR_NAME);
    }

    // the box a slot is a field of, where a closure keeps its captures without a count of its own
    static mlir::Value borrowingBoxOf(mlir::Value slot)
    {
        auto propertyRefOp = slot.getDefiningOp<mlir_ts::PropertyRefOp>();
        auto boxOp = propertyRefOp ? propertyRefOp.getObjectRef().getDefiningOp<mlir_ts::VariableOp>() : mlir_ts::VariableOp();
        if (!boxOp || !boxOp->hasAttr(CAPTURE_BOX_ATTR_NAME) || llvm::any_of(boxOp->getUsers(), countsCaptures))
        {
            return mlir::Value();
        }

        return boxOp.getResult();
    }

    // The names of a resource (aliasesOf) and every value read through them that has no count of its own: a field of the
    // object, a part of that, a cast of it, a closure that borrows it, the box a closure's body is called with. A handler
    // that uses one of them reads the resource (#2609: `try { f(); } finally { closure(); }`)
    static llvm::SmallVector<mlir::Value> namesOf(mlir::Value resource, llvm::ArrayRef<mlir::Operation *> apart = {})
    {
        llvm::SetVector<mlir::Value> names;
        for (auto alias : aliasesOf(resource, apart))
        {
            names.insert(alias);
        }

        // a closure given back takes its box with it
        if (auto boundOp = resource.getDefiningOp<mlir_ts::CreateBoundFunctionOp>())
        {
            names.insert(boundOp->getOperand(0));
        }

        for (size_t index = 0; index < names.size(); ++index)
        {
            auto name = names[index];
            for (auto *user : name.getUsers())
            {
                if (llvm::is_contained(apart, user))
                {
                    continue;
                }

                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user))
                {
                    auto *next = storeOp->getNextNode();
                    if (storeOp.getValue() != name ||
                        (next && mlir::isa<mlir_ts::RetainSlotOp>(next) && next->getOperand(0) == storeOp.getReference()))
                    {
                        continue;
                    }

                    if (auto box = borrowingBoxOf(storeOp.getReference()))
                    {
                        names.insert(box);
                    }
                    else if (storeOp.getReference().getDefiningOp<mlir_ts::VariableOp>())
                    {
                        names.insert(storeOp.getReference());
                    }

                    continue;
                }

                auto reads =
                    mlir::isa<mlir_ts::CastOp, mlir_ts::DialectCastOp, mlir_ts::ValueOp, mlir_ts::OptionalValueOp, mlir_ts::PropertyRefOp,
                              mlir_ts::ElementRefOp, mlir_ts::PointerOffsetRefOp, mlir_ts::ExtractPropertyOp, mlir_ts::LoadOp>(user) ||
                    (mlir::isa<mlir_ts::VariableOp>(user) && !user->hasAttr(OWNED_LOCAL_ATTR_NAME)) ||
                    (mlir::isa<mlir_ts::CaptureOp, mlir_ts::CreateBoundFunctionOp>(user) && !countsCaptures(user));
                if (reads && user->getNumResults() == 1 &&
                    (mlir::isa<mlir_ts::CreateBoundFunctionOp>(user) || !standsAlone(user->getResult(0))))
                {
                    names.insert(user->getResult(0));
                }
            }
        }

        return names.takeVector();
    }

    // ---- kept parameters ----

    // What the frame holds until one of the ops beside it takes it.
    struct Kept
    {
        mlir::Value value;
        llvm::SmallVector<mlir::Operation *> takers;
        // held after this op - or, where it is not the one that makes the value, from it on
        mlir::Operation *from;
        // -mm=rc: the stores of it into a slot with a count of its own
        llvm::SmallVector<mlir::Operation *> counted;

        // The ops whose slot is no name of what the frame still holds: a taker has not run yet where it is held, so the slot
        // it moves it to - the function's return slot, a local outside the `try` - holds something else, which a handler may
        // read, or write over, with the frame's own still to give back (#2643)
        llvm::SmallVector<mlir::Operation *> apart() const
        {
            auto ops = takers;
            ops.append(counted);
            return ops;
        }

        bool heldAt(mlir::DominanceInfo &dominance, mlir::Operation *op) const
        {
            return dominance.properlyDominates(from, op) || (from == op && value.getDefiningOp() != from);
        }
    };

    // Is `value` the value a load of `slot` gives, seen through casts that keep it (a parameter given to a call)?
    static bool readOfSlot(mlir::Value value, mlir::Value slot)
    {
        for (auto depth = 0; depth < 8 && value; ++depth)
        {
            auto *def = value.getDefiningOp();
            if (auto loadOp = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(def))
            {
                return loadOp.getReference() == slot;
            }

            if (!mlir::isa_and_nonnull<mlir_ts::CastOp, mlir_ts::ValueOp, mlir_ts::OptionalValueOp>(def))
            {
                return false;
            }

            value = def->getOperand(0);
        }

        return false;
    }

    // May `to` run after `from`, along any edge (an unwind one too)?
    // (`until`: not past one of them - a local declared in a loop is another one each time round, and one assigned again
    // holds something else)
    static bool mayRunAfter(mlir::Region &region, mlir::Operation *from, mlir::Operation *to, llvm::ArrayRef<mlir::Operation *> until = {})
    {
        from = region.findAncestorOpInRegion(*from);
        to = region.findAncestorOpInRegion(*to);
        if (!from || !to)
        {
            return true;
        }

        for (auto *op = from->getNextNode(); op; op = op->getNextNode())
        {
            if (op == to)
            {
                return true;
            }

            if (llvm::is_contained(until, op))
            {
                return false;
            }
        }

        llvm::SmallPtrSet<mlir::Block *, 16> seen;
        llvm::SmallVector<mlir::Block *> work(from->getBlock()->getSuccessors().begin(), from->getBlock()->getSuccessors().end());
        while (!work.empty())
        {
            auto *block = work.pop_back_val();
            if (!seen.insert(block).second)
            {
                continue;
            }

            auto stops = false;
            for (auto *stop : until)
            {
                if (stop->getBlock() == block && !(to->getBlock() == block && to->isBeforeInBlock(stop)))
                {
                    stops = true;
                }
            }

            if (stops)
            {
                continue;
            }

            if (block == to->getBlock())
            {
                return true;
            }

            work.append(block->getSuccessors().begin(), block->getSuccessors().end());
        }

        return false;
    }

    // -mm=own: the parameters the function keeps on every path it returns by (OWN_KEPT_PARAM_ATTR_NAME), each with the
    // ops that move it (OWN_KEPT_PARAM_TAKER_ATTR_NAME). Until the move the frame holds what the caller gave up for it.
    // So are the owned locals moved to another owner (OWN_MOVED_LOCAL_ATTR_NAME, #2606).
    llvm::SmallVector<Kept> keptParamsOf(mlir::FunctionOpInterface funcOp)
    {
        llvm::SmallVector<Kept> keptParams;
        if (compileOptions.memoryModel != MemoryModelOwn)
        {
            return keptParams;
        }

        funcOp->walk([&](mlir_ts::VariableOp varOp) {
            if (!varOp->hasAttr(OWN_KEPT_PARAM_ATTR_NAME) && !varOp->hasAttr(OWN_MOVED_LOCAL_ATTR_NAME))
            {
                return;
            }

            llvm::SmallVector<mlir::Operation *> takers;
            llvm::SmallVector<mlir::Operation *> counted;
            funcOp->walk([&](mlir::Operation *op) {
                if (op->hasAttr(OWN_KEPT_PARAM_TAKER_ATTR_NAME) &&
                    llvm::any_of(op->getOperands(), [&](mlir::Value operand) { return readOfSlot(operand, varOp.getResult()); }))
                {
                    takers.push_back(op);
                }
            });

            // a local: given back on some paths and moved on others, a release ends its hold as a move does (not the giving-up
            // half of an assignment). And whatever is not known to only read it may be a move
            if (varOp->hasAttr(OWN_MOVED_LOCAL_ATTR_NAME))
            {
                for (auto *user : varOp->getUsers())
                {
                    if (mlir::isa<mlir_ts::ReleaseSlotOp>(user) && !isHandOver(user))
                    {
                        takers.push_back(user);
                    }
                    else if (mlir::isa<mlir_ts::LoadOp>(user))
                    {
                        takersOf(user->getResult(0), user->getResult(0), nullptr, takers, counted);
                    }
                }
            }

            if (!takers.empty())
            {
                keptParams.push_back({varOp.getResult(), takers, varOp, counted});
            }
        });

        return keptParams;
    }

    // -mm=rc: is `op`'s use of `value` paid for by the retains in front of it (`ts.Retain(k)`, `ts.ArrayPush(all, k)`)? Not
    // by `nameRetain`, the count the name itself has.
    static bool paidByRetain(mlir::Operation *op, mlir::Value value, mlir::Operation *nameRetain)
    {
        auto uses = llvm::count(op->getOperands(), value);
        for (auto *previous = op->getPrevNode(); previous && uses > 0; previous = previous->getPrevNode())
        {
            if (llvm::is_contained(previous->getOperands(), value))
            {
                if (!mlir::isa<mlir_ts::RetainOp>(previous) || previous == nameRetain)
                {
                    return false;
                }

                --uses;
            }
        }

        return uses == 0;
    }

    static bool keepsCounted(mlir::Operation *op)
    {
        // (a `throw` into a handler of this function: the exception has a count of its own, the frame keeps its one)
        return mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::StoreOp, mlir_ts::CreateArrayOp, mlir_ts::ThrowUnwindOp>(op);
    }

    // is a retain of `value` for the use that follows it, and the retains beside it?
    static bool paysForNext(mlir::Operation *retainOp, mlir::Value value, mlir::Operation *nameRetain)
    {
        for (auto *next = retainOp->getNextNode(); next; next = next->getNextNode())
        {
            if (llvm::is_contained(next->getOperands(), value) && !mlir::isa<mlir_ts::RetainOp>(next))
            {
                return keepsCounted(next) && paidByRetain(next, value, nameRetain);
            }
        }

        return false;
    }

    // The ops that may take `object`, used under the name `value`: all that are not known to read it or to have a count of
    // their own.
    void takersOf(mlir::Value object, mlir::Value value, mlir::Operation *nameRetain, llvm::SmallVector<mlir::Operation *> &takers,
                  llvm::SmallVector<mlir::Operation *> &counted, llvm::DenseMap<mlir::Operation *, mlir::Value> *takenAs = nullptr)
    {
        for (auto *user : value.getUsers())
        {
            if (user == nameRetain ||
                mlir::isa<mlir_ts::PropertyRefOp, mlir_ts::ElementRefOp, mlir_ts::DebugVariableOp, mlir_ts::StringLengthOp,
                          mlir_ts::StringCopyOp, mlir_ts::StringCompareOp, mlir_ts::StringConcatOp,
                          mlir_ts::CharToStringOp, mlir_ts::ParseIntOp, mlir_ts::ParseFloatOp, mlir_ts::TypeOfOp,
                          mlir_ts::TypeOfAnyOp, mlir_ts::AssertOp, mlir_ts::LengthOfOp, mlir_ts::PrintOp,
                          mlir_ts::ArithmeticBinaryOp, mlir_ts::LogicalBinaryOp>(user) ||
                constructedObject(user) == object ||
                (mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(user) && !touches(user, value)))
            {
                continue;
            }

            if (mlir::isa<mlir_ts::CastOp>(user))
            {
                if (user->hasAttr(OWNED_RESULT_ATTR_NAME))
                {
                    takers.push_back(user);
                    continue;
                }

                takersOf(object, user->getResult(0), nameRetain, takers, counted, takenAs);
                continue;
            }

            if (compileOptions.memoryModel != MemoryModelOwn &&
                ((mlir::isa<mlir_ts::RetainOp>(user) && paysForNext(user, value, nameRetain)) ||
                 (keepsCounted(user) && paidByRetain(user, value, nameRetain))))
            {
                if (mlir::isa<mlir_ts::StoreOp>(user))
                {
                    counted.push_back(user);
                }

                continue;
            }

            // (captured by a closure that borrows it)
            if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && borrowingBoxOf(storeOp.getReference()))
            {
                continue;
            }

            if (takenAs)
            {
                // (a union or an optional has what it is made of, and no count of its own)
                if (mlir::isa<mlir_ts::CreateUnionInstanceOp, mlir_ts::OptionalValueOp>(user) && compileOptions.memoryModel == MemoryModelOwn)
                {
                    takersOf(object, user->getResult(0), nameRetain, takers, counted, takenAs);
                    continue;
                }

                takenAs->try_emplace(user, value);
            }

            takers.push_back(user);
        }
    }

    // What a named `const` is (`const k = new C(); f(); return k;`, OWNED_RESULT_NAMED_ATTR_NAME: no slot, its name is the
    // value) - an object, a string made, a call's result, a closure - with the ops that may take it: the frame holds the
    // reference it was made with until the first of them, and where that is a `return` or a push no release of it is left on
    // the way to say so (#2606, rc too). Whatever is not known to only read the value may take it.
    llvm::SmallVector<Kept> namedObjectsOf(mlir::FunctionOpInterface funcOp)
    {
        auto isOwn = compileOptions.memoryModel == MemoryModelOwn;
        llvm::SmallVector<Kept> objects;
        funcOp->walk([&](mlir::Operation *op) {
            if (op->getNumResults() != 1 || mlir::isa<mlir_ts::LoadOp>(op))
            {
                return;
            }

            auto value = op->getResult(0);
            mlir::Operation *from = op;
            mlir::Operation *nameRetain = nullptr;
            if (mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(op))
            {
                // (own: a result may be lent; ownership inference said whose it is)
                if (!op->hasAttr(isOwn ? OWN_FRESH_CALL_ATTR_NAME : OWNED_RESULT_NAMED_CALL_ATTR_NAME))
                {
                    return;
                }

                if (auto invokeOp = mlir::dyn_cast<mlir_ts::InvokeOp>(op))
                {
                    auto *normalDest = invokeOp.getNormalDest();
                    if (!normalDest->hasOneUse() || normalDest->getNumArguments() > 0)
                    {
                        return;
                    }

                    from = &normalDest->front();
                }
            }
            else if (!op->hasAttr(OWNED_RESULT_ATTR_NAME) || !op->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME))
            {
                return;
            }
            // (read of an interface's field in a `try`: there once its getter has not thrown)
            else if (auto edgeOp = mlir::dyn_cast<mlir_ts::AccessorUnwindEdgeOp>(op->getNextNode()))
            {
                auto *normalDest = edgeOp.getNormalDest();
                if (!normalDest->hasOneUse() || normalDest->getNumArguments() > 0)
                {
                    return;
                }

                from = &normalDest->front();
            }
            else if (auto newOp = mlir::dyn_cast<mlir_ts::NewOp>(op))
            {
                if (newOp.getStackAlloc().value_or(false))
                {
                    return;
                }
            }
            else if (!isOwn)
            {
                // rc: made with no count (OWNED_RESULT_ATTR_NAME), the name's is the first retain of it
                for (auto *next = op->getNextNode(); next && !nameRetain; next = next->getNextNode())
                {
                    if (llvm::is_contained(next->getOperands(), value))
                    {
                        if (!mlir::isa<mlir_ts::RetainOp>(next))
                        {
                            return;
                        }

                        nameRetain = next;
                    }
                }

                if (!nameRetain)
                {
                    return;
                }

                from = nameRetain;
            }

            llvm::SmallVector<mlir::Operation *> takers;
            llvm::SmallVector<mlir::Operation *> counted;
            takersOf(value, value, nameRetain, takers, counted);
            objects.push_back({value, takers, from, counted});
        });

        temporariesOf(funcOp, objects);
        if (isOwn)
        {
            yieldedObjectsOf(funcOp, objects);
        }

        return objects;
    }

    // ---- temporaries that wait for what takes them ----

    // Does `op` take `value` over, the count it was made with too: an array's element, a pushed one, what is stored, an
    // argument the callee keeps (own)? Not where rc's retains in front of it pay for it (but `nameRetain`, the first).
    bool consumes(mlir::Operation *op, mlir::Value value, mlir::Operation *nameRetain)
    {
        if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(op))
        {
            return storeOp.getValue() == value && storeOp.getReference() != value &&
                   (compileOptions.memoryModel == MemoryModelOwn || !paidByRetain(op, value, nameRetain));
        }

        if (mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::CreateArrayOp>(op))
        {
            return compileOptions.memoryModel == MemoryModelOwn || !paidByRetain(op, value, nameRetain);
        }

        return compileOptions.memoryModel == MemoryModelOwn &&
               mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(op) &&
               op->hasAttr(OWN_CALL_MOVES_ATTR_NAME) && touches(op, value);
    }

    // own: is `value`, what a branch gives a merge, made for it, or a constant?
    static bool isMadeHere(mlir::Value value, int depth = 0)
    {
        auto *op = value.getDefiningOp();
        if (!op)
        {
            return false;
        }

        if (op->hasAttr(OWNED_RESULT_ATTR_NAME))
        {
            return !op->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME);
        }

        if (auto castOp = mlir::dyn_cast<mlir_ts::CastOp>(op))
        {
            return depth < 8 && isMadeHere(castOp.getIn(), depth + 1);
        }

        return op->hasAttr(OWN_FRESH_TEMPORARY_ATTR_NAME) || mlir::isa<mlir_ts::CreateArrayOp>(op) ||
               op->hasTrait<mlir::OpTrait::ConstantLike>();
    }

    // What is made for a literal, a push or a call, with no name, waits for the elements after it: `[mk(1), f()]`,
    // `l.push(mk(1), f())`, own's `new K(mk(1), f())`. Nothing says the frame holds it - it is made, then taken - and where `f`
    // threw it was lost (#2693). Only what is surely taken over (consumes), by every op that may take it: one with a release
    // of its own is found by that.
    void temporariesOf(mlir::FunctionOpInterface funcOp, llvm::SmallVector<Kept> &objects)
    {
        // (the code of the pads is what is held at each call: of a longer literal none is given back)
        constexpr auto maxElements = 64;
        auto isOwn = compileOptions.memoryModel == MemoryModelOwn;
        llvm::SmallVector<mlir::Value> made;
        funcOp->walk([&](mlir::Operation *op) {
            for (auto &region : op->getRegions())
            {
                for (auto &block : region)
                {
                    if (!block.isEntryBlock() && !landingPadOf(&block))
                    {
                        made.append(block.args_begin(), block.args_end());
                    }
                }
            }

            if (op->getNumResults() != 1 || op->hasAttr(OWNED_RESULT_NAMED_ATTR_NAME) || op->hasAttr(OWNED_RESULT_NAMED_CALL_ATTR_NAME))
            {
                return;
            }

            auto isCall = mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(op);
            auto newOp = mlir::dyn_cast<mlir_ts::NewOp>(op);
            if (isCall ? !isOwn || op->hasAttr(OWN_FRESH_TEMPORARY_ATTR_NAME)
                       : mlir::isa<mlir_ts::CreateArrayOp>(op) ||
                             (op->hasAttr(OWNED_RESULT_ATTR_NAME) && !(newOp && newOp.getStackAlloc().value_or(false))))
            {
                made.push_back(op->getResult(0));
            }
        });

        MLIRTypeHelper mth(funcOp->getContext(), compileOptions);
        for (auto value : made)
        {
            if (value.use_empty() || !mth.ownsHeapMemory(value.getLoc(), value.getType()))
            {
                continue;
            }

            auto *op = value.getDefiningOp();
            auto merged = mlir::dyn_cast<mlir::BlockArgument>(value);
            auto *from = op ? op : &merged.getOwner()->front();
            if (merged && isOwn &&
                !llvm::all_of(merged.getOwner()->getPredecessors(), [&](mlir::Block *predecessor) {
                    auto branch = mlir::dyn_cast<mlir::BranchOpInterface>(predecessor->getTerminator());
                    if (!branch)
                    {
                        return false;
                    }

                    for (unsigned index = 0; index < predecessor->getNumSuccessors(); ++index)
                    {
                        if (predecessor->getSuccessor(index) == merged.getOwner())
                        {
                            auto given = branch.getSuccessorOperands(index)[merged.getArgNumber()];
                            if (!given || !isMadeHere(given))
                            {
                                return false;
                            }
                        }
                    }

                    return true;
                }))
            {
                continue;
            }

            // (an access of an interface's field in a `try`, by the edge behind it; any other value is there once it is made,
            // whatever call comes next)
            auto *edge = op ? op->getNextNode() : nullptr;
            auto *leads = edge && mlir::isa<mlir_ts::AccessorUnwindEdgeOp>(edge) ? edge : op;
            if (auto *normalDest = leads ? normalDestOf(leads) : nullptr)
            {
                if (!normalDest->hasOneUse() || normalDest->getNumArguments() > 0)
                {
                    continue;
                }

                from = &normalDest->front();
            }

            // rc: made with no count, the first retain of it is the one it is taken with
            mlir::Operation *nameRetain = nullptr;
            if (!isOwn)
            {
                llvm::SmallVector<mlir::Operation *> retains;
                llvm::copy_if(value.getUsers(), std::back_inserter(retains), [](mlir::Operation *user) { return mlir::isa<mlir_ts::RetainOp>(user); });
                auto countedWhenMade = !op || mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(op);
                if (retains.size() > (countedWhenMade ? 0 : 1))
                {
                    continue;
                }

                if (retains.size() == 1)
                {
                    nameRetain = retains.front();
                }
                else if (mlir::isa_and_nonnull<mlir_ts::CreateArrayOp>(op) || (op && !countedWhenMade && !op->hasAttr(OWNED_RESULT_CONSUMED_ATTR_NAME)))
                {
                    continue;
                }
            }

            llvm::SmallVector<mlir::Operation *> takers;
            llvm::SmallVector<mlir::Operation *> counted;
            llvm::DenseMap<mlir::Operation *, mlir::Value> takenAs;
            takersOf(value, value, nameRetain, takers, counted, &takenAs);
            if (takers.empty() || !counted.empty() || !llvm::all_of(takers, [&](mlir::Operation *taker) {
                    return taker->getNumOperands() <= maxElements && consumes(taker, takenAs.lookup(taker), nameRetain);
                }))
            {
                continue;
            }

            if (nameRetain)
            {
                // (an array is retained where it is taken: from the start, it is held all the way)
                if (nameRetain != op->getNextNode())
                {
                    nameRetain->moveAfter(op);
                }

                from = nameRetain;
            }

            objects.push_back({value, takers, from, counted});
        }
    }

    // own: a generator's local that is only yielded (`const r = mk(); f(); yield r;`) is a field its state does not own: the
    // `yield` takes the value out, and the call in between lost it on an exception. The frame holds it from the store on,
    // until a read of the field is taken.
    void yieldedObjectsOf(mlir::FunctionOpInterface funcOp, llvm::SmallVector<Kept> &objects)
    {
        llvm::SmallVector<mlir_ts::StoreOp> stores;
        llvm::SmallVector<mlir_ts::PropertyRefOp> fields;
        funcOp->walk([&](mlir_ts::PropertyRefOp fieldOp) {
            if (own_facts::isYieldedField(fieldOp.getResult()))
            {
                fields.push_back(fieldOp);
            }
        });

        for (auto fieldOp : fields)
        {
            for (auto *user : fieldOp->getUsers())
            {
                auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                if (!storeOp || storeOp.getReference() != fieldOp.getResult())
                {
                    continue;
                }

                // made here, or a merge of what is, for the field alone
                auto value = storeOp.getValue();
                auto *def = value.getDefiningOp();
                auto merged = mlir::dyn_cast<mlir::BlockArgument>(value);
                auto isMade = def ? mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(def) ||
                                        def->hasAttr(OWNED_RESULT_ATTR_NAME)
                                  : merged && !merged.getOwner()->isEntryBlock();
                // (a constructor's call is given it before)
                auto usedElsewhere = llvm::any_of(value.getUsers(), [&](mlir::Operation *other) {
                    return other != user && (other->getBlock() != user->getBlock() || !other->isBeforeInBlock(user));
                });
                if (!isMade || usedElsewhere)
                {
                    continue;
                }

                llvm::SmallVector<mlir::Operation *> takers;
                llvm::SmallVector<mlir::Operation *> counted;
                for (auto readField : fields)
                {
                    if (readField.getPosition() != fieldOp.getPosition())
                    {
                        continue;
                    }

                    for (auto *read : readField->getUsers())
                    {
                        if (mlir::isa<mlir_ts::LoadOp>(read))
                        {
                            takersOf(read->getResult(0), read->getResult(0), nullptr, takers, counted);
                        }
                        else if (read != user)
                        {
                            // (another store: what the field holds after it is not this value)
                            takers.push_back(read);
                        }
                    }
                }

                objects.push_back({value, takers, storeOp, counted});
            }
        }
    }

    // where what the frame holds until it is taken is another one: a local's declaration, what makes a value - in a loop,
    // each time round - or nowhere, for a parameter
    static llvm::SmallVector<mlir::Operation *> madeAgainAt(mlir::Value kept)
    {
        llvm::SmallVector<mlir::Operation *> made;
        if (auto *op = kept.getDefiningOp(); op && !op->hasAttr(OWN_KEPT_PARAM_ATTR_NAME))
        {
            made.push_back(op);
        }
        else if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(kept); argument && !argument.getOwner()->isEntryBlock())
        {
            // (a merge, made where its block is entered)
            made.push_back(&argument.getOwner()->front());
        }

        if (kept.getDefiningOp<mlir_ts::VariableOp>())
        {
            for (auto *user : kept.getUsers())
            {
                if (auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user); storeOp && storeOp.getReference() == kept)
                {
                    made.push_back(user);
                }
            }
        }

        return made;
    }

    // a local assigned again holds more than what it was declared with, which is what a slot of its own would (holdInSlot)
    static bool assignedAgain(mlir::Value kept)
    {
        return kept.getDefiningOp<mlir_ts::VariableOp>() && llvm::any_of(kept.getUsers(), [&](mlir::Operation *user) {
                   auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                   return storeOp && storeOp.getReference() == kept;
               });
    }

    // the release of it: of the slot, or of what a name is
    static mlir::Operation *releaseOfKept(mlir::OpBuilder &builder, mlir::Value kept)
    {
        return kept.getDefiningOp<mlir_ts::VariableOp>()
                   ? builder.create<mlir_ts::ReleaseSlotOp>(kept.getLoc(), kept).getOperation()
                   : builder.create<mlir_ts::ReleaseOp>(kept.getLoc(), kept).getOperation();
    }

    // ---- the ways a handler lets the exception go on ----

    // A handler that reads what the frame holds - a `finally` reading a local, its unwind copy -
    // keeps it (usedFrom), and so does every way out of it that lets the exception go on out of the
    // function: nothing gave the local back there. `const s = ...; try { f(); } finally { log(s); }`
    // lost `s` on every exception through it, and on every one a call in the finally threw.
    //
    // So where a pad's handler leaves the function by unwinding - a cleanup's end with nowhere
    // further to unwind to, a throw - the frame's own release of the value is copied in front of
    // it, when:
    // - every way into the pad is an invoke the value is held across: every normal path out of it
    //   releases the value, with nothing touching it on the way (releaseAfter), or a `throw` that holds it
    //   (heldAtThrow);
    // - the handler's code is entered by that pad only, and ends only so: no catch that ends - the
    //   exception taken, the frame going on - and no return;
    // - nothing in it touches the value or a name of it (a slot it is stored in): no release,
    //   retain or overwrite, and under own no call or store that may move it.
    // A value the handler does not read is the chained pad's (processFunction), not this.
    // `kept`: what the frame holds until one of the ops beside it takes it (keptParamsOf, namedObjectsOf), which may have
    // no release on the normal path to copy: held at an invoke none of them may have run before (#2606). Where that is not
    // so, or the handler is not such a one, it is given a slot of its own (holdInSlot), and is taken out of `kept` and
    // `resources`.
    // A landing pad's code, up to where it lets the exception go on or the code after it returns.
    struct PadCode
    {
        mlir::Block *pad;
        // the ways in: invokes and `throw`s, and the ends of cleanups that unwind on to it
        llvm::SmallVector<mlir::Operation *> invokes;
        llvm::SmallVector<mlir::Operation *> cleanupEnds;
        llvm::SetVector<mlir::Block *> blocks;
        llvm::SmallVector<mlir::Operation *> exits;
        llvm::DenseSet<mlir::Value> read;
        // entered by the pad only, through the ways in above, and left only by the exits
        bool closed = true;
    };

    // `nested`: an end that unwinds on to another pad is a way out, and that pad's code not part of this one's
    static void walkPad(PadCode &code, bool nested)
    {
        code.blocks.clear();
        code.exits.clear();
        code.closed = !code.pad->hasNoPredecessors();
        for (auto *pred : code.pad->getPredecessors())
        {
            auto *terminator = pred->getTerminator();
            if (unwindDestOf(terminator) == code.pad && normalDestOf(terminator) != code.pad)
            {
                if (!llvm::is_contained(code.invokes, terminator))
                {
                    code.invokes.push_back(terminator);
                }
            }
            else if (mlir::isa<mlir_ts::ThrowUnwindOp>(terminator))
            {
                code.invokes.push_back(terminator);
            }
            else if (nested && mlir::isa<mlir_ts::EndCleanupOp>(terminator))
            {
                if (!llvm::is_contained(code.cleanupEnds, terminator))
                {
                    code.cleanupEnds.push_back(terminator);
                }
            }
            else
            {
                code.closed = false;
            }
        }

        llvm::SmallVector<mlir::Block *> worklist{code.pad};
        while (!worklist.empty())
        {
            auto *block = worklist.pop_back_val();
            if (!code.blocks.insert(block))
            {
                continue;
            }

            // (a catch that ends: the exception taken, the frame going on. Not in a block that lets one go on: wasm ends the
            // clause an exception leaves there)
            auto *terminator = block->getTerminator();
            if (!mlir::isa<mlir_ts::EndCleanupOp>(terminator) &&
                llvm::any_of(*block, [](mlir::Operation &op) { return mlir::isa<mlir_ts::EndCatchOp>(op); }))
            {
                code.closed = false;
            }

            if (terminator->getNumSuccessors() == 0)
            {
                if (mlir::isa<mlir_ts::EndCleanupOp, mlir_ts::ThrowCallOp>(terminator))
                {
                    code.exits.push_back(terminator);
                }
                else if (!mlir::isa<mlir_ts::UnreachableOp>(terminator))
                {
                    code.closed = false;
                }
            }

            if (nested && mlir::isa<mlir_ts::EndCleanupOp>(terminator) && terminator->getNumSuccessors() == 1)
            {
                code.exits.push_back(terminator);
                continue;
            }

            if (auto *normalDest = normalDestOf(terminator); nested && normalDest)
            {
                worklist.push_back(normalDest);
                continue;
            }

            for (auto *successor : terminator->getSuccessors())
            {
                worklist.push_back(successor);
            }
        }

        // entered by the pad only
        for (auto *block : code.blocks)
        {
            if (block != code.pad &&
                llvm::any_of(block->getPredecessors(), [&](mlir::Block *pred) { return !code.blocks.contains(pred); }))
            {
                code.closed = false;
            }
        }
    }

    // The slot that holds what `kept` is until it is taken: filled where the value is made, emptied in front of each op that
    // may take it, so a release of it gives back exactly what the frame still holds, whatever way led there (#2608: an
    // object stored between two calls that throw, a `catch` that throws on).
    struct Holder
    {
        mlir::Value slot;
        // the release of it and the store that empties it, in no block: to copy
        mlir::Operation *release;
        mlir::Operation *empty;
        // what it holds
        Kept kept;
    };

    llvm::MapVector<mlir::Value, Holder> holders;

    void holdInSlot(mlir::FunctionOpInterface funcOp, const Kept &kept)
    {
        auto &[value, takers, from, counted] = kept;
        auto varOp = value.getDefiningOp<mlir_ts::VariableOp>();
        auto made = varOp ? varOp.getInitializer() : value;
        auto location = value.getLoc();

        auto &entryBlock = bodyStartOf(funcOp);
        mlir::OpBuilder builder(&entryBlock, entryBlock.begin());
        if (auto entryOp = mlir::dyn_cast<mlir_ts::EntryOp>(entryBlock.front()))
        {
            builder.setInsertionPointAfter(entryOp);
        }

        mlir::Value none = builder.create<mlir_ts::DefaultOp>(location, made.getType());
        mlir::Value slot = builder.create<mlir_ts::VariableOp>(location, mlir_ts::RefType::get(made.getType()), none,
                                                               builder.getBoolAttr(false), builder.getIndexAttr(0));
        if (from == value.getDefiningOp() || mlir::isa<mlir_ts::RetainOp>(from))
        {
            builder.setInsertionPointAfter(from);
        }
        else
        {
            builder.setInsertionPoint(from);
        }

        builder.create<mlir_ts::StoreOp>(location, made, slot);
        for (auto *taker : takers)
        {
            builder.setInsertionPoint(taker);
            builder.create<mlir_ts::StoreOp>(location, none, slot);
        }

        mlir::OpBuilder detached(funcOp->getContext());
        auto *release = detached.create<mlir_ts::ReleaseSlotOp>(location, slot).getOperation();
        auto *empty = detached.create<mlir_ts::StoreOp>(location, none, slot).getOperation();
        holders[value] = {slot, release, empty, kept};
    }

    void releaseAtUnwindExits(mlir::FunctionOpInterface funcOp, llvm::SmallVectorImpl<mlir::Value> &resources,
                              llvm::SmallVectorImpl<Kept> &kept)
    {
        auto &region = funcOp.getFunctionBody();
        mlir::DominanceInfo dominance(funcOp);

        llvm::DenseMap<mlir::Value, const Kept *> keptOf;

        // a resource's names, found once for it rather than once for each pad
        llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> aliasesCache;
        llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> namesCache;
        auto aliasesOfResource = [&](mlir::Value resource) -> llvm::SmallVector<mlir::Value> & {
            auto [it, inserted] = aliasesCache.try_emplace(resource);
            if (inserted)
            {
                auto *isKept = keptOf.lookup(resource);
                it->second = aliasesOf(resource, isKept ? isKept->apart() : llvm::SmallVector<mlir::Operation *>());
            }

            return it->second;
        };
        auto namesOfResource = [&](mlir::Value resource) -> llvm::SmallVector<mlir::Value> & {
            auto [it, inserted] = namesCache.try_emplace(resource);
            if (inserted)
            {
                auto *isKept = keptOf.lookup(resource);
                it->second = namesOf(resource, isKept ? isKept->apart() : llvm::SmallVector<mlir::Operation *>());
            }

            return it->second;
        };

        llvm::SmallVector<PadCode, 0> pads;
        for (auto &block : region)
        {
            if (!landingPadOf(&block))
            {
                continue;
            }

            auto &code = pads.emplace_back();
            code.pad = &block;
            walkPad(code, /*nested=*/false);
            if (!code.closed)
            {
                walkPad(code, /*nested=*/true);
            }

            // what the handler's ops read, once for the pad: a resource none of whose names it reads is the
            // chained pad's, and is passed over without walking the handler for it (each resource walked
            // every handler of the function, a function of thousands of calls - 1300 lines of `any`
            // arithmetic, binaryArithmeticControlFlowGraphNotTooLarge - took 8 minutes here under rc)
            for (auto *codeBlock : code.blocks)
            {
                for (auto &op : *codeBlock)
                {
                    op.walk([&](mlir::Operation *nested) { code.read.insert(nested->operand_begin(), nested->operand_end()); });
                }
            }
        }

        if (pads.empty())
        {
            return;
        }

        llvm::SmallVector<mlir::Value> held(resources.begin(), resources.end());
        for (auto &one : kept)
        {
            keptOf[one.value] = &one;
            if (!llvm::is_contained(resources, one.value))
            {
                held.push_back(one.value);
            }
        }

        // the releases to copy in, all found before any is: each the copy of a normal path's release of a resource of its
        // own, or one made for what is kept
        struct ExitRelease
        {
            mlir::Operation *exit;
            mlir::Operation *release;
            mlir::Value value;
        };

        llvm::SmallVector<ExitRelease> exitReleases;
        llvm::SmallVector<mlir::Value> toHold;
        for (auto resource : held)
        {
            auto &names = namesOfResource(resource);
            auto reads = [&](const PadCode &code) {
                return llvm::any_of(names, [&](mlir::Value name) { return code.read.contains(name); });
            };
            if (llvm::none_of(pads, reads))
            {
                continue;
            }

            auto &aliases = aliasesOfResource(resource);
            auto *isKept = keptOf.lookup(resource);
            auto *definingOp = resource.getDefiningOp();
            auto dominates = [&](mlir::Operation *op) {
                return isKept       ? isKept->heldAt(dominance, op)
                       : definingOp ? dominance.properlyDominates(definingOp, op)
                                    : dominance.dominates(resource.getParentBlock(), op->getBlock());
            };
            auto touchedIn = [&](const PadCode &code) {
                auto touched = false;
                for (auto *block : code.blocks)
                {
                    for (auto &op : *block)
                    {
                        op.walk([&](mlir::Operation *nested) {
                            touched |= (isKept && llvm::is_contained(isKept->takers, nested)) ||
                                       llvm::any_of(aliases, [&](mlir::Value alias) { return touches(nested, alias); });
                        });
                    }
                }

                return touched;
            };

            // Is the resource the frame's to give back at every way into the pad? `release`: one of the normal path
            mlir::Operation *release = nullptr;
            llvm::DenseMap<const PadCode *, bool> heldAtPads;
            std::function<bool(const PadCode &)> heldAtPad;
            // a way out of a handler that was entered with it, and left it alone
            auto heldInHandler = [&](mlir::Operation *op) {
                return llvm::any_of(pads, [&](const PadCode &code) {
                    return code.closed && code.blocks.contains(op->getBlock()) && heldAtPad(code) && !touchedIn(code);
                });
            };
            auto heldAtInvoke = [&](mlir::Operation *invoke) {
                if (!dominates(invoke) || (accessOf(invoke) != invoke &&
                                           (accessOf(invoke) == definingOp || touches(accessOf(invoke), resource))))
                {
                    return false;
                }

                auto thrown = mlir::isa<mlir_ts::ThrowUnwindOp>(invoke);
                if (thrown && throwsIt(invoke, names))
                {
                    return false;
                }

                if (auto *after = thrown ? heldAtThrow(invoke, resource, names) : releaseAfter(invoke, resource))
                {
                    release = release ? release : after;
                    return true;
                }

                if (isKept && llvm::none_of(isKept->takers, [&](mlir::Operation *taker) {
                        return taker == invoke || mayRunAfter(region, taker, invoke, madeAgainAt(resource));
                    }))
                {
                    return true;
                }

                return heldInHandler(invoke);
            };
            heldAtPad = [&](const PadCode &code) {
                auto [it, inserted] = heldAtPads.try_emplace(&code, false);
                if (!inserted)
                {
                    return it->second;
                }

                auto isHeld = llvm::all_of(code.invokes, heldAtInvoke) && llvm::all_of(code.cleanupEnds, heldInHandler);
                heldAtPads[&code] = isHeld;
                return isHeld;
            };

            auto firstOfResource = exitReleases.size();
            auto failed = false;
            for (auto &code : pads)
            {
                // read there, or the chained pad gives it back
                if (!reads(code) || code.exits.empty())
                {
                    continue;
                }

                if (!code.closed || touchedIn(code) || !llvm::all_of(code.exits, dominates) || !heldAtPad(code) ||
                    (!release && !isKept))
                {
                    failed = true;
                    continue;
                }

                for (auto *exit : code.exits)
                {
                    // unwinding on to code that uses it: that code's to give back
                    if (exit->getNumSuccessors() == 1 &&
                        llvm::any_of(names, [&](mlir::Value name) { return usedAgainFrom(exit->getSuccessor(0), name); }))
                    {
                        continue;
                    }

                    exitReleases.push_back({exit, release, resource});
                }
            }

            if (failed && isKept && !assignedAgain(resource))
            {
                exitReleases.resize(firstOfResource);
                toHold.push_back(resource);
            }
        }

        // what a slot holds: given back at every way out of the function, or on to code that does not use it, that a
        // handler reading it leads to
        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> heldExits;
        for (auto value : toHold)
        {
            auto &names = namesOfResource(value);
            llvm::SetVector<mlir::Block *> reached;
            for (auto &code : pads)
            {
                if (llvm::any_of(names, [&](mlir::Value name) { return code.read.contains(name); }))
                {
                    reached.insert(code.pad);
                }
            }

            for (size_t index = 0; index < reached.size(); ++index)
            {
                auto *terminator = reached[index]->getTerminator();
                reached.insert(terminator->successor_begin(), terminator->successor_end());
                if (!mlir::isa<mlir_ts::EndCleanupOp, mlir_ts::ThrowCallOp, mlir_ts::ThrowUnwindOp>(terminator) ||
                    llvm::any_of(terminator->getOperands(), [&](mlir::Value operand) { return llvm::is_contained(names, operand); }) ||
                    llvm::any_of(terminator->getSuccessors(), [&](mlir::Block *successor) {
                        return llvm::any_of(names, [&](mlir::Value name) { return usedAgainFrom(successor, name); });
                    }))
                {
                    continue;
                }

                heldExits.push_back({terminator, value});
            }
        }

        mlir::OpBuilder builder(funcOp->getContext());
        for (auto &[exit, release, value] : exitReleases)
        {
            builder.setInsertionPoint(exit);
            if (release)
            {
                builder.clone(*release);
            }
            else
            {
                releaseOfKept(builder, value);
            }
        }

        for (auto value : toHold)
        {
            auto *entry = llvm::find_if(kept, [&](const Kept &one) { return one.value == value; });
            holdInSlot(funcOp, *entry);
            kept.erase(entry);
            llvm::erase(resources, value);
        }

        for (auto &[exit, value] : heldExits)
        {
            auto &holder = holders[value];
            builder.setInsertionPoint(exit);
            builder.clone(*holder.release);
            builder.clone(*holder.empty);
        }
    }

    // ---- making the pads ----

    struct FunctionState
    {
        mlir::Value undefArray;
        int tryId = 0;
        // Linux: a pad an invoke unwinds to, split after its landing pad, and the rest of it
        llvm::DenseMap<mlir::Block *, mlir::Block *> restOf;
    };

    llvm::DenseMap<mlir::Block *, llvm::DenseSet<mlir::Value>> usedFromDest;

    void processFunction(mlir::ModuleOp module, mlir::FunctionOpInterface funcOp)
    {
        auto &region = funcOp.getFunctionBody();
        if (region.empty())
        {
            return;
        }

        // the releases in the function, by what they release
        llvm::SmallVector<mlir::Value> resources;
        llvm::DenseSet<mlir::Value> seen;
        llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Operation *>> valueReleasesOf;
        llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Operation *>> valueRetainsOf;
        funcOp->walk([&](mlir::Operation *op) {
            if (mlir::isa<mlir_ts::RetainOp>(op))
            {
                valueRetainsOf[op->getOperand(0)].push_back(op);
            }

            if (auto resource = resourceOf(op))
            {
                if (seen.insert(resource).second)
                {
                    resources.push_back(resource);
                }

                if (mlir::isa<mlir_ts::ReleaseOp>(op))
                {
                    valueReleasesOf[resource].push_back(op);
                }
            }
        });

        auto keptParams = keptParamsOf(funcOp);
        keptParams.append(namedObjectsOf(funcOp));
        // what a setter was given, and throws: owned by nothing once it does
        auto setterGiven = [&](mlir::Operation *call) {
            auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(accessOf(call));
            return storeOp && MLIRTypeHelper(funcOp->getContext(), compileOptions).ownsHeapMemory(storeOp.getLoc(), storeOp.getValue().getType())
                       ? storeOp.getValue()
                       : mlir::Value();
        };
        if (resources.empty() && keptParams.empty() &&
            !funcOp->walk([&](mlir_ts::StoreOp storeOp) {
                         return callMayThrow(storeOp) ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
                     }).wasInterrupted())
        {
            return;
        }

        holders.clear();
        auto holdersGone = llvm::make_scope_exit([&]() {
            for (auto &entry : holders)
            {
                entry.second.release->erase();
                entry.second.empty->erase();
            }

            holders.clear();
        });

        usedFromDest.clear();
        releaseAtUnwindExits(funcOp, resources, keptParams);

        Handlers handlers;
        findHandlers(region, handlers);

        llvm::SmallVector<Site> sites;
        for (auto &block : region)
        {
            for (auto &op : block)
            {
                if (mlir::isa<mlir_ts::SymbolCallInternalOp, mlir_ts::CallInternalOp, mlir_ts::InvokeOp>(op) &&
                    callMayThrow(&op))
                {
                    if (auto site = siteOf(&op, handlers))
                    {
                        sites.push_back(*site);
                    }
                }
                // (in a `try` the access ends its block with the edge to the handler)
                else if (mayCallInterfaceAccessor(&op) && callMayThrow(&op))
                {
                    auto *edgeOp = op.getNextNode();
                    if (auto site = siteOf(mlir::isa<mlir_ts::AccessorUnwindEdgeOp>(edgeOp) ? edgeOp : &op, handlers))
                    {
                        sites.push_back(*site);
                    }
                }
                // a `throw` into a handler of this function that has nothing more to do with what is held there: given
                // back in front of it. (The front end's own releases there are of the locals' slots, and of an
                // exception that leaves the function)
                else if (mlir::isa<mlir_ts::ThrowUnwindOp>(op))
                {
                    sites.push_back({&op, op.getSuccessor(0), 0});
                }
            }
        }

        if (sites.empty())
        {
            return;
        }

        usedFromDest.clear();
        mlir::DominanceInfo dominance(funcOp);
        FunctionState state;

        struct Plan
        {
            Site site;
            llvm::SmallVector<mlir::Operation *> releases;
        };

        // asked of each pair of a call and a resource, answered once: a resource's names (namesOf) and whether a
        // release is the giving-up half of an overwrite (isHandOver, a walk on through its block). Nothing is
        // changed until every plan is made
        llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> aliasesCache;
        // (a slot made above for what is kept until it is taken, holdInSlot, gives back that alone: no name of another
        // resource the same value is held by)
        llvm::SmallVector<mlir::Operation *> intoHolders;
        for (auto &entry : holders)
        {
            llvm::copy_if(entry.second.slot.getUsers(), std::back_inserter(intoHolders),
                          [](mlir::Operation *user) { return mlir::isa<mlir_ts::StoreOp>(user); });
        }

        auto namesOfResource = [&](mlir::Value resource) -> llvm::SmallVector<mlir::Value> & {
            auto found = aliasesCache.find(resource);
            if (found == aliasesCache.end())
            {
                found = aliasesCache.try_emplace(resource, namesOf(resource, intoHolders)).first;
            }

            return found->second;
        };
        // ...and what is kept until it is taken goes by, before that
        llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> keptNamesCache;
        auto namesOfKept = [&](const Kept &kept) -> llvm::SmallVector<mlir::Value> & {
            auto found = keptNamesCache.find(kept.value);
            if (found == keptNamesCache.end())
            {
                found = keptNamesCache.try_emplace(kept.value, namesOf(kept.value, kept.apart())).first;
            }

            return found->second;
        };
        llvm::DenseMap<mlir::Operation *, bool> handOverCache;
        auto handOver = [&](mlir::Operation *release) {
            auto [it, inserted] = handOverCache.try_emplace(release, false);
            if (inserted)
            {
                it->second = isHandOver(release);
            }

            return it->second;
        };

        llvm::DenseMap<mlir::Value, mlir::Operation *> keptReleases;
        // the releases of what setters were given, in no block: to copy
        llvm::SmallVector<mlir::Operation *> givenReleases;
        auto keptReleasesGone = llvm::make_scope_exit([&]() {
            llvm::for_each(givenReleases, [](mlir::Operation *release) { release->erase(); });
            for (auto &entry : keptReleases)
            {
                entry.second->erase();
            }
        });

        llvm::SmallVector<Plan> plans;
        for (auto &site : sites)
        {
            Plan plan{site, {}};
            auto thrown = mlir::isa<mlir_ts::ThrowUnwindOp>(site.call);
            for (auto resource : resources)
            {
                auto *definingOp = resource.getDefiningOp();
                auto available = definingOp ? dominance.properlyDominates(definingOp, site.call)
                                            : dominance.dominates(resource.getParentBlock(), site.call->getBlock());
                if (!available || (accessOf(site.call) != site.call && accessOf(site.call) == definingOp))
                {
                    continue;
                }

                // given back already on the way to the call: a release of the value (not of a slot, nor the
                // giving-up half of an overwrite) that every path from the value to the call passes - rc releases a
                // temporary right after its last use. Nothing is owed for it; and walking on from the call for a
                // release that is not there went to the end of the function, for each pair. In a loop, the one
                // found going round again would be of the next turn's value, given back twice. (Held twice and given
                // back once - a field's value asked what it is, then read, with a call that throws between, #2678 - one is owed)
                auto onTheWay = [&](mlir::Operation *op) {
                    return dominance.properlyDominates(op, site.call) &&
                           (!definingOp || dominance.properlyDominates(definingOp, op));
                };
                if (auto found = valueReleasesOf.find(resource); found != valueReleasesOf.end())
                {
                    auto givenBack = llvm::count_if(
                        found->second, [&](mlir::Operation *release) { return onTheWay(release) && !handOver(release); });
                    if (givenBack > 0)
                    {
                        auto retains = valueRetainsOf.find(resource);
                        if (retains == valueRetainsOf.end() || llvm::count_if(retains->second, onTheWay) <= givenBack)
                        {
                            continue;
                        }
                    }
                }

                // the handler an invoke unwinds to now must have nothing more to do with it: the
                // pad gives it back for good
                if (site.dest && leftToHandler(site.dest, namesOfResource(resource)))
                {
                    continue;
                }

                if (thrown && throwsIt(site.call, namesOfResource(resource)))
                {
                    continue;
                }

                if (auto *release = thrown ? heldAtThrow(site.call, resource, namesOfResource(resource)) : releaseAfter(site.call, resource))
                {
                    plan.releases.push_back(release);
                }
            }

            // a kept parameter the call may throw before the move of (`check(c.n); this.items.push(c);`): the frame
            // still holds it there, and the exception would take the frame out with it (TSLANG 209). Not where the
            // call is the move, nor where a move may have run before, nor where the handler the call unwinds to may use
            // it again. A call given it that is not the move borrows it (`checkC(c); this.items.push(c);`)
            for (auto &keptParam : keptParams)
            {
                // (named, not a structured binding: a lambda captures none of those in C++17, GCC 15 refuses it)
                auto slot = keptParam.value;
                auto &takers = keptParam.takers;
                auto *from = keptParam.from;
                // (nothing to give back yet where the call makes the parameter's default: `constructor(private m = new
                // Map<K, V>())`, whose slot is made after it, #1756)
                if (!(dominance.properlyDominates(from, site.call) || (from == site.call && slot.getDefiningOp() != from)))
                {
                    continue;
                }

                if (llvm::any_of(plan.releases, [&](mlir::Operation *release) { return resourceOf(release) == slot; }) ||
                    llvm::is_contained(takers, site.call) || (thrown && throwsIt(site.call, namesOfKept(keptParam))) ||
                    llvm::any_of(takers,
                                 [&](mlir::Operation *taker) {
                                     return mayRunAfter(region, taker, site.call, madeAgainAt(slot));
                                 }) ||
                    (site.dest && llvm::any_of(namesOfKept(keptParam), [&](mlir::Value alias) {
                         return usedAgainFrom(site.dest, alias);
                     })))
                {
                    continue;
                }

                auto &release = keptReleases[slot];
                if (!release)
                {
                    // a release to copy into the pad, in no block: what the pad runs, never this function
                    mlir::OpBuilder detached(funcOp->getContext());
                    release = releaseOfKept(detached, slot);
                }

                plan.releases.push_back(release);
            }

            // what a slot holds until it is taken (holdInSlot): whatever is left of it there
            for (auto &[value, holder] : holders)
            {
                auto takers = holder.slot.getUsers();
                auto taken = llvm::any_of(takers, [&](mlir::Operation *user) {
                    auto storeOp = mlir::dyn_cast<mlir_ts::StoreOp>(user);
                    return storeOp && storeOp->getBlock() && storeOp.getValue().getDefiningOp<mlir_ts::DefaultOp>() &&
                           dominance.properlyDominates(user, site.call);
                });
                if (taken || !holder.kept.heldAt(dominance, site.call) ||
                    (thrown && throwsIt(site.call, namesOfKept(holder.kept))) ||
                    (site.dest && llvm::any_of(namesOfKept(holder.kept), [&](mlir::Value name) {
                         return usedAgainFrom(site.dest, name);
                     })))
                {
                    continue;
                }

                plan.releases.push_back(holder.release);
                plan.releases.push_back(holder.empty);
            }

            // The object a `new` just made, given to its constructor, which throws (`using r = new Boom(true)`, a
            // constructor with a `throw`): nothing has it yet - the local it is for is stored only once the
            // constructor returns - so nothing gave it back (rc and own leaked it). The pad does. Not where the
            // handler the call unwinds to uses the object itself (it cannot reach it but through that local).
            if (auto object = constructedObject(site.call);
                object && !holders.count(object) &&
                !llvm::any_of(plan.releases, [&](mlir::Operation *release) { return resourceOf(release) == object; }) &&
                !(site.dest && usedAgainFrom(site.dest, object)))
            {
                auto &release = keptReleases[object];
                if (!release)
                {
                    mlir::OpBuilder detached(funcOp->getContext());
                    release = detached.create<mlir_ts::ReleaseOp>(object.getLoc(), object);
                }

                plan.releases.push_back(release);
            }

            // the value a setter was given is the store's once the store is done: a setter that throws leaves it to nobody
            // (not a release `givenBackBefore` may take for the frame's own)
            if (auto given = setterGiven(site.call))
            {
                mlir::OpBuilder detached(funcOp->getContext());
                givenReleases.push_back(detached.create<mlir_ts::ReleaseOp>(given.getLoc(), given));
                plan.releases.push_back(givenReleases.back());
            }

            if (!plan.releases.empty())
            {
                plans.push_back(std::move(plan));
            }
        }

        // A `finally` that does not read what the frame holds is entered by a pad that gave it back: a call in it that
        // throws too gives back nothing more (`try { f(); } finally { g(); }`). A release found on the normal path says
        // so by not being there; one of what is only taken later (keptParamsOf, namedObjectsOf) does not
        llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Block *>> givenBackBefore;
        for (auto &plan : plans)
        {
            for (auto *release : plan.releases)
            {
                if (plan.site.dest && resourceOf(release) && !llvm::is_contained(givenReleases, release))
                {
                    givenBackBefore[resourceOf(release)].push_back(plan.site.dest);
                }
            }
        }

        for (auto &plan : plans)
        {
            llvm::erase_if(plan.releases, [&](mlir::Operation *release) {
                auto value = resourceOf(release);
                return value && keptReleases.lookup(value) == release &&
                       llvm::any_of(givenBackBefore[value], [&](mlir::Block *dest) {
                           return mayRunAfter(region, &dest->front(), plan.site.call, madeAgainAt(value));
                       });
            });
        }

        llvm::erase_if(plans, [](const Plan &plan) { return plan.releases.empty(); });

        for (auto &plan : plans)
        {
            if (mlir::isa<mlir_ts::ThrowUnwindOp>(plan.site.call))
            {
                mlir::OpBuilder builder(plan.site.call);
                for (auto *release : plan.releases)
                {
                    builder.clone(*release);
                }
            }
            else if (plan.site.dest)
            {
                chainPad(module, funcOp, state, plan.site, plan.releases);
            }
            else
            {
                makePad(module, funcOp, state, plan.site, plan.releases);
            }
        }
    }

    // the cleanup marker of a cleanup pad (see TryOpLowering): an array-typed operand, made once
    // in the entry block; and on Linux the try the pads are ItaniumEndCatchPass's for, entered at
    // the function's start
    void prepareFunction(mlir::ModuleOp module, mlir::FunctionOpInterface funcOp, FunctionState &state, mlir::Location location)
    {
        if (state.undefArray)
        {
            return;
        }

        mlir::OpBuilder builder(funcOp->getContext());
        MLIRTypeHelper mth(funcOp->getContext(), compileOptions);

        auto &entryBlock = bodyStartOf(funcOp);
        builder.setInsertionPointToStart(&entryBlock);
        if (auto entryOp = mlir::dyn_cast<mlir_ts::EntryOp>(entryBlock.front()))
        {
            builder.setInsertionPointAfter(entryOp);
        }

        auto arrTy = mth.getConstArrayValueType(mth.getOpaqueType(), 1);
        mlir::Value undefArray = builder.create<mlir_ts::UndefOp>(location, arrTy);
        auto nullVal = builder.create<mlir_ts::NullOp>(location, mth.getNullType());
        state.undefArray = builder.create<mlir_ts::InsertPropertyOp>(location, undefArray.getType(), nullVal, undefArray,
                                                                     MLIRHelper::getStructIndex(builder, 0));

        if (!compileOptions.isWindows)
        {
            state.tryId = nextTryId++;
            builder.create<mlir_ts::TryEntryOp>(location, builder.getI32IntegerAttr(state.tryId));
        }

        // (a coroutine's is given where it is lowered)
        if (auto tsFuncOp = mlir::dyn_cast<mlir_ts::FuncOp>(funcOp.getOperation()))
        {
            tsFuncOp.setPersonalityAttr(builder.getBoolAttr(true));
        }
    }

    // a cleanup pad: the releases, then the unwind goes on - to `dest` (Windows) or out of the
    // function
    mlir::Block *cleanupPad(mlir::ModuleOp module, mlir::FunctionOpInterface funcOp, FunctionState &state, mlir::Location location,
                            mlir::Block *after, mlir::Block *dest, int parentPadId, llvm::ArrayRef<mlir::Operation *> releases)
    {
        mlir::OpBuilder builder(funcOp->getContext());
        MLIRRTTIHelperVC rttih(builder, module, compileOptions);

        auto *padBlock = new mlir::Block();
        funcOp.getFunctionBody().getBlocks().insertAfter(after->getIterator(), padBlock);
        builder.setInsertionPointToStart(padBlock);
        auto landingPadOp = builder.create<mlir_ts::LandingPadOp>(location, rttih.getLandingPadType(), builder.getBoolAttr(true),
                                                                  mlir::ValueRange{state.undefArray});
        if (state.tryId)
        {
            landingPadOp->setAttr(ITANIUM_TRY_ID_ATTR_NAME, builder.getI32IntegerAttr(state.tryId));
        }

        if (parentPadId)
        {
            landingPadOp->setAttr(EH_PAD_PARENT_ATTR_NAME, builder.getI32IntegerAttr(parentPadId));
        }

        builder.create<mlir_ts::BeginCleanupOp>(location);
        for (auto *release : releases)
        {
            builder.clone(*release);
        }

        llvm::SmallVector<mlir::Block *> dests;
        if (dest)
        {
            dests.push_back(dest);
        }

        builder.create<mlir_ts::EndCleanupOp>(location, landingPadOp, dests);
        return padBlock;
    }

    // a plain call: it becomes an invoke into a cleanup pad that gives the releases back and lets
    // the exception go on out of the function
    void makePad(mlir::ModuleOp module, mlir::FunctionOpInterface funcOp, FunctionState &state, Site &site,
                 llvm::ArrayRef<mlir::Operation *> releases)
    {
        auto *call = site.call;
        auto location = call->getLoc();
        prepareFunction(module, funcOp, state, location);

        // the call's block, cut after it
        auto *callBlock = call->getBlock();
        auto *continuation = callBlock->splitBlock(call->getNextNode());

        auto *padBlock = cleanupPad(module, funcOp, state, location, continuation, nullptr, site.parentPadId, releases);

        // an access of an interface's field: its accessor is called by an invoke once lowered, which the edge leads here
        if (mayCallInterfaceAccessor(call))
        {
            auto edgeBuilder = mlir::OpBuilder::atBlockEnd(callBlock);
            edgeBuilder.create<mlir_ts::AccessorUnwindEdgeOp>(location, continuation, padBlock);
            return;
        }

        // the call becomes an invoke into it
        mlir::OpBuilder builder(call);
        mlir_ts::InvokeOp invokeOp;
        if (auto symbolCall = mlir::dyn_cast<mlir_ts::SymbolCallInternalOp>(call))
        {
            invokeOp = builder.create<mlir_ts::InvokeOp>(location, call->getResultTypes(), symbolCall.getCalleeAttr(),
                                                         symbolCall.getArgOperands(), continuation, mlir::ValueRange{}, padBlock,
                                                         mlir::ValueRange{});
        }
        else
        {
            invokeOp = builder.create<mlir_ts::InvokeOp>(location, call->getResultTypes(), call->getOperands(), continuation,
                                                         mlir::ValueRange{}, padBlock, mlir::ValueRange{});
        }

        for (auto attr : call->getAttrs())
        {
            if (!invokeOp->hasAttr(attr.getName()))
            {
                invokeOp->setAttr(attr.getName(), attr.getValue());
            }
        }

        call->replaceAllUsesWith(invokeOp->getResults());
        call->erase();
    }

    // An invoke: its unwind goes through the releases first, then on to the pad it went to.
    // Windows: a cleanup pad beside that one, whose cleanupret unwinds to it. Linux, where a
    // landing pad is reached only by an unwind edge: a copy of that pad's landing pad - the same
    // clauses, the same try - then the releases, then a branch into the rest of the pad, which
    // takes what the landing pad gave as an argument. Nothing is caught and thrown again, so it
    // does not depend on ItaniumEndCatchPass ending a catch.
    void chainPad(mlir::ModuleOp module, mlir::FunctionOpInterface funcOp, FunctionState &state, Site &site,
                  llvm::ArrayRef<mlir::Operation *> releases)
    {
        auto *invokeOp = site.call;
        auto location = invokeOp->getLoc();
        auto *dest = site.dest;

        if (compileOptions.isWindows)
        {
            prepareFunction(module, funcOp, state, location);
            auto *padBlock =
                cleanupPad(module, funcOp, state, location, invokeOp->getBlock(), dest, site.parentPadId, releases);
            invokeOp->setSuccessor(padBlock, 1);
            return;
        }

        auto destPadOp = landingPadOf(dest);
        mlir::OpBuilder builder(funcOp->getContext());

        auto *&rest = state.restOf[dest];
        if (!rest)
        {
            rest = dest->splitBlock(destPadOp->getNextNode());
            auto padValue = rest->addArgument(destPadOp.getType(), destPadOp.getLoc());
            builder.setInsertionPointToEnd(dest);
            auto branchOp = builder.create<mlir::cf::BranchOp>(destPadOp.getLoc(), rest, mlir::ValueRange{destPadOp});
            destPadOp.getResult().replaceAllUsesExcept(padValue, branchOp);
        }

        auto *padBlock = new mlir::Block();
        funcOp.getFunctionBody().getBlocks().insertAfter(invokeOp->getBlock()->getIterator(), padBlock);
        builder.setInsertionPointToStart(padBlock);
        auto *padCopy = builder.clone(*destPadOp);
        for (auto *release : releases)
        {
            builder.clone(*release);
        }

        builder.create<mlir::cf::BranchOp>(location, rest, padCopy->getResults());
        invokeOp->setSuccessor(padBlock, 1);
    }
};

} // namespace

#undef DEBUG_TYPE

std::unique_ptr<mlir::Pass> mlir_ts::createUnwindReleasePass(CompileOptions &compileOptions)
{
    return std::make_unique<UnwindReleasePass>(compileOptions);
}
