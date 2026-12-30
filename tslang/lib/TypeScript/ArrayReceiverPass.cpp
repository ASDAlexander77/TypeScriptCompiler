// `a.push(f())` where `f` gives `a` another array (#2731): JavaScript reads `a` first, and the item goes into the array
// read. The operations that change an array take the place it is in, for an empty one has no block yet, and read it once
// the arguments are there: the item went into the new array.
//
// MLIRGen marks such an operation, and puts another before the arguments, right after the receiver's read: a push of no
// items, which gives an empty array its block (arrayReferenceOf). Here, first of all passes, it is seen whether
// something between the two may write the place. Then the array is read before the arguments, and changed through a
// place of its own; else the mark is dropped, and nothing is left of it.
//
// Not under -mm=own, where the array written over is let go of at once, and there is none left to push to.

#include "TypeScript/Defines.h"
#include "TypeScript/Passes.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir_ts = mlir::typescript;

namespace
{

class ArrayReceiverPass : public mlir::PassWrapper<ArrayReceiverPass, mlir::OperationPass<mlir::ModuleOp>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ArrayReceiverPass)

    explicit ArrayReceiverPass(bool isRefCounted) : isRefCounted(isRefCounted)
    {
    }

    ArrayReceiverPass(const ArrayReceiverPass &other) : PassWrapper(other), isRefCounted(other.isRefCounted)
    {
    }

    llvm::StringRef getArgument() const override
    {
        return "array-receiver";
    }

    void runOnOperation() override
    {
        // each change with the mark before its arguments: the last one of its place that no change after has taken
        // (`a.push(a.push(f()))`)
        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> changes;
        llvm::SmallVector<mlir::Operation *> marked;
        getOperation().walk([&](mlir::Operation *op) {
            if (op->hasAttr(ARRAY_RECEIVER_ATTR_NAME))
            {
                marked.push_back(op);
            }
        });
        if (marked.empty())
        {
            return;
        }

        llvm::SmallPtrSet<mlir::Operation *, 8> taken;
        auto isRead = [](mlir::Operation *op) {
            auto push = mlir::dyn_cast<mlir_ts::ArrayPushOp>(op);
            return push && push.getItems().empty();
        };
        for (auto [index, op] : llvm::enumerate(marked))
        {
            if (isRead(op))
            {
                continue;
            }

            for (auto before = index; before > 0; before--)
            {
                auto *read = marked[before - 1];
                if (isRead(read) && read->getBlock() == op->getBlock() && read->getOperand(0) == op->getOperand(0) &&
                    taken.insert(read).second)
                {
                    changes.push_back({read, op});
                    break;
                }
            }
        }

        findWrites();
        for (auto [read, change] : changes)
        {
            if (mayWriteBetween(read, change))
            {
                takeReadArray(read, change);
            }
        }

        for (auto *op : marked)
        {
            op->removeAttr(ARRAY_RECEIVER_ATTR_NAME);
        }

        // (one whose change was left out, as in a call that could not be made)
        for (auto *op : marked)
        {
            if (isRead(op) && !kept.contains(op))
            {
                op->erase();
            }
        }
    }

  private:
    // a write of an array to a place, in the function it is in
    struct Write
    {
        mlir_ts::StoreOp store;
        mlir::Operation *function;
    };

    void findWrites()
    {
        auto module = getOperation();
        module.walk([&](mlir_ts::StoreOp store) {
            if (!mlir::isa<mlir_ts::ArrayType>(store.getValue().getType()))
            {
                return;
            }

            auto function = store->getParentOfType<mlir_ts::FuncOp>();
            // a constructor's write to the object it makes: nothing has read that field yet
            if (function && function.getName().ends_with("." CONSTRUCTOR_NAME) && isFieldOfThis(store.getReference(), function))
            {
                return;
            }

            writes.push_back({store, function});
        });

        for (auto function : module.getOps<mlir_ts::FuncOp>())
        {
            Uses uses;
            usesOf(function.getOperation(), uses);
            usesOfFunction[function] = std::move(uses);
        }
    }

    static bool isFieldOfThis(mlir::Value place, mlir_ts::FuncOp function)
    {
        auto field = place.getDefiningOp<mlir_ts::PropertyRefOp>();
        auto load = field ? field.getObjectRef().getDefiningOp<mlir_ts::LoadOp>() : mlir_ts::LoadOp();
        auto *variable = load ? load.getReference().getDefiningOp() : nullptr;
        return variable && variable->getNumOperands() > 0 && !function.getBody().empty() &&
               variable->getOperand(0) == function.getBody().front().getArgument(0);
    }

    // the functions an operation names, called there or given to be; and whether it calls one it does not name
    struct Uses
    {
        llvm::SmallVector<mlir::Operation *> functions;
        // one of this module, perhaps
        bool callsUnknown = false;
        // one that is not in this module
        bool callsOutside = false;
    };

    void usesOf(mlir::Operation *root, Uses &uses)
    {
        root->walk([&](mlir::Operation *op) {
            if (op == root && mlir::isa<mlir_ts::FuncOp>(op))
            {
                return;
            }

            auto name = op->getName().getStringRef();
            if (name.contains("Virtual") || name.contains("Interface") || name.contains("Accessor") || name.contains("Await") ||
                name.contains("Yield") || name.contains("Extension"))
            {
                uses.callsUnknown = true;
            }

            if (auto call = mlir::dyn_cast<mlir::CallOpInterface>(op))
            {
                auto callee = call.getCallableForCallee();
                auto value = mlir::dyn_cast<mlir::Value>(callee);
                auto *from = value ? value.getDefiningOp() : nullptr;
                if (mlir::isa_and_nonnull<mlir_ts::GetMethodOp>(from))
                {
                    from = from->getOperand(0).getDefiningOp();
                }

                // (one read from a variable, given by a call: any whose name is taken)
                uses.callsUnknown |= value && !mlir::isa_and_nonnull<mlir_ts::SymbolRefOp, mlir_ts::ThisSymbolRefOp>(from);
            }

            for (auto attribute : op->getAttrs())
            {
                attribute.getValue().walk([&](mlir::SymbolRefAttr symbol) {
                    auto *function = symbols().lookup(symbol.getRootReference());
                    if (auto known = mlir::dyn_cast_or_null<mlir_ts::FuncOp>(function))
                    {
                        if (known.isExternal())
                        {
                            uses.callsOutside = true;
                        }
                        else
                        {
                            uses.functions.push_back(known);
                        }
                    }
                });
            }
        });
    }

    mlir::SymbolTable &symbols()
    {
        if (!symbolTable)
        {
            symbolTable = std::make_unique<mlir::SymbolTable>(getOperation());
        }

        return *symbolTable;
    }

    static mlir::Type storageOf(mlir::Value object)
    {
        auto type = object.getType();
        if (auto refType = mlir::dyn_cast<mlir_ts::RefType>(type))
        {
            type = refType.getElementType();
        }

        if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type))
        {
            type = classType.getStorageType();
        }

        return type;
    }

    // whether the place written may be the receiver's
    static bool maySame(mlir::Value written, mlir::Value place)
    {
        if (written == place)
        {
            return true;
        }

        if (written.getType() != place.getType())
        {
            return false;
        }

        auto *writtenOp = written.getDefiningOp();
        auto *placeOp = place.getDefiningOp();
        if (!writtenOp || !placeOp)
        {
            return true;
        }

        auto global = mlir::dyn_cast<mlir_ts::AddressOfOp>(placeOp);
        auto writtenGlobal = mlir::dyn_cast<mlir_ts::AddressOfOp>(writtenOp);
        if (global && writtenGlobal)
        {
            return global.getGlobalName() == writtenGlobal.getGlobalName();
        }

        auto field = mlir::dyn_cast<mlir_ts::PropertyRefOp>(placeOp);
        auto writtenField = mlir::dyn_cast<mlir_ts::PropertyRefOp>(writtenOp);
        if (field && writtenField)
        {
            return field.getPosition() == writtenField.getPosition() || storageOf(field.getObjectRef()) != storageOf(writtenField.getObjectRef());
        }

        // a variable is written by its name, and by a closure through the place it holds
        auto isLocal = [](mlir::Operation *op) { return mlir::isa<mlir_ts::VariableOp, mlir_ts::ParamOp, mlir_ts::ParamOptionalOp>(op); };
        if (isLocal(placeOp) && isLocal(writtenOp))
        {
            return false;
        }

        if ((global || isLocal(placeOp)) && (writtenField || writtenGlobal || isLocal(writtenOp)))
        {
            return false;
        }

        // (a variable's place read from a closure, an element, an interface's field: any of the type)
        return !(field && writtenGlobal) && !mlir::isa<mlir_ts::ElementRefOp>(global ? writtenOp : placeOp);
    }

    bool mayWriteBetween(mlir::Operation *read, mlir::Operation *change)
    {
        auto place = change->getOperand(0);
        Uses uses;
        auto isWritten = false;
        for (auto *op = read->getNextNode(); op != change && !isWritten; op = op->getNextNode())
        {
            usesOf(op, uses);
            op->walk([&](mlir_ts::StoreOp store) { isWritten |= maySame(store.getReference(), place); });
        }

        if (isWritten)
        {
            return true;
        }

        // a variable no closure holds is written here or nowhere
        auto *placeOp = place.getDefiningOp();
        if (placeOp && mlir::isa<mlir_ts::VariableOp, mlir_ts::ParamOp, mlir_ts::ParamOptionalOp>(placeOp))
        {
            auto captured = placeOp->getAttrOfType<mlir::BoolAttr>("captured");
            if (captured && !captured.getValue())
            {
                return false;
            }
        }

        llvm::SmallPtrSet<mlir::Operation *, 16> reached;
        llvm::SmallVector<mlir::Operation *> work(uses.functions);
        while (!work.empty())
        {
            auto *function = work.pop_back_val();
            if (!reached.insert(function).second)
            {
                continue;
            }

            auto &inner = usesOfFunction[function];
            uses.callsUnknown |= inner.callsUnknown;
            uses.callsOutside |= inner.callsOutside;
            work.append(inner.functions.begin(), inner.functions.end());
        }

        // what is not in this module may call back into it, and write what others may write
        auto isAny = uses.callsUnknown || uses.callsOutside;
        if (llvm::any_of(writes, [&](Write &write) {
                return (isAny || reached.contains(write.function)) && maySame(write.store.getReference(), place);
            }))
        {
            return true;
        }

        if (!uses.callsOutside)
        {
            return false;
        }

        // (a closure's place of a variable is written in this module)
        if (auto global = mlir::dyn_cast_or_null<mlir_ts::AddressOfOp>(placeOp))
        {
            auto globalOp = symbols().lookup<mlir_ts::GlobalOp>(global.getGlobalName());
            return !globalOp || globalOp.getLinkage() == mlir::LLVM::Linkage::External;
        }

        return mlir::isa_and_nonnull<mlir_ts::PropertyRefOp>(placeOp);
    }

    void takeReadArray(mlir::Operation *read, mlir::Operation *change)
    {
        kept.insert(read);
        auto loc = change->getLoc();
        auto place = change->getOperand(0);
        auto arrayType = mlir::cast<mlir_ts::RefType>(place.getType()).getElementType();
        mlir::OpBuilder builder(read);
        builder.setInsertionPointAfter(read);
        mlir::Value array = builder.create<mlir_ts::LoadOp>(loc, arrayType, place);
        // held while the arguments are made, which may let go of the last other reference
        if (isRefCounted)
        {
            builder.create<mlir_ts::RetainOp>(loc, array);
        }

        builder.setInsertionPoint(change);
        auto variable = builder.create<mlir_ts::VariableOp>(loc, place.getType(), array, builder.getBoolAttr(false), builder.getIndexAttr(0));
        change->setOperand(0, variable.getReference());
        if (isRefCounted)
        {
            builder.setInsertionPointAfter(change);
            builder.create<mlir_ts::ReleaseOp>(loc, array);
        }
    }

    bool isRefCounted;
    llvm::SmallVector<Write> writes;
    llvm::DenseMap<mlir::Operation *, Uses> usesOfFunction;
    llvm::SmallPtrSet<mlir::Operation *, 4> kept;
    std::unique_ptr<mlir::SymbolTable> symbolTable;
};

} // namespace

std::unique_ptr<mlir::Pass> mlir_ts::createArrayReceiverPass(bool isRefCounted)
{
    return std::make_unique<ArrayReceiverPass>(isRefCounted);
}
