#include "mlir/Pass/Pass.h"

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/Passes.h"
#include "TypeScript/Defines.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "pass"

namespace mlir_ts = mlir::typescript;

namespace
{

// `x.m[1]` of an `x: I` and an `m: [string, number]`: MLIRGen reads the whole tuple out of the interface's slot, and then the
// element by its address in the object. Where a getter fills the member the slot holds the accessors and no address, and the
// program crashed (#3120). The read of the whole tuple calls the getter: an element that is only read comes out of it.
//
// One that is written, `x.m[1] = 2`, needs the place, and is left as it is.
//
// A list is a reference, so `x.items.push(v)` is done on the list the read gives, held in a variable, as on what a class's getter
// gives: push and the like took the slot for the list's place.
class InterfaceTupleReadsPass : public mlir::PassWrapper<InterfaceTupleReadsPass, mlir::OperationPass<mlir::ModuleOp>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InterfaceTupleReadsPass)

    llvm::StringRef getArgument() const final { return "ts-interface-tuple-reads"; }
    llvm::StringRef getDescription() const final { return "Read an element of an interface's tuple out of the tuple, not by its address"; }

    void runOnOperation() override
    {
        llvm::SmallVector<std::pair<mlir_ts::LoadOp, mlir_ts::LoadOp>> reads;
        llvm::SmallVector<ListUse> lists;
        llvm::SmallVector<std::pair<mlir_ts::LoadOp, mlir_ts::LoadOp>> again;
        getOperation().walk([&](mlir_ts::InterfaceSymbolRefOp slotOp) {
            auto slot = slotOp.getResult();
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(slot.getType());
            readOnce(slotOp, again);
            if (refType && mlir::isa<mlir_ts::ArrayType>(refType.getElementType()))
            {
                collectOfList(slotOp, lists);
                return;
            }

            if (!refType || !mlir::isa<mlir_ts::TupleType>(refType.getElementType()))
            {
                return;
            }

            // made with the reference, right after it
            auto whole = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(slotOp->getNextNode());
            if (!whole || whole.getReference() != slot)
            {
                return;
            }

            collect(slot, whole, reads, lists);
        });

        for (auto [read, first] : again)
        {
            read.replaceAllUsesWith(first.getResult());
            read.erase();
        }

        for (auto [read, whole] : reads)
        {
            replace(read, whole);
        }

        for (auto [user, place, list] : lists)
        {
            mlir::OpBuilder builder(user);
            auto value = elementOf(builder, user->getLoc(), place, list);
            if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(value.getType()))
            {
                value = builder.create<mlir_ts::ValueOp>(user->getLoc(), optionalType.getElementType(), value);
            }

            auto variable = builder.create<mlir_ts::VariableOp>(user->getLoc(), mlir_ts::RefType::get(value.getType()), value);
            user->replaceUsesOfWith(place, variable);
        }
    }

  private:
    // an operation that takes the place of a list, in the slot or in the tuple there, and the read of what the slot has
    struct ListUse
    {
        mlir::Operation *user;
        mlir::Value place;
        mlir_ts::LoadOp whole;
    };

    // `for (const k in x.items)`, `x.items[0] = v`: one use of `x.items`, whose slot is read at each step: the getter was called each
    // time (#3125). Nothing is stored there, so what the first read gave is what each gives
    static void readOnce(mlir_ts::InterfaceSymbolRefOp slotOp, llvm::SmallVectorImpl<std::pair<mlir_ts::LoadOp, mlir_ts::LoadOp>> &again)
    {
        auto slot = slotOp.getResult();
        auto first = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(slotOp->getNextNode());
        if (!first || first.getReference() != slot || llvm::any_of(slot.getUsers(), [](auto *user) { return mlir::isa<mlir_ts::StoreOp>(user); }))
        {
            return;
        }

        auto valueType = first.getType();
        if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(valueType))
        {
            valueType = optionalType.getElementType();
        }

        if (!mlir::isa<mlir_ts::ArrayType, mlir_ts::TupleType>(valueType))
        {
            return;
        }

        for (auto *user : slot.getUsers())
        {
            if (auto read = mlir::dyn_cast<mlir_ts::LoadOp>(user); read && read != first && read.getType() == first.getType())
            {
                again.push_back({read, first});
            }
        }
    }

    // what changes the list at the slot
    static void collectOfList(mlir_ts::InterfaceSymbolRefOp slotOp, llvm::SmallVectorImpl<ListUse> &lists)
    {
        auto slot = slotOp.getResult();
        auto list = mlir::dyn_cast_or_null<mlir_ts::LoadOp>(slotOp->getNextNode());
        if (!list || list.getReference() != slot)
        {
            return;
        }

        addListUses(slot, list, lists);
    }

    // (`x.items = v` releases what the slot has and stores there: its lowering asks the slot)
    static bool changesList(mlir::Operation *op)
    {
        return mlir::isa<mlir_ts::ArrayPushOp, mlir_ts::ArrayPopOp, mlir_ts::ArrayUnshiftOp, mlir_ts::ArrayShiftOp, mlir_ts::ArraySpliceOp,
                         mlir_ts::SetLengthOfOp>(op);
    }

    static void addListUses(mlir::Value place, mlir_ts::LoadOp whole, llvm::SmallVectorImpl<ListUse> &lists)
    {
        for (auto *user : place.getUsers())
        {
            if (changesList(user) && llvm::none_of(lists, [&](auto &use) { return use.user == user; }))
            {
                lists.push_back({user, place, whole});
            }
        }
    }

    // the reads of elements of the tuple at `reference`, and of tuples in it
    static void collect(mlir::Value reference, mlir_ts::LoadOp whole,
                        llvm::SmallVectorImpl<std::pair<mlir_ts::LoadOp, mlir_ts::LoadOp>> &reads, llvm::SmallVectorImpl<ListUse> &lists)
    {
        for (auto *user : reference.getUsers())
        {
            auto elementOp = mlir::dyn_cast<mlir_ts::PropertyRefOp>(user);
            if (!elementOp || !mlir::isa<mlir_ts::RefType>(elementOp.getType()))
            {
                continue;
            }

            auto isRead = llvm::all_of(elementOp->getUsers(), [&](mlir::Operation *elementUser) {
                auto loadOp = mlir::dyn_cast<mlir_ts::LoadOp>(elementUser);
                return loadOp && loadOp.getType() == refElement(elementOp) &&
                       llvm::none_of(loadOp->getUsers(), [](mlir::Operation *valueUser) { return mlir::isa<mlir_ts::IncDecOp>(valueUser); });
            });
            if (isRead)
            {
                for (auto *elementUser : elementOp->getUsers())
                {
                    reads.push_back({mlir::cast<mlir_ts::LoadOp>(elementUser), whole});
                }
            }
            else if (mlir::isa<mlir_ts::TupleType>(refElement(elementOp)))
            {
                collect(elementOp, whole, reads, lists);
            }
            // (`x.pair[0].push(v)`)
            else if (mlir::isa<mlir_ts::ArrayType>(refElement(elementOp)) &&
                     llvm::none_of(elementOp->getUsers(), [](mlir::Operation *elementUser) { return mlir::isa<mlir_ts::StoreOp>(elementUser); }))
            {
                addListUses(elementOp, whole, lists);
            }
        }
    }

    static mlir::Type refElement(mlir_ts::PropertyRefOp elementOp)
    {
        return mlir::cast<mlir_ts::RefType>(elementOp.getType()).getElementType();
    }

    // the element at `reference` of the value `whole`
    static mlir::Value elementOf(mlir::OpBuilder &builder, mlir::Location location, mlir::Value reference, mlir_ts::LoadOp whole)
    {
        llvm::SmallVector<mlir_ts::PropertyRefOp> path;
        for (; reference != whole.getReference(); reference = path.back()->getOperand(0))
        {
            path.push_back(reference.getDefiningOp<mlir_ts::PropertyRefOp>());
        }

        mlir::Value value = whole;
        for (auto elementOp : llvm::reverse(path))
        {
            value = builder.create<mlir_ts::ExtractPropertyOp>(location, refElement(elementOp), value,
                                                               builder.getDenseI64ArrayAttr({static_cast<int64_t>(elementOp.getPosition())}));
        }

        return value;
    }

    // (the address is left: nothing reads it, and it is no access)
    static void replace(mlir_ts::LoadOp read, mlir_ts::LoadOp whole)
    {
        mlir::OpBuilder builder(read);
        read.replaceAllUsesWith(elementOf(builder, read.getLoc(), read.getReference(), whole));
        read.erase();
    }
};

} // namespace

std::unique_ptr<mlir::Pass> mlir_ts::createInterfaceTupleReadsPass()
{
    return std::make_unique<InterfaceTupleReadsPass>();
}
