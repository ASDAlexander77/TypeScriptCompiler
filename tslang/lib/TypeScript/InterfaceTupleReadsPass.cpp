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
class InterfaceTupleReadsPass : public mlir::PassWrapper<InterfaceTupleReadsPass, mlir::OperationPass<mlir::ModuleOp>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InterfaceTupleReadsPass)

    llvm::StringRef getArgument() const final { return "ts-interface-tuple-reads"; }
    llvm::StringRef getDescription() const final { return "Read an element of an interface's tuple out of the tuple, not by its address"; }

    void runOnOperation() override
    {
        llvm::SmallVector<std::pair<mlir_ts::LoadOp, mlir_ts::LoadOp>> reads;
        getOperation().walk([&](mlir_ts::InterfaceSymbolRefOp slotOp) {
            auto slot = slotOp.getResult();
            auto refType = mlir::dyn_cast<mlir_ts::RefType>(slot.getType());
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

            collect(slot, whole, reads);
        });

        for (auto [read, whole] : reads)
        {
            replace(read, whole);
        }
    }

  private:
    // the reads of elements of the tuple at `reference`, and of tuples in it
    static void collect(mlir::Value reference, mlir_ts::LoadOp whole,
                        llvm::SmallVectorImpl<std::pair<mlir_ts::LoadOp, mlir_ts::LoadOp>> &reads)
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
                collect(elementOp, whole, reads);
            }
        }
    }

    static mlir::Type refElement(mlir_ts::PropertyRefOp elementOp)
    {
        return mlir::cast<mlir_ts::RefType>(elementOp.getType()).getElementType();
    }

    static void replace(mlir_ts::LoadOp read, mlir_ts::LoadOp whole)
    {
        llvm::SmallVector<mlir_ts::PropertyRefOp> path;
        for (auto reference = read.getReference(); reference != whole.getReference(); reference = path.back()->getOperand(0))
        {
            path.push_back(reference.getDefiningOp<mlir_ts::PropertyRefOp>());
        }

        mlir::OpBuilder builder(read);
        mlir::Value value = whole;
        for (auto elementOp : llvm::reverse(path))
        {
            value = builder.create<mlir_ts::ExtractPropertyOp>(read.getLoc(), refElement(elementOp), value,
                                                               builder.getDenseI64ArrayAttr({static_cast<int64_t>(elementOp.getPosition())}));
        }

        read.replaceAllUsesWith(value);
        read.erase();
        for (auto elementOp : path)
        {
            if (elementOp->use_empty())
            {
                elementOp.erase();
            }
        }
    }
};

} // namespace

std::unique_ptr<mlir::Pass> mlir_ts::createInterfaceTupleReadsPass()
{
    return std::make_unique<InterfaceTupleReadsPass>();
}
