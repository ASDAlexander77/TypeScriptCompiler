#include "mlir/Pass/Pass.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/Passes.h"
#include "TypeScript/Defines.h"
#include "TypeScript/MLIRLogic/MLIRTypeHelper.h"

#include "StackEscapeFacts.h"

#include "llvm/ADT/SmallVector.h"

#include <string>

#define DEBUG_TYPE "borrowed-params"

namespace mlir_ts = mlir::typescript;

namespace
{

// What stack promotion knows of a parameter, told to LLVM (TSLANG_ISSUES 270). A parameter the body only
// borrows - nothing done with it lets it outlive the call, though the body may compare it - is LLVM's
// captures(address): LLVM then knows an object handed to the function stays the caller's alone, as a stack
// object stack promotion made because of that very fact. Without it LLVM, which infers nothing about a
// linkonce_odr definition (a generic class's method), took the object as escaped, and a load from it as
// possibly written by any store - one whose type tag it had dropped as it moved the load, say.
// The facts are the ones the module exports to importers, which trust no vtable: an attribute on a
// definition holds whoever calls it. "<arity>:<indexes>", so a function whose parameters change on the way to
// LLVM gets nothing.
class BorrowedParamsPass : public mlir::PassWrapper<BorrowedParamsPass, mlir::OperationPass<mlir::ModuleOp>>
{
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BorrowedParamsPass)

    void runOnOperation() override
    {
        auto module = getOperation();
        stack_escape::StackEscapeFacts facts(module, /*trustLocalVTables=*/false);

        mlir::Builder builder(module.getContext());
        module.walk([&](mlir_ts::FuncOp funcOp) {
            if (funcOp.isDeclaration())
            {
                return;
            }

            auto arity = funcOp.getBody().getNumArguments();
            if (arity != funcOp.getFunctionType().getNumInputs())
            {
                return;
            }

            std::string indexes;
            for (auto index : llvm::seq<unsigned>(0, arity))
            {
                if (facts.paramBorrowed(funcOp, index))
                {
                    indexes += (indexes.empty() ? "" : " ") + std::to_string(index);
                }
            }

            if (!indexes.empty())
            {
                funcOp->setAttr(BORROWED_PARAMS_ATTR_NAME, builder.getStringAttr(std::to_string(arity) + ":" + indexes));
            }
        });
    }
};

} // namespace

std::unique_ptr<mlir::Pass> mlir_ts::createBorrowedParamsPass()
{
    return std::make_unique<BorrowedParamsPass>();
}
