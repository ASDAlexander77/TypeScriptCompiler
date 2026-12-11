// The classes a module extends that another module defines (see TypeScript/ProgramClassFacts.h).

#include "TypeScript/ProgramClassFacts.h"
#include "TypeScript/TypeScriptOps.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"

#include <functional>

namespace mlir_ts = mlir::typescript;

namespace mlir
{
namespace typescript
{

bool collectClassesExtendedOutside(mlir::ModuleOp module, llvm::StringSet<> &extendedOutside)
{
    // the classes this module defines: each has its `<class>..instanceOf`, which only the defining module has a body of
    llvm::StringSet<> own;
    module.walk([&](mlir_ts::FuncOp funcOp) {
        auto name = funcOp.getSymName();
        if (!funcOp.isDeclaration() && name.ends_with("..instanceOf"))
        {
            own.insert(name.drop_back(llvm::StringRef("..instanceOf").size()));
        }
    });

    // every class storage a type in the module reaches
    llvm::StringMap<mlir_ts::ClassStorageType> storages;
    llvm::DenseSet<mlir::Type> seen;
    std::function<void(mlir::Type)> visit = [&](mlir::Type type) {
        if (!type || !seen.insert(type).second)
        {
            return;
        }

        if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type))
        {
            visit(classType.getStorageType());
            return;
        }

        if (auto storage = mlir::dyn_cast<mlir_ts::ClassStorageType>(type))
        {
            storages[storage.getName().getValue()] = storage;
            for (auto &field : storage.getFields())
            {
                visit(field.type);
            }
        }
    };
    module.walk([&](mlir::Operation *op) {
        if (auto funcOp = mlir::dyn_cast<mlir_ts::FuncOp>(op))
        {
            for (auto type : funcOp.getFunctionType().getInputs())
            {
                visit(type);
            }

            for (auto type : funcOp.getFunctionType().getResults())
            {
                visit(type);
            }
        }

        for (auto type : op->getResultTypes())
        {
            visit(type);
        }
    });

    auto known = true;
    for (auto &entry : own)
    {
        auto storage = storages.lookup(entry.getKey());
        if (!storage)
        {
            known = false;
            continue;
        }

        auto fields = storage.getFields();
        auto base = fields.empty() ? mlir_ts::ClassStorageType() : mlir::dyn_cast<mlir_ts::ClassStorageType>(fields.front().type);
        // (a generic class's instance is defined in every module that uses it, linkonce: whose its `..instanceOf` is
        // says nothing about where else it is extended, so it counts as extended from outside)
        if (base && (!own.contains(base.getName().getValue()) || base.getName().getValue().contains('<')))
        {
            extendedOutside.insert(base.getName().getValue());
        }
    }

    return known;
}

} // namespace typescript
} // namespace mlir
