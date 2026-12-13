// The classes a module extends that another module defines (see TypeScript/ProgramClassFacts.h).

#include "TypeScript/ProgramClassFacts.h"
#include "TypeScript/Defines.h"
#include "TypeScript/TypeScriptOps.h"

#include "llvm/ADT/DenseMap.h"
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

static void addNames(mlir::Attribute attr, llvm::StringSet<> &names)
{
    if (auto array = mlir::dyn_cast_or_null<mlir::ArrayAttr>(attr))
    {
        for (auto name : array.getAsRange<mlir::StringAttr>())
        {
            names.insert(name.getValue());
        }
    }
}

bool collectVirtualSlotFacts(mlir::ModuleOp module, VirtualSlotFacts &facts)
{
    auto reads = module->getAttr(VIRTUAL_SLOT_READS_ATTR_NAME);
    auto readByName = module->getAttr(VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME);
    if (!reads || !readByName)
    {
        return false;
    }

    addNames(reads, facts.reads);
    addNames(readByName, facts.readByName);
    for (auto globalOp : module.getOps<mlir_ts::GlobalOp>())
    {
        auto className = globalOp->getAttrOfType<mlir::StringAttr>(VIRTUAL_SLOT_CLASS_ATTR_NAME);
        auto bases = globalOp->getAttrOfType<mlir::ArrayAttr>(VIRTUAL_SLOT_BASES_ATTR_NAME);
        if (!className || !bases)
        {
            continue;
        }

        auto &entry = facts.classBases[className.getValue()];
        entry.clear();
        for (auto base : bases.getAsRange<mlir::StringAttr>())
        {
            entry.push_back(base.getValue().str());
        }
    }

    return true;
}

void dropVirtualSlotFacts(mlir::ModuleOp module)
{
    module->removeAttr(VIRTUAL_SLOT_READS_ATTR_NAME);
    module->removeAttr(VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME);
    for (auto globalOp : module.getOps<mlir_ts::GlobalOp>())
    {
        globalOp->removeAttr(VIRTUAL_SLOT_CLASS_ATTR_NAME);
        globalOp->removeAttr(VIRTUAL_SLOT_BASES_ATTR_NAME);
        globalOp->removeAttr(VIRTUAL_SLOT_METHODS_ATTR_NAME);
    }
}

void eraseUnreadVirtualSlots(mlir::ModuleOp module, const VirtualSlotFacts &facts, llvm::StringSet<> &unreadFuncs)
{
    // a class whose every slot reader the program's modules are: defined in one of them, as is each of its bases (a
    // library's base class has its slots read by the library's code), and read by name by none (an object of it
    // held as `any` is read through its member table, which names its methods)
    llvm::StringMap<bool> closed;
    std::function<bool(llvm::StringRef)> isClosed = [&](llvm::StringRef name) {
        auto found = closed.find(name);
        if (found != closed.end())
        {
            return found->second;
        }

        // (false while it is decided: a cycle closes nothing)
        closed[name] = false;
        auto bases = facts.classBases.find(name);
        auto result = bases != facts.classBases.end() && !facts.readByName.contains(name) &&
                      llvm::all_of(bases->second, [&](const std::string &base) { return isClosed(base); });
        closed[name] = result;
        return result;
    };

    auto context = module.getContext();
    mlir::OpBuilder builder(context);
    for (auto globalOp : module.getOps<mlir_ts::GlobalOp>())
    {
        auto className = globalOp->getAttrOfType<mlir::StringAttr>(VIRTUAL_SLOT_CLASS_ATTR_NAME);
        auto slots = globalOp->getAttrOfType<mlir::ArrayAttr>(VIRTUAL_SLOT_METHODS_ATTR_NAME);
        if (!className || !slots || !isClosed(className.getValue()))
        {
            continue;
        }

        llvm::DenseMap<int64_t, llvm::StringRef> unread;
        for (auto slot : slots.getAsRange<mlir::ArrayAttr>())
        {
            auto position = mlir::dyn_cast<mlir::IntegerAttr>(slot[0]);
            auto name = mlir::dyn_cast<mlir::StringAttr>(slot[1]);
            if (position && name && !facts.reads.contains(name.getValue()))
            {
                unread[position.getInt()] = name.getValue();
            }
        }

        if (unread.empty())
        {
            continue;
        }

        llvm::SmallVector<mlir_ts::InsertPropertyOp> insertOps;
        globalOp.walk([&](mlir_ts::InsertPropertyOp insertOp) {
            auto position = insertOp.getPosition();
            if (position.size() == 1 && unread.contains(position[0]))
            {
                insertOps.push_back(insertOp);
            }
        });

        for (auto insertOp : insertOps)
        {
            auto slotValue = insertOp.getValue();
            if (auto symbolRefOp = slotValue.getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                unreadFuncs.insert(symbolRefOp.getIdentifier());
            }

            auto location = insertOp.getLoc();
            builder.setInsertionPoint(insertOp);
            // through Opaque: a null function is no TypeScript value (as a vtable's slot of no method is made)
            mlir::Value nullValue = builder.create<mlir_ts::NullOp>(location, mlir_ts::NullType::get(context));
            nullValue = builder.create<mlir_ts::CastOp>(location, mlir_ts::OpaqueType::get(context), nullValue);
            nullValue = builder.create<mlir_ts::CastOp>(location, slotValue.getType(), nullValue);
            insertOp.getValueMutable().assign(nullValue);
            if (auto definingOp = slotValue.getDefiningOp(); definingOp && definingOp->use_empty())
            {
                definingOp->erase();
            }
        }
    }

    dropVirtualSlotFacts(module);
}

void collectSymbolsUsedElsewhere(mlir::ModuleOp module, llvm::StringSet<> &usedElsewhere)
{
    // every symbol reference of every op, its properties' (`ts.SymbolRef`'s identifier) as well as its attributes':
    // one to a function the module only declares, or to nothing in it, is to another module's
    llvm::StringMap<bool> definedHere;
    auto addUse = [&](mlir::SymbolRefAttr ref) {
        auto name = ref.getRootReference().getValue();
        auto found = definedHere.find(name);
        if (found == definedHere.end())
        {
            auto symbol = mlir::SymbolTable::lookupSymbolIn(module.getOperation(), ref.getRootReference());
            auto funcOp = mlir::dyn_cast_or_null<mlir_ts::FuncOp>(symbol);
            found = definedHere.insert({name, symbol && !(funcOp && funcOp.isDeclaration())}).first;
        }

        if (!found->second)
        {
            usedElsewhere.insert(name);
        }
    };
    module.walk([&](mlir::Operation *op) {
        op->getDiscardableAttrDictionary().walk([&](mlir::SymbolRefAttr ref) { addUse(ref); });
        if (auto properties = op->getPropertiesAsAttribute())
        {
            properties.walk([&](mlir::SymbolRefAttr ref) { addUse(ref); });
        }
    });
}

void privatizeUnreadFuncs(mlir::ModuleOp module, const llvm::StringSet<> &unreadFuncs,
                          const llvm::StringSet<> &usedElsewhere)
{
    auto context = module.getContext();
    for (auto &entry : unreadFuncs)
    {
        auto funcOp = module.lookupSymbol<mlir_ts::FuncOp>(entry.getKey());
        if (!funcOp || funcOp.isDeclaration() || usedElsewhere.contains(entry.getKey()))
        {
            continue;
        }

        funcOp.setPrivate();
        funcOp->setAttr("internal_linkage", mlir::UnitAttr::get(context));
        funcOp->removeAttr("export");
        funcOp->removeAttr(DLL_EXPORT);
    }
}

bool eraseUnreadVirtualSlotsOfProgram(llvm::ArrayRef<mlir::ModuleOp> modules)
{
    VirtualSlotFacts facts;
    for (auto module : modules)
    {
        if (!collectVirtualSlotFacts(module, facts))
        {
            return false;
        }
    }

    llvm::SmallVector<llvm::StringSet<>> unreadFuncs(modules.size());
    for (auto [index, module] : llvm::enumerate(modules))
    {
        eraseUnreadVirtualSlots(module, facts, unreadFuncs[index]);
    }

    llvm::StringSet<> usedElsewhere;
    for (auto module : modules)
    {
        collectSymbolsUsedElsewhere(module, usedElsewhere);
    }

    for (auto [index, module] : llvm::enumerate(modules))
    {
        privatizeUnreadFuncs(module, unreadFuncs[index], usedElsewhere);
    }

    return true;
}

} // namespace typescript
} // namespace mlir
