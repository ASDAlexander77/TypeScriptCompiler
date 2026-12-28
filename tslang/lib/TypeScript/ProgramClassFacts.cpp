// The classes a module extends that another module defines (see TypeScript/ProgramClassFacts.h).

#include "TypeScript/ProgramClassFacts.h"
#include "TypeScript/Defines.h"
#include "TypeScript/TypeScriptOps.h"

#include "mlir/Pass/Pass.h"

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

// the classes a value of `type` may be an object of: its own, or a union's, an optional's
static void addClassNames(mlir::Type type, llvm::SmallVectorImpl<llvm::StringRef> &names)
{
    if (auto classType = mlir::dyn_cast<mlir_ts::ClassType>(type))
    {
        names.push_back(classType.getName().getValue());
    }
    else if (auto optionalType = mlir::dyn_cast<mlir_ts::OptionalType>(type))
    {
        addClassNames(optionalType.getElementType(), names);
    }
    else if (auto unionType = mlir::dyn_cast<mlir_ts::UnionType>(type))
    {
        for (auto member : unionType.getTypes())
        {
            addClassNames(member, names);
        }
    }
}

bool collectVirtualSlotFacts(mlir::ModuleOp module, VirtualSlotFacts &facts)
{
    auto reads = mlir::dyn_cast_or_null<mlir::ArrayAttr>(module->getAttr(VIRTUAL_SLOT_READS_ATTR_NAME));
    auto readByName = module->getAttr(VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME);
    if (!reads || !readByName)
    {
        return false;
    }

    for (auto read : reads.getAsRange<mlir::ArrayAttr>())
    {
        auto className = read.size() == 2 ? mlir::dyn_cast<mlir::StringAttr>(read[0]) : mlir::StringAttr();
        auto methodName = read.size() == 2 ? mlir::dyn_cast<mlir::StringAttr>(read[1]) : mlir::StringAttr();
        if (!className || !methodName)
        {
            return false;
        }

        facts.reads[methodName.getValue()].insert(className.getValue());
    }

    addNames(readByName, facts.readByName);

    // an object of one class held as another neither extends (their members alike): a call through the other's
    // slot reads the object's own vtable
    module.walk([&](mlir_ts::CastOp castOp) {
        llvm::SmallVector<llvm::StringRef, 2> from;
        llvm::SmallVector<llvm::StringRef, 2> to;
        addClassNames(castOp.getIn().getType(), from);
        addClassNames(castOp.getRes().getType(), to);
        for (auto fromName : from)
        {
            for (auto toName : to)
            {
                if (fromName != toName)
                {
                    facts.castTo[fromName].insert(toName);
                }
            }
        }
    });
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

void collectFunctionsUsedOutside(mlir::ModuleOp module, llvm::StringSet<> &names)
{
    // (one walker: an attribute met again is not walked again)
    llvm::StringSet<> named;
    mlir::AttrTypeWalker walker;
    walker.addWalk([&](mlir::SymbolRefAttr symbol) { named.insert(symbol.getLeafReference().getValue()); });

    llvm::StringSet<> defined;
    module.walk([&](mlir::Operation *op) {
        walker.walk(op->getAttrDictionary());
        if (auto symbol = llvm::dyn_cast<mlir::SymbolOpInterface>(op))
        {
            // a function declared here may be called by what the passes make of a virtual call
            (symbol.isDeclaration() ? named : defined).insert(symbol.getName());
        }
    });

    for (auto &entry : named)
    {
        if (!defined.contains(entry.getKey()))
        {
            names.insert(entry.getKey());
        }
    }
}

ModuleClassReads collectModuleClassReads(mlir::ModuleOp module)
{
    ModuleClassReads result;
    if (auto readByName = module->getAttrOfType<mlir::ArrayAttr>(VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME))
    {
        for (auto name : readByName.getAsRange<mlir::StringAttr>())
        {
            result.readByName.push_back(name.getValue().str());
        }
    }

    for (auto globalOp : module.getOps<mlir_ts::GlobalOp>())
    {
        auto className = globalOp->getAttrOfType<mlir::StringAttr>(VIRTUAL_SLOT_CLASS_ATTR_NAME);
        auto bases = globalOp->getAttrOfType<mlir::ArrayAttr>(CLASS_ANCESTORS_ATTR_NAME);
        if (!className || !bases)
        {
            continue;
        }

        auto &entry = result.classBases.emplace_back(className.getValue().str(), std::vector<std::string>());
        for (auto base : bases.getAsRange<mlir::StringAttr>())
        {
            entry.second.push_back(base.getValue().str());
        }
    }

    return result;
}

std::vector<std::vector<std::string>> classesReadElsewhere(llvm::ArrayRef<const ModuleClassReads *> modules)
{
    llvm::StringMap<llvm::StringSet<>> bases;
    llvm::StringMap<size_t> readers;
    std::vector<llvm::StringSet<>> readHere(modules.size());
    for (auto [index, module] : llvm::enumerate(modules))
    {
        for (auto &name : module->readByName)
        {
            if (readHere[index].insert(name).second)
            {
                readers[name]++;
            }
        }

        for (auto &[name, itsBases] : module->classBases)
        {
            for (auto &base : itsBases)
            {
                bases[name].insert(base);
            }
        }
    }

    std::vector<std::vector<std::string>> result(modules.size());
    for (auto [index, module] : llvm::enumerate(modules))
    {
        for (auto &[name, itsBases] : module->classBases)
        {
            // the class, then every class it extends
            llvm::SmallVector<llvm::StringRef> pending{name};
            llvm::StringSet<> seen;
            auto here = false;
            auto elsewhere = false;
            while (!pending.empty() && !here)
            {
                auto current = pending.pop_back_val();
                if (!seen.insert(current).second)
                {
                    continue;
                }

                here = readHere[index].contains(current);
                elsewhere = elsewhere || (current != name && readers.contains(current));
                if (auto found = bases.find(current); found != bases.end())
                {
                    for (auto &base : found->second)
                    {
                        pending.push_back(base.getKey());
                    }
                }
            }

            if (elsewhere && !here)
            {
                result[index].push_back(name);
            }
        }
    }

    return result;
}

void dropVirtualSlotFacts(mlir::ModuleOp module)
{
    module->removeAttr(VIRTUAL_SLOT_READS_ATTR_NAME);
    module->removeAttr(VIRTUAL_SLOT_READ_BY_NAME_ATTR_NAME);
    for (auto globalOp : module.getOps<mlir_ts::GlobalOp>())
    {
        globalOp->removeAttr(VIRTUAL_SLOT_CLASS_ATTR_NAME);
        globalOp->removeAttr(VIRTUAL_SLOT_BASES_ATTR_NAME);
        globalOp->removeAttr(CLASS_ANCESTORS_ATTR_NAME);
        globalOp->removeAttr(VIRTUAL_SLOT_METHODS_ATTR_NAME);
    }
}

// Which slots of the program's vtables a call reads (VirtualSlotFacts): a slot of a class's vtable is read when a call
// reads its method's name with a receiver of a class an object of it may be held as, or be (a downcast): the class,
// those it extends or is cast to, again and again, and those extending it or cast to it, again and again.
class VirtualSlotReaders
{
  public:
    explicit VirtualSlotReaders(const VirtualSlotFacts &facts) : facts(facts)
    {
        for (auto &entry : facts.classBases)
        {
            for (auto &base : entry.second)
            {
                above[entry.getKey()].insert(base);
                below[base].insert(entry.getKey());
            }
        }

        for (auto &entry : facts.castTo)
        {
            for (auto &other : entry.second)
            {
                above[entry.getKey()].insert(other.getKey());
                below[other.getKey()].insert(entry.getKey());
            }
        }
    }

    bool isRead(llvm::StringRef className, llvm::StringRef methodName)
    {
        auto readers = facts.reads.find(methodName);
        if (readers == facts.reads.end())
        {
            return false;
        }

        auto &holders = holdersOf(className);
        return llvm::any_of(readers->second, [&](auto &reader) { return holders.contains(reader.getKey()); });
    }

  private:
    const llvm::StringSet<> &holdersOf(llvm::StringRef className)
    {
        auto found = holders.find(className);
        if (found != holders.end())
        {
            return found->second;
        }

        auto &result = holders[className];
        result.insert(className);
        for (auto *edges : {&above, &below})
        {
            llvm::SmallVector<llvm::StringRef> pending{className};
            llvm::StringSet<> seen;
            while (!pending.empty())
            {
                auto name = pending.pop_back_val();
                auto next = edges->find(name);
                if (next == edges->end())
                {
                    continue;
                }

                for (auto &other : next->second)
                {
                    if (seen.insert(other.getKey()).second)
                    {
                        result.insert(other.getKey());
                        pending.push_back(other.getKey());
                    }
                }
            }
        }

        return result;
    }

    const VirtualSlotFacts &facts;
    llvm::StringMap<llvm::StringSet<>> above;
    llvm::StringMap<llvm::StringSet<>> below;
    llvm::StringMap<llvm::StringSet<>> holders;
};

void planUnreadVirtualSlots(mlir::ModuleOp module, const VirtualSlotFacts &facts, VirtualSlotReaders &readers,
                            llvm::StringSet<> &unreadFuncs, llvm::DenseSet<mlir::Operation *> &unreadRefs)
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
        // ...nor is a generic class's instance closed: every module using it defines it (linkonce), a library built
        // before the program too, whose code may call a slot through it and get the program's copy
        auto bases = facts.classBases.find(name);
        auto result = !name.contains('<') && bases != facts.classBases.end() && !facts.readByName.contains(name) &&
                      llvm::all_of(bases->second, [&](const std::string &base) { return isClosed(base); });
        closed[name] = result;
        return result;
    };

    mlir::Builder builder(module.getContext());
    for (auto globalOp : module.getOps<mlir_ts::GlobalOp>())
    {
        auto className = globalOp->getAttrOfType<mlir::StringAttr>(VIRTUAL_SLOT_CLASS_ATTR_NAME);
        auto slots = globalOp->getAttrOfType<mlir::ArrayAttr>(VIRTUAL_SLOT_METHODS_ATTR_NAME);
        if (!className || !slots || !isClosed(className.getValue()))
        {
            continue;
        }

        llvm::SmallVector<int64_t> unread;
        for (auto slot : slots.getAsRange<mlir::ArrayAttr>())
        {
            auto position = mlir::dyn_cast<mlir::IntegerAttr>(slot[0]);
            auto name = mlir::dyn_cast<mlir::StringAttr>(slot[1]);
            if (position && name && !readers.isRead(className.getValue(), name.getValue()))
            {
                unread.push_back(position.getInt());
            }
        }

        if (unread.empty())
        {
            continue;
        }

        globalOp.walk([&](mlir_ts::InsertPropertyOp insertOp) {
            auto position = insertOp.getPosition();
            if (position.size() == 1 && llvm::is_contained(unread, position[0]))
            {
                if (auto symbolRefOp = insertOp.getValue().getDefiningOp<mlir_ts::SymbolRefOp>())
                {
                    unreadFuncs.insert(symbolRefOp.getIdentifier());
                    unreadRefs.insert(symbolRefOp);
                }
            }
        });

        globalOp->setAttr(VIRTUAL_SLOT_NULL_ATTR_NAME, builder.getDenseI64ArrayAttr(unread));
    }

    dropVirtualSlotFacts(module);
}

void collectSymbolsUsedElsewhere(mlir::ModuleOp module, llvm::StringSet<> &usedElsewhere,
                                 const llvm::DenseSet<mlir::Operation *> &unreadRefs)
{
    // every symbol reference of every op, its properties' (`ts.SymbolRef`'s identifier) as well as its attributes':
    // one to a function the module only declares, or to nothing in it, is to another module's - but not a slot's
    // the plan makes null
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
        if (unreadRefs.contains(op))
        {
            return;
        }

        op->getDiscardableAttrDictionary().walk([&](mlir::SymbolRefAttr ref) { addUse(ref); });
        if (auto properties = op->getPropertiesAsAttribute())
        {
            properties.walk([&](mlir::SymbolRefAttr ref) { addUse(ref); });
        }
    });
}

bool planUnreadVirtualSlotsOfProgram(llvm::ArrayRef<mlir::ModuleOp> modules)
{
    VirtualSlotFacts facts;
    for (auto module : modules)
    {
        if (!collectVirtualSlotFacts(module, facts))
        {
            for (auto other : modules)
            {
                dropVirtualSlotFacts(other);
            }

            return false;
        }
    }

    llvm::SmallVector<llvm::StringSet<>> unreadFuncs(modules.size());
    llvm::DenseSet<mlir::Operation *> unreadRefs;
    VirtualSlotReaders readers(facts);
    for (auto [index, module] : llvm::enumerate(modules))
    {
        planUnreadVirtualSlots(module, facts, readers, unreadFuncs[index], unreadRefs);
    }

    llvm::StringSet<> usedElsewhere;
    for (auto module : modules)
    {
        collectSymbolsUsedElsewhere(module, usedElsewhere, unreadRefs);
    }

    // a method no slot names once the plan is applied, and no other module refers to, is its module's alone
    for (size_t index = 0; index < modules.size(); ++index)
    {
        mlir::ModuleOp module = modules[index];
        llvm::SmallVector<mlir::Attribute> names;
        for (auto &entry : unreadFuncs[index])
        {
            auto funcOp = module.lookupSymbol<mlir_ts::FuncOp>(entry.getKey());
            if (funcOp && !funcOp.isDeclaration() && !usedElsewhere.contains(entry.getKey()))
            {
                names.push_back(mlir::StringAttr::get(module.getContext(), entry.getKey()));
            }
        }

        if (!names.empty())
        {
            module->setAttr(VIRTUAL_SLOT_PRIVATE_ATTR_NAME, mlir::ArrayAttr::get(module.getContext(), names));
        }
    }

    return true;
}

void applyUnreadVirtualSlots(mlir::ModuleOp module)
{
    auto context = module.getContext();
    mlir::OpBuilder builder(context);
    module.walk([&](mlir_ts::GlobalOp globalOp) {
        auto unread = globalOp->getAttrOfType<mlir::DenseI64ArrayAttr>(VIRTUAL_SLOT_NULL_ATTR_NAME);
        if (!unread)
        {
            return;
        }

        globalOp->removeAttr(VIRTUAL_SLOT_NULL_ATTR_NAME);
        llvm::SmallVector<mlir_ts::InsertPropertyOp> insertOps;
        globalOp.walk([&](mlir_ts::InsertPropertyOp insertOp) {
            auto position = insertOp.getPosition();
            if (position.size() == 1 && llvm::is_contained(unread.asArrayRef(), position[0]) &&
                insertOp.getValue().getDefiningOp<mlir_ts::SymbolRefOp>())
            {
                insertOps.push_back(insertOp);
            }
        });

        for (auto insertOp : insertOps)
        {
            auto slotValue = insertOp.getValue();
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
    });

    if (auto names = module->getAttrOfType<mlir::ArrayAttr>(VIRTUAL_SLOT_PRIVATE_ATTR_NAME))
    {
        module->removeAttr(VIRTUAL_SLOT_PRIVATE_ATTR_NAME);
        for (auto name : names.getAsRange<mlir::StringAttr>())
        {
            if (auto funcOp = module.lookupSymbol<mlir_ts::FuncOp>(name))
            {
                funcOp.setPrivate();
                funcOp->setAttr("internal_linkage", mlir::UnitAttr::get(context));
                funcOp->removeAttr("export");
                funcOp->removeAttr(DLL_EXPORT);
            }
        }
    }
}

namespace
{
struct ApplyUnreadVirtualSlotsPass
    : public mlir::PassWrapper<ApplyUnreadVirtualSlotsPass, mlir::OperationPass<mlir::ModuleOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ApplyUnreadVirtualSlotsPass)

    llvm::StringRef getArgument() const override
    {
        return "ts-apply-unread-virtual-slots";
    }

    void runOnOperation() override
    {
        applyUnreadVirtualSlots(getOperation());
    }
};

struct KeepFunctionsUsedOutsidePass
    : public mlir::PassWrapper<KeepFunctionsUsedOutsidePass, mlir::OperationPass<mlir::ModuleOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(KeepFunctionsUsedOutsidePass)

    KeepFunctionsUsedOutsidePass(std::shared_ptr<const llvm::StringSet<>> names) : names(std::move(names))
    {
    }

    llvm::StringRef getArgument() const override
    {
        return "ts-keep-functions-used-outside";
    }

    void runOnOperation() override
    {
        for (auto funcOp : getOperation().getOps<mlir_ts::FuncOp>())
        {
            // (each module that uses an instance of a generic has its own)
            if (funcOp.isPrivate() && !funcOp.isDeclaration() && !funcOp->hasAttr("specialization") &&
                !funcOp->hasAttr("internal_linkage") && (!names || names->contains(funcOp.getSymName())))
            {
                funcOp.setPublic();
            }
        }
    }

    std::shared_ptr<const llvm::StringSet<>> names;
};
} // namespace

std::unique_ptr<mlir::Pass> createKeepFunctionsUsedOutsidePass(std::shared_ptr<const llvm::StringSet<>> names)
{
    return std::make_unique<KeepFunctionsUsedOutsidePass>(std::move(names));
}

std::unique_ptr<mlir::Pass> createApplyUnreadVirtualSlotsPass()
{
    return std::make_unique<ApplyUnreadVirtualSlotsPass>();
}

} // namespace typescript
} // namespace mlir
