#ifndef TYPESCRIPT_PROGRAM_CLASS_FACTS_H_
#define TYPESCRIPT_PROGRAM_CLASS_FACTS_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <memory>
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <string>
#include <utility>
#include <vector>

namespace mlir
{
namespace typescript
{

// For -mm=own's whole-program facts (plan own-whole-program-facts Task 3): the classes this module extends that it
// does not define - the base of a class whose `..instanceOf` it defines, when the base's is another module's - added
// to `extendedOutside` by full name; and every generic instance it extends (each module that uses one defines it). The driver of a program build collects them from every module, and each compile
// then takes every other class of its own as extended by no other module. False when the module defines a class
// whose storage it cannot find (its base is then unknown): the program is not closed.
bool collectClassesExtendedOutside(mlir::ModuleOp module, llvm::StringSet<> &extendedOutside);

// A method no virtual call of the program names leaves its class's vtable (#1339): its slot is made null, and nothing
// keeps the method - and what it calls - linked. MLIRGen records on each module what it knows
// (recordVirtualSlotFacts); the driver of a program build that sees every module collects the facts of all of them,
// then makes null in each the slots of a method no module's virtual call reads, in a vtable of a class every base of
// which a module of the program defines too and no module reads by name.
//
// A call reads the slot of its method's name in the vtable of each class an object of its receiver's class may be
// (#1451): that class, a class it extends or one extending it (a downcast), and, through a cast between classes
// neither extending the other (`const m: Motion = new Body()`, same members), the other class, as if it extended it.
struct VirtualSlotFacts
{
    // for each method name, the receivers' classes some module's virtual call reads a slot of that name by
    llvm::StringMap<llvm::StringSet<>> reads;
    // the classes some module reads by name
    llvm::StringSet<> readByName;
    // each class a module defines a vtable of, and its bases
    llvm::StringMap<llvm::SmallVector<std::string, 1>> classBases;
    // each class some module casts an object of to another class, and those classes
    llvm::StringMap<llvm::StringSet<>> castTo;
};

// The driver plans; a pass applies the plan once -mm=own is done with the module (createApplyUnreadVirtualSlotsPass,
// after ownership inference: own's signature pass reads the vtables to know what a virtual call may run).
//
// False when the module has no facts (they were not recorded): nothing may then be made null.
bool collectVirtualSlotFacts(mlir::ModuleOp module, VirtualSlotFacts &facts);
// for the modules of a program: marks on each vtable the slots no read reaches, of the classes the facts close, and on
// each module the functions those slots name that it defines and no other module refers to otherwise (a call
// `super.m()` of another module's base, a subclass's slot the plan keeps) - made private, so that an exported, or
// dllexport, one is not linked. Drops the facts. False (and nothing planned) when some module has no facts.
bool planUnreadVirtualSlotsOfProgram(llvm::ArrayRef<mlir::ModuleOp> modules);
// carries out the module's plan, if it has one
void applyUnreadVirtualSlots(mlir::ModuleOp module);
std::unique_ptr<mlir::Pass> createApplyUnreadVirtualSlotsPass();
// What one module says of its classes for classesReadElsewhere: those it reads by name, and each class it defines a
// member table of with every class it extends. Kept apart from the module: the JIT cache writes it in a file's manifest.
struct ModuleClassReads
{
    std::vector<std::string> readByName;
    std::vector<std::pair<std::string, std::vector<std::string>>> classBases;
};
// (before the facts are dropped; empty for a module with none)
ModuleClassReads collectModuleClassReads(mlir::ModuleOp module);
// For each module of a program, the classes it defines that extend one another module reads by name, while it reads
// neither them nor their bases so: an object of such a class, read as its base there, has its base's keys only (#2624:
// a class has its keys in its member table when its own module reads it by name). To be generated again with them as
// CompileOptions::classesReadByName; that can make it read more classes, so asked again until there are none.
std::vector<std::vector<std::string>> classesReadElsewhere(llvm::ArrayRef<const ModuleClassReads *> modules);

// The functions the module names and does not define, by symbol, added to `names`: declared in it, or named by a vtable.
// What another module of the program has to keep external.
void collectFunctionsUsedOutside(mlir::ModuleOp module, llvm::StringSet<> &names);
// Makes those functions public, ahead of the inliner and SymbolDCE: one of no `export` was erased once its callers in its own module
// were inlined (the constructor of a base that is not exported, #2628). `names` null: every function may be used
// outside (a module compiled for others to import).
std::unique_ptr<mlir::Pass> createKeepFunctionsUsedOutsidePass(std::shared_ptr<const llvm::StringSet<>> names);

// drops the facts, planning nothing (a module not of a closed program build)
void dropVirtualSlotFacts(mlir::ModuleOp module);

} // namespace typescript
} // namespace mlir

#endif // TYPESCRIPT_PROGRAM_CLASS_FACTS_H_
