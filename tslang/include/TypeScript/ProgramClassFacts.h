#ifndef TYPESCRIPT_PROGRAM_CLASS_FACTS_H_
#define TYPESCRIPT_PROGRAM_CLASS_FACTS_H_

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <string>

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
// then makes null in each the slots of a method whose name no module's virtual call reads, in a vtable of a class
// every base of which a module of the program defines too and no module reads by name.
struct VirtualSlotFacts
{
    // the method names some module's virtual call reads a slot by
    llvm::StringSet<> reads;
    // the classes some module reads by name
    llvm::StringSet<> readByName;
    // each class a module defines a vtable of, and its bases
    llvm::StringMap<llvm::SmallVector<std::string, 1>> classBases;
};

// False when the module has no facts (they were not recorded): nothing may then be made null.
bool collectVirtualSlotFacts(mlir::ModuleOp module, VirtualSlotFacts &facts);
// makes null the slots no read names in the module's vtables of the classes `facts` closes, and drops the facts;
// `unreadFuncs` gets the functions the slots named
void eraseUnreadVirtualSlots(mlir::ModuleOp module, const VirtualSlotFacts &facts, llvm::StringSet<> &unreadFuncs);
// Once every module's slots are made null: the symbols the module refers to and does not define (a call
// `super.m()` of a base class of another module, a subclass's vtable naming a method it inherits)...
void collectSymbolsUsedElsewhere(mlir::ModuleOp module, llvm::StringSet<> &usedElsewhere);
// ...and each of `unreadFuncs` the module defines and no module uses made private, so that it - and what it calls -
// is not linked once nothing in the module calls it (exported, or dllexport, it was linked all the same)
void privatizeUnreadFuncs(mlir::ModuleOp module, const llvm::StringSet<> &unreadFuncs,
                          const llvm::StringSet<> &usedElsewhere);
// all of the above for the modules of a program: false (and nothing made null) when some module has no facts
bool eraseUnreadVirtualSlotsOfProgram(llvm::ArrayRef<mlir::ModuleOp> modules);
// drops the facts, making nothing null (a module not of a closed program build)
void dropVirtualSlotFacts(mlir::ModuleOp module);

} // namespace typescript
} // namespace mlir

#endif // TYPESCRIPT_PROGRAM_CLASS_FACTS_H_
