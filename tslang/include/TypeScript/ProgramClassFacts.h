#ifndef TYPESCRIPT_PROGRAM_CLASS_FACTS_H_
#define TYPESCRIPT_PROGRAM_CLASS_FACTS_H_

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringSet.h"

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

} // namespace typescript
} // namespace mlir

#endif // TYPESCRIPT_PROGRAM_CLASS_FACTS_H_
