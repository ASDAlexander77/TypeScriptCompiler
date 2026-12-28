#ifndef TSLANG_PROGRAMBUILD_H_
#define TSLANG_PROGRAMBUILD_H_

#include "TypeScript/DataStructs.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/SourceMgr.h"

#include <memory>
#include <string>
#include <vector>

// --emit=exe with its modules compiled at the same time (--jobs). The program, the messages, the exit code and the
// objects are those of the build that compiles them one after another (compileOneAfterAnother), which does what does not
// fit here: this says whether the options do. An import cycle is found on the way: buildProgram then turns to it itself.
//
// The exception is an error that ends the compiler where it stands, a fatal one of LLVM or a crash: it comes when its
// module gets there, so an earlier module's error that was not reached yet is not seen, nor any import's while the program
// itself is still generated (the order is not known until then), and it may come of a module that one after another would
// not compile, as an earlier one fails or the program does not have it (scanImports).
bool buildsInParallel(const CompileOptions &compileOptions);
int buildProgram(int argc, char **argv, const CompileOptions &compileOptions);

// What follows is in tslang.cpp, and the same for both.

// every --emit but the JIT with its cache
int compileOneAfterAnother(int argc, char **argv, CompileOptions compileOptions);

// A .ts module a program imports, in a context of its own; buildProgram has the program's own module in one too
struct GeneratedImport
{
    std::string import;
    // false: compiled beside other modules, the module uses the thread it is compiled on and no other
    bool contextThreads = true;
    std::unique_ptr<mlir::MLIRContext> context;
    std::unique_ptr<llvm::SourceMgr> sourceMgr;
    mlir::OwningOpRef<mlir::ModuleOp> module;
    CompileOptions options;
};

// The module of `entry.import`, made with `options`. `classesReadByName`: generated again, for the other modules that
// read these classes of it (generateReadElsewhere)
int generateModule(GeneratedImport &entry, CompileOptions options, const std::vector<std::string> &classesReadByName = {});
// ...as one the program imports
int generateImportedModule(GeneratedImport &entry, const CompileOptions &baseOptions,
                           const std::vector<std::string> &classesReadByName = {});

// Sets importsSharedLibrary, once the program's module is generated
void findSharedLibraries(mlir::ModuleOp module, CompileOptions &compileOptions);

// Generates again the modules at `places` of the program (0 its own, then the imports), each with its classes of
// `classesReadByName`, which has an entry for every module
using GenerateAgain =
    llvm::function_ref<int(llvm::ArrayRef<size_t> places, llvm::ArrayRef<std::vector<std::string>> classesReadByName)>;

// The steps that look at every module of the program, once all are generated and before the passes of any.
int runProgramSteps(mlir::OwningOpRef<mlir::ModuleOp> &module, CompileOptions &compileOptions,
                    std::vector<std::unique_ptr<GeneratedImport>> &generated, GenerateAgain generateAgain);

// What finishing a module gives: its object, the caller's to remove (removeModuleObject), and its declarations
struct FinishedModule
{
    std::string object;
    std::string declarations;
};

// The passes, LLVM and the object of one generated import, after prepareCodeGeneration. `imports`: the program's, each
// after those it imports. Its place in them says when its top-level code runs (constructorOrderOf).
int finishImportedModule(int argc, char **argv, GeneratedImport &entry, const std::vector<std::string> &imports,
                         FinishedModule &finished);
// ...of the program's own module, which has `imports` modules before it
int finishProgramModule(int argc, char **argv, GeneratedImport &entry, size_t imports, FinishedModule &finished);

// Removes an object made for the build: not one of --keep-objects
void removeModuleObject(llvm::StringRef object);
// ...but an Apple executable's debug information (--di) stays in the objects: the linker notes where they are, and a
// debugger or dsymutil reads them there
bool programNeedsObjects(const CompileOptions &compileOptions);

#endif // TSLANG_PROGRAMBUILD_H_
