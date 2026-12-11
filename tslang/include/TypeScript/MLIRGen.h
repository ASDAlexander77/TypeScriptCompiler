#ifndef MLIR_TYPESCRIPT_MLIRGEN_H_
#define MLIR_TYPESCRIPT_MLIRGEN_H_

#include <memory>
#include <string>

#include "TypeScript/DataStructs.h"

#include "llvm/Support/SourceMgr.h"

namespace mlir
{
class MLIRContext;
template <typename OpTy>
class OwningOpRef;
class ModuleOp;
} // namespace mlir

namespace llvm
{
class StringRef;
} // namespace llvm

namespace typescript
{

// `<stem>_<hash of the canonical path>`: the suffix of a module's exported marker symbols
// (`__tsmm_`, `__tsown_`, `__tsborrow_`), unique per source file.
::std::string moduleSymbolSuffix(llvm::StringRef filePath);

::std::string dumpFromSource(const llvm::StringRef &, const llvm::StringRef &);

mlir::OwningOpRef<mlir::ModuleOp> mlirGenFromMainSource(
    const mlir::MLIRContext &, const llvm::StringRef &, const llvm::SourceMgr &, CompileOptions &);

mlir::OwningOpRef<mlir::ModuleOp> mlirGenFromSource(
    const mlir::MLIRContext &, llvm::SMLoc &, const llvm::StringRef &, const llvm::SourceMgr &, CompileOptions &);

// The .ts modules a file's top-level `import ... from` / `export ... from` name, by canonical path, as compiling the
// file resolves them; no library, no ambient module, no file that is not there. Read from its text alone: an import
// it names some other way is not in it.
::std::vector<::std::string> directSourceImports(const mlir::MLIRContext &, const llvm::StringRef &, CompileOptions &);
// The own facts of objects (SHARED_LIB_OWN_OBJECT_FACTS texts, as CompileOptions::importedOwnFacts holds them) put on a
// module already generated, as generating it with them would have: the driver of a program build compiles the
// imports after the program's module is generated (tslang.cpp, compileImportedModules). The text replaces what the
// module was given: pass every fact, those given before included.
void addImportedOwnFactsToModule(mlir::ModuleOp module, llvm::StringRef factsText);

} // namespace typescript

#endif // MLIR_TYPESCRIPT_MLIRGEN_H_
