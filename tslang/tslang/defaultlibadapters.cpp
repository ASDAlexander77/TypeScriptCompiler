#include "TypeScript/DataStructs.h"
#include "TypeScript/Defines.h"
#include "TypeScript/TypeScriptCompiler/Defines.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/TargetParser/Triple.h"

namespace cl = llvm::cl;

// The keys adapters of the default library's Error classes (`.any_keys_<hash><type>`: what reads an error held in an
// `any` by key), taken by a program from the static library it is linked with. A program that throws needs them, as what
// it throws may be caught as `any`, and generating them brought everything that makes text of an `any`, reads its
// keys and unboxes it: most of the code of a small program.

extern cl::opt<enum Action> emitAction;
extern cl::opt<enum DefaultLibAdapters> defaultLibAdapters;

llvm::Triple getLinkTargetTriple();
std::string getDefaultLibBinary(bool, const CompileOptions &, const llvm::Triple &);
std::string staticDefaultLibFactsFile(const std::string &);

// From TypeScript/ObjDumper.h, whose llvm/BinaryFormat/COFF.h collides with <windows.h> macros
namespace Dump
{
    std::vector<std::string> definedSymbols(llvm::StringRef);
}

// Called before the module is compiled, and before its options are copied for the modules it imports, which so decide
// the same way. A library with no marker of this compiler's version (SHARED_LIB_KEYS_CONTRACT), or none at all, is no
// error: the adapters are generated.
void readLibraryKeysAdapters(CompileOptions &compileOptions)
{
    // own makes no adapters; the library's change reference counts without atomic operations
    if (compileOptions.noDefaultLib || compileOptions.atomicRC || compileOptions.memoryModel == MemoryModelOwn ||
        defaultLibAdapters == DefaultLibAdaptersOff ||
        (defaultLibAdapters == DefaultLibAdaptersAuto && emitAction != Action::BuildExe))
    {
        return;
    }

    auto triple = getLinkTargetTriple();
    // a name in a 32-bit Windows object has a `_` in front
    auto prefixed = triple.isOSWindows() && triple.getArch() == llvm::Triple::x86;
    auto marker = SHARED_LIB_KEYS_CONTRACT + std::to_string(ANY_KEYS_CONTRACT_VERSION);

    std::set<std::string> adapters;
    auto hasMarker = false;
    for (auto &symbol : Dump::definedSymbols(staticDefaultLibFactsFile(getDefaultLibBinary(/*shared=*/false, compileOptions, triple))))
    {
        llvm::StringRef name(symbol);
        if (prefixed)
        {
            name.consume_front("_");
        }

        hasMarker |= name == marker;
        if (name.starts_with(".any_keys_"))
        {
            adapters.insert(name.str());
        }
    }

    if (hasMarker)
    {
        compileOptions.libraryKeysAdapters = std::move(adapters);
    }
}
