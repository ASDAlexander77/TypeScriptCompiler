#include "llvm/Support/DynamicLibrary.h"
#include "llvm/ADT/StringMap.h"

#include <cstdio>
#include <string>

//===----------------------------------------------------------------------===//
// Dynamic runtime API.
//===----------------------------------------------------------------------===//

namespace mlir
{
namespace runtime
{

// Named as the generated code calls them: Linux has no .def to rename an export, so the shared
// object's own name for a function is the one the JIT finds.
extern "C" int tslang_load_library_permanently(const char* fileName) { 
    return llvm::sys::DynamicLibrary::LoadLibraryPermanently(fileName); 
}

// A library `@dllimport("name")` names on a function
extern "C" int tslang_load_native_library(const char* fileName) {
    std::string error;
    if (llvm::sys::DynamicLibrary::LoadLibraryPermanently(fileName, &error))
    {
        fprintf(stderr, "tslang runtime: cannot load %s: %s\n", fileName, error.c_str());
        return 1;
    }

    return 0;
}

extern "C" void *tslang_search_for_address_of_symbol(const char* symbolName) {
    return llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(symbolName);
}

} // namespace runtime
} // namespace mlir


//===----------------------------------------------------------------------===//
// MLIR Runner (JitRunner) dynamic library integration.
//===----------------------------------------------------------------------===//

// NOLINTNEXTLINE(*-identifier-naming): externally called.
void init_dynamicruntime(llvm::StringMap<void *> &exportSymbols)
{
    auto exportSymbol = [&](llvm::StringRef name, auto ptr) {
        assert(exportSymbols.count(name) == 0 && "symbol already exists");
        exportSymbols[name] = reinterpret_cast<void *>(ptr);
    };

    exportSymbol("tslang_load_library_permanently", &mlir::runtime::tslang_load_library_permanently);
    exportSymbol("tslang_load_native_library", &mlir::runtime::tslang_load_native_library);
    exportSymbol("tslang_search_for_address_of_symbol", &mlir::runtime::tslang_search_for_address_of_symbol);
}

// NOLINTNEXTLINE(*-identifier-naming): externally called.
void destroy_dynamicruntime()
{
}
