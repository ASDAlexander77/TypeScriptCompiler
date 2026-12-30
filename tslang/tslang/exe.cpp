#include "clang/Driver/Driver.h"
#include "TypeScript/TypeScriptLang/TextDiagnosticPrinter.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticIDs.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Driver/Compilation.h"
#include "clang/Options/Options.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/COFF.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Object/WindowsResource.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/Option/ArgList.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/WithColor.h"
#include "llvm/CodeGen/CommandFlags.h"

#include "TypeScript/DataStructs.h"
#include "TypeScript/TypeScriptCompiler/Defines.h"
#include "TypeScript/Defines.h"

#include "link.h"

#include <optional>

namespace cl = llvm::cl;

extern cl::opt<enum Action> emitAction;
extern cl::opt<std::string> outputFilename;
extern cl::opt<std::string> TargetTriple;
extern cl::opt<std::string> defaultlibpath;
extern cl::opt<std::string> gclibpath;
extern cl::opt<std::string> gcsharedlibpath;

// From TypeScript/ObjDumper.h, declared here as jit.cpp does, where that header's
// llvm/BinaryFormat/COFF.h collides with <windows.h> macros. This file does not include
// <windows.h>, so it can take the COFF machine constants from llvm/BinaryFormat/COFF.h itself.
namespace Dump
{
    bool containsGarbageCollector(llvm::StringRef);
    uint16_t coffMachine(llvm::StringRef);
    std::string coffMachineName(uint16_t);
}
extern cl::opt<std::string> llvmlibpath;
extern cl::opt<std::string> tslanglibpath;
extern cl::opt<std::string> emsdksysrootpath;
extern cl::opt<std::string> androidndkpath;
extern cl::opt<bool> enableOpt;
extern cl::list<std::string> libs;
extern cl::list<std::string> objs;
extern cl::opt<bool> verbose;
extern cl::opt<bool> processHeap;
extern cl::opt<std::string> clangResourceDir;

// The clang resource directory (lib/clang/<version>) that has the AddressSanitizer runtime for a Linux
// target, for --sanitize=address: --clang-resource-dir, TSLANG_CLANG_RESOURCE_DIR, the LLVM tslang was built
// with, or lib/clang/<version> beside tslang. Empty when none has it.
static std::string findSanitizerResourceDir(const std::string &driverPath, const llvm::Triple &triple)
{
    auto hasAsanRuntime = [&](llvm::StringRef dir) {
        llvm::SmallString<256> perTarget(dir);
        llvm::sys::path::append(perTarget, "lib", triple.str(), "libclang_rt.asan.a");
        llvm::SmallString<256> perTargetUnknown(dir);
        llvm::sys::path::append(perTargetUnknown, "lib", (triple.getArchName() + "-unknown-linux-gnu").str(), "libclang_rt.asan.a");
        llvm::SmallString<256> oldLayout(dir);
        llvm::sys::path::append(oldLayout, "lib", "linux", ("libclang_rt.asan-" + triple.getArchName() + ".a").str());
        return llvm::sys::fs::exists(perTarget) || llvm::sys::fs::exists(perTargetUnknown) || llvm::sys::fs::exists(oldLayout);
    };

    llvm::SmallVector<std::string> candidates;
    if (!clangResourceDir.empty())
    {
        candidates.push_back(clangResourceDir);
    }

    if (auto fromEnv = llvm::sys::Process::GetEnv("TSLANG_CLANG_RESOURCE_DIR"))
    {
        candidates.push_back(*fromEnv);
    }

#ifdef TSLANG_LLVM_CLANG_RESOURCE_DIR
    candidates.push_back(TSLANG_LLVM_CLANG_RESOURCE_DIR);
#endif

    llvm::SmallString<256> beside(llvm::sys::path::parent_path(llvm::sys::path::parent_path(driverPath)));
    llvm::sys::path::append(beside, "lib", "clang");
    std::error_code ec;
    for (llvm::sys::fs::directory_iterator it(beside, ec), end; it != end && !ec; it.increment(ec))
    {
        candidates.push_back(it->path());
    }

    for (auto &candidate : candidates)
    {
        if (hasAsanRuntime(candidate))
        {
            return candidate;
        }
    }

    return std::string();
}

std::string getDefaultOutputFileName(enum Action);
int writeLibraryDeclarations(llvm::StringRef, llvm::StringRef);
std::string readObjectDeclarations(llvm::StringRef);
std::string mergeWithDefaultLibPath(std::string, std::string);
std::string getDefaultLibSubDir(bool, bool, const char *, const llvm::Triple &);
std::string getDefaultLibBinary(bool, const CompileOptions &, const llvm::Triple &);
std::string resolveLinkLibrary(llvm::StringRef);

using llvm::StringRef;

std::string getExecutablePath(const char *argv0)
{
    // This just needs to be some symbol in the binary
    void *p = (void *)(intptr_t)getExecutablePath;
    return llvm::sys::fs::getMainExecutable(argv0, p);
}

// This lets us create the DiagnosticsEngine with a properly-filled-out
// DiagnosticOptions instance
static clang::DiagnosticOptions *
createAndPopulateDiagOpts(llvm::ArrayRef<const char *> argv)
{
    auto *diagOpts = new clang::DiagnosticOptions;

    // Ignore missingArgCount and the return value of ParseDiagnosticArgs.
    // Any errors that would be diagnosed here will also be diagnosed later,
    // when the DiagnosticsEngine actually exists.
    unsigned missingArgIndex, missingArgCount;
    llvm::opt::InputArgList args = clang::getDriverOptTable().ParseArgs(
        argv.slice(1), missingArgIndex, missingArgCount,
        /*FlagsToInclude=*/clang::options::FlangOption);

    // parse args

    return diagOpts;
}

static void ExpandResponseFiles(llvm::StringSaver &saver,
                                llvm::SmallVectorImpl<const char *> &args)
{
    // We're defaulting to the GNU syntax, since we don't have a CL mode.
    llvm::cl::TokenizerCallback tokenizer = &llvm::cl::TokenizeGNUCommandLine;
    llvm::cl::ExpansionContext ExpCtx(saver.getAllocator(), tokenizer);
    if (llvm::Error Err = ExpCtx.expandResponseFiles(args))
    {
        llvm::errs() << toString(std::move(Err)) << '\n';
    }
}

std::string getDefaultLibPath()
{
    if (!defaultlibpath.empty())
    {
        return defaultlibpath;
    }

    if (auto gcDefaultLibEnvValue = llvm::sys::Process::GetEnv("DEFAULT_LIB_PATH"))
    {
        return gcDefaultLibEnvValue.value();
    }

    // Neither given: the folder of tslang itself, where --install-default-lib puts the library
    // when it is not told where. Only if it holds one, so a tslang without it still compiles with
    // no default library rather than failing on a path nobody asked for.
    llvm::SmallString<256> exeDir(getExecutablePath("tslang"));
    llvm::sys::path::remove_filename(exeDir);
    llvm::SmallString<256> exeDefaultLibDir(exeDir);
    llvm::sys::path::append(exeDefaultLibDir, DEFAULT_LIB_DIR);
    if (!exeDir.empty() && llvm::sys::fs::is_directory(exeDefaultLibDir))
    {
        return exeDir.str().str();
    }

    return "";
}

bool checkFileExistsAtPath(std::string path, std::string fileName)
{
    llvm::SmallVector<char> destPath(0);
    destPath.reserve(256);
    destPath.append(path.begin(), path.end());

    llvm::sys::path::append(destPath, fileName);

    if (!llvm::sys::fs::exists(destPath))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "path: '" << path << "' is not pointing to file '" << fileName << "'\n";        
        return false;
    }    

    return true;
}

// Windows x86 takes its libraries from an `x86` subdirectory of each configured lib path, so the
// flat path has none of them by design; buildExe checks the subdirectory instead (see
// resolveWindowsLibPath). Every other target keeps the flat layout.
llvm::Triple getLinkTargetTriple()
{
    return llvm::Triple(TargetTriple.empty() ? llvm::sys::getDefaultTargetTriple() : llvm::Triple::normalize(TargetTriple));
}

static bool isWindowsX86Target()
{
    auto triple = getLinkTargetTriple();
    return triple.getOS() == llvm::Triple::Win32 && triple.getArch() == llvm::Triple::x86;
}

// A library's file name as the target names it, not the host: gc.lib on Windows, libgc.a elsewhere.
std::string getTargetStaticLibName(llvm::StringRef name)
{
    return getLinkTargetTriple().getOS() == llvm::Triple::Win32 ? (name + ".lib").str() : ("lib" + name + ".a").str();
}

// The directory a lib path's libraries are in: its `x86` subdirectory for Windows x86, else itself.
static std::string getTargetLibDir(llvm::StringRef path, bool windowsX86)
{
    llvm::SmallString<256> dir(path);
    if (windowsX86)
    {
        llvm::sys::path::append(dir, "x86");
    }

    return dir.str().str();
}

// Neither the option nor its variable given: the folder tslang itself is in (the release package
// keeps gc.lib and TypeScriptAsyncRuntime.lib beside tslang.exe) or its ../lib (a Linux build),
// whichever holds the target's `name` library. Without it the link named no folder at all, so it
// found the libraries only when run from tslang's own folder. Empty when neither holds it, as
// before, so a cross compile does not pick up the host's libraries.
static std::string findLibBesideCompiler(llvm::StringRef name)
{
    llvm::SmallString<256> exeDir(getExecutablePath("tslang"));
    llvm::sys::path::remove_filename(exeDir);
    if (exeDir.empty())
    {
        return "";
    }

    llvm::SmallString<256> libDir(exeDir);
    llvm::sys::path::append(libDir, "..", "lib");
    llvm::sys::path::remove_dots(libDir, /*remove_dot_dot=*/true);
    for (llvm::StringRef dir : {exeDir.str(), libDir.str()})
    {
        llvm::SmallString<256> lib(getTargetLibDir(dir, isWindowsX86Target()));
        llvm::sys::path::append(lib, getTargetStaticLibName(name));
        if (llvm::sys::fs::exists(lib))
        {
            return dir.str();
        }
    }

    return "";
}

void checkGCLibPath(std::string path)
{
    if (isWindowsX86Target())
    {
        return;
    }

    checkFileExistsAtPath(path, getTargetStaticLibName("gc"));
}

void checkTslangLibPath(std::string path) 
{
    if (isWindowsX86Target())
    {
        return;
    }

    checkFileExistsAtPath(path, getTargetStaticLibName("TypeScriptAsyncRuntime"));
}

std::string getGCLibPath()
{
    if (!gclibpath.empty())
    {
        checkGCLibPath(gclibpath);
        return gclibpath;
    }

    if (auto gcLibEnvValue = llvm::sys::Process::GetEnv("GC_LIB_PATH")) 
    {
        checkGCLibPath(gcLibEnvValue.value());
        return gcLibEnvValue.value();
    }    

    return findLibBesideCompiler("gc");
}

// Boehm built as a DLL: a directory holding its import library `gc.lib`, with `gc.dll` beside it
// (the release package's gcdll folder) or in `../bin` (a CMake install).
static std::string findGCDll(llvm::StringRef libDir)
{
    llvm::SmallString<256> beside(libDir);
    llvm::sys::path::append(beside, "gc.dll");
    if (llvm::sys::fs::exists(beside))
    {
        return beside.str().str();
    }

    llvm::SmallString<256> bin(libDir);
    llvm::sys::path::append(bin, "..", "bin", "gc.dll");
    if (llvm::sys::fs::exists(bin))
    {
        llvm::sys::path::remove_dots(bin, /*remove_dot_dot=*/true);
        return bin.str().str();
    }

    return "";
}

static bool isSharedGCLibDir(llvm::StringRef libDir)
{
    auto targetLibDir = getTargetLibDir(libDir, isWindowsX86Target());
    llvm::SmallString<256> lib(targetLibDir);
    llvm::sys::path::append(lib, "gc.lib");
    return llvm::sys::fs::exists(lib) && !findGCDll(targetLibDir).empty();
}

// Where the shared collector is, or "" when there is none to be found. Not a fallback to the
// static gc.lib: that is exactly the build this exists to avoid, and it links fine and then frees
// live objects, which is far harder to find than a link that stops here.
std::string getGCSharedLibPath()
{
    if (!gcsharedlibpath.empty())
    {
        checkGCLibPath(gcsharedlibpath);
        return gcsharedlibpath;
    }

    if (auto gcSharedLibEnvValue = llvm::sys::Process::GetEnv("GC_SHARED_LIB_PATH"))
    {
        if (!gcSharedLibEnvValue->empty())
        {
            checkGCLibPath(gcSharedLibEnvValue.value());
            return gcSharedLibEnvValue.value();
        }
    }

    std::string staticPath = gclibpath;
    if (staticPath.empty())
    {
        staticPath = llvm::sys::Process::GetEnv("GC_LIB_PATH").value_or("");
    }

    if (staticPath.empty())
    {
        staticPath = findLibBesideCompiler("gc");
    }

    if (!staticPath.empty())
    {
        // the release package: the shared build in a gcdll folder beside the static gc.lib
        llvm::SmallString<256> gcdll(staticPath);
        llvm::sys::path::append(gcdll, "gcdll");
        if (isSharedGCLibDir(gcdll))
        {
            return gcdll.str().str();
        }

        // --gc-lib-path already names a shared build
        if (isSharedGCLibDir(staticPath))
        {
            return staticPath;
        }
    }

    return "";
}

std::string getLLVMLibPath()
{
    if (!llvmlibpath.empty())
    {
        return llvmlibpath;
    }

    if (auto llvmLibEnvValue = llvm::sys::Process::GetEnv("LLVM_LIB_PATH")) 
    {
        return llvmLibEnvValue.value();
    }    

    return "";    
}

std::string getTslangLibPath()
{
    if (!tslanglibpath.empty())
    {
        checkTslangLibPath(tslanglibpath);
        return tslanglibpath;
    }

    if (auto tslangLibEnvValue = llvm::sys::Process::GetEnv("TSLANG_LIB_PATH")) 
    {
        checkTslangLibPath(tslangLibEnvValue.value());
        return tslangLibEnvValue.value();
    }   

    return findLibBesideCompiler("TypeScriptAsyncRuntime");
}

std::string getEMSDKSysRootPath()
{
    if (!emsdksysrootpath.empty())
    {
        return emsdksysrootpath;
    }

    if (auto emsdksysrootpathEnvValue = llvm::sys::Process::GetEnv("EMSDK_SYSROOT_PATH"))
    {
        return emsdksysrootpathEnvValue.value();
    }

    return "";
}

static bool emscriptenHasLib(const std::string &sysroot, llvm::StringRef fileName)
{
    llvm::SmallString<256> path(sysroot);
    llvm::sys::path::append(path, "lib", "wasm32-emscripten", fileName);
    return llvm::sys::fs::exists(path);
}

// Emscripten's builtins library in `sysroot`: libcompiler_rt.a, or libclang_rt.builtins.a as Emscripten 7 has it
static const char *emscriptenBuiltinsLib(const std::string &sysroot)
{
    return sysroot.empty() || emscriptenHasLib(sysroot, "libcompiler_rt.a") ? "-lcompiler_rt" : "-lclang_rt.builtins";
}

// Emscripten's C++ runtime, which a program's catches are decided by (WasmExceptionPass): libc++abi and libunwind
// built for the wasm exception handling tslang emits - try/catch, Emscripten's "legacyexcept" - where it has them.
// And libc++, which the default library's C++ wrappers are built on (std::string, std::regex, ...).
static llvm::SmallVector<const char *> emscriptenCxxRuntimeLibs(const std::string &sysroot)
{
    if (!sysroot.empty() && emscriptenHasLib(sysroot, "libc++-legacyexcept.a") &&
        emscriptenHasLib(sysroot, "libc++abi-legacyexcept.a") && emscriptenHasLib(sysroot, "libunwind-legacyexcept.a"))
    {
        return {"-lc++-legacyexcept", "-lc++abi-legacyexcept", "-lunwind-legacyexcept"};
    }

    return {"-lc++", "-lc++abi", "-lunwind"};
}

std::string getAndroidNDKPath()
{
    if (!androidndkpath.empty())
    {
        return androidndkpath;
    }

    if (auto androidNDKEnvValue = llvm::sys::Process::GetEnv("ANDROID_NDK_HOME"))
    {
        return androidNDKEnvValue.value();
    }

    return "";
}

// The subdirectory of `dir` with the highest version-like name: one per NDK host (windows-x86_64,
// linux-x86_64, ...) under prebuilt, one per clang version under lib/clang. Empty when there is none.
static std::string findHighestSubdirectory(llvm::StringRef dir)
{
    std::string best;
    unsigned bestVersion = 0;
    std::error_code ec;
    for (llvm::sys::fs::directory_iterator it(dir, ec), end; it != end && !ec; it.increment(ec))
    {
        if (!llvm::sys::fs::is_directory(it->path()))
        {
            continue;
        }

        auto name = llvm::sys::path::filename(it->path());
        unsigned version = 0;
        name.getAsInteger(10, version);
        if (best.empty() || version > bestVersion)
        {
            best = it->path();
            bestVersion = version;
        }
    }

    return best;
}

// What the driver needs from the NDK to link for Android: the sysroot (Bionic's startup objects
// and libraries, per API level, and libc++) and the clang resource directory (compiler-rt's
// builtins and libunwind). The NDK's own clang version, whatever it is, not tslang's.
static bool findAndroidNDK(std::string &sysroot, std::string &resourceDir)
{
    auto ndkPath = getAndroidNDKPath();
    if (ndkPath.empty())
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << "linking for Android needs the Android NDK: pass --android-ndk-path or set ANDROID_NDK_HOME\n";
        return false;
    }

    llvm::SmallString<256> prebuilt(ndkPath);
    llvm::sys::path::append(prebuilt, "toolchains", "llvm", "prebuilt");
    auto host = findHighestSubdirectory(prebuilt);

    llvm::SmallString<256> sysrootPath(host);
    llvm::sys::path::append(sysrootPath, "sysroot");

    llvm::SmallString<256> clangDir(host);
    llvm::sys::path::append(clangDir, "lib", "clang");
    auto clangVersionDir = host.empty() ? std::string() : findHighestSubdirectory(clangDir);

    if (host.empty() || !llvm::sys::fs::is_directory(sysrootPath) || clangVersionDir.empty())
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << "'" << ndkPath << "' is not an Android NDK: no toolchains/llvm/prebuilt/<host> with a sysroot and lib/clang/<version>\n";
        return false;
    }

    sysroot = sysrootPath.str().str();
    resourceDir = clangVersionDir;
    return true;
}

std::string concatIfNotEmpty(const char *prefix, std::string path)
{
    return path.empty() ? path : prefix + path;
}

std::string getLibsPathOpt(std::string path)
{
    return concatIfNotEmpty("-L", path);
}

std::string getLibOpt(std::string path)
{
    return concatIfNotEmpty("-l", path);
}

// Windows x86 and x64: refuses a binary built for another machine than the target's. The linker
// only warns about a library (LNK4272) and then fails on every symbol it was to supply, which
// names neither the library nor the fix; a DLL of the wrong machine does not load at all.
static bool checkWindowsBinaryMachine(const llvm::Triple &triple, llvm::StringRef file)
{
    auto expected = triple.getArch() == llvm::Triple::x86 ? llvm::COFF::IMAGE_FILE_MACHINE_I386
                                                          : llvm::COFF::IMAGE_FILE_MACHINE_AMD64;
    auto machine = Dump::coffMachine(file);
    if (machine != 0 && machine != expected)
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << file << " is built for " << Dump::coffMachineName(machine) << ", but this program targets "
            << Dump::coffMachineName(expected) << ".\n";
        return false;
    }

    return true;
}

// Windows x86 and x64: turns `path` into the directory the link takes `libName` from - its `x86`
// subdirectory for x86, the path itself for x64 - and refuses a library built for another
// machine. Not a fallback to the flat path for x86: the libraries there are x64. `buildScript`
// builds the x86 library and leaves it in the `x86` subdirectory of `builtDir`, which is
// therefore the directory to pass.
static bool resolveWindowsLibPath(const llvm::Triple &triple, std::string &path, llvm::StringRef libName,
                                  llvm::StringRef component, llvm::StringRef flag, llvm::StringRef buildScript,
                                  llvm::StringRef builtDir)
{
    if (path.empty())
    {
        return true;
    }

    auto x86 = triple.getArch() == llvm::Triple::x86;
    auto libDir = getTargetLibDir(path, x86);
    llvm::SmallString<256> lib(libDir);
    llvm::sys::path::append(lib, libName);

    if (x86)
    {
        if (!llvm::sys::fs::exists(lib))
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << "no x86 build of " << component << " in " << libDir << ". Build it with scripts\\" << buildScript
                << ".bat, which puts it in " << builtDir << "\\x86, and point " << flag << " at " << builtDir
                << " (or at any directory holding an x86 subdirectory with it).\n";
            return false;
        }

        path = libDir;
    }

    return checkWindowsBinaryMachine(triple, lib);
}

// Whether the runtime in `path` (`archive`: TypeScriptAsyncRuntime.lib, libTypeScriptAsyncRuntime.a) defines
// `symbol`: its archive's symbol table names it (x86 decorates it with one more underscore). None when there is no
// runtime there to read.
static std::optional<bool> runtimeDefines(llvm::StringRef path, llvm::StringRef symbol,
                                          llvm::StringRef archive = "TypeScriptAsyncRuntime.lib")
{
    if (path.empty())
    {
        return std::nullopt;
    }

    llvm::SmallString<256> lib(path);
    llvm::sys::path::append(lib, archive);
    auto buffer = llvm::MemoryBuffer::getFile(lib, /*IsText=*/false, /*RequiresNullTerminator=*/false);
    if (!buffer)
    {
        return std::nullopt;
    }

    return (*buffer)->getBuffer().contains(symbol);
}

// A library tslang builds on Windows links with `-include:__tslang_heap_shared`, which the runtime
// (TypeScriptAsyncRuntime.lib) defines since #784. A runtime older than that failed every
// --emit=dll with a bare "unresolved external symbol __tslang_heap_shared" (TSLANG_ISSUES 36): say
// which runtime it is and that it is older than the compiler. `path` is the directory the link
// takes the runtime from (resolveWindowsLibPath has made it the x86 one for x86); a runtime not
// found there is the linker's to report.
static bool checkRuntimeSharesHeap(llvm::StringRef path)
{
    if (runtimeDefines(path, "__tslang_heap_shared").value_or(true))
    {
        return true;
    }

    llvm::SmallString<256> lib(path);
    llvm::sys::path::append(lib, "TypeScriptAsyncRuntime.lib");
    llvm::WithColor::error(llvm::errs(), "tslang")
        << "the TypeScript runtime " << lib << " is older than this tslang: it has no __tslang_heap_shared, "
        << "which a library (--emit=dll) links with. Point --tslang-lib-path (or TSLANG_LIB_PATH) at the "
        << "runtime that came with this tslang.\n";
    return false;
}

void addCommandArgs(clang::driver::Compilation *c, llvm::ArrayRef<const char*> cmdParts)
{
    for (auto &job : c->getJobs())
    {
        llvm::opt::ArgStringList newArgs;
        for (auto arg : job.getArguments())
        {
            newArgs.push_back(arg);
        }

        for (auto newCmdArg : cmdParts)
        {
            newArgs.push_back(newCmdArg);
        }

        job.replaceArguments(newArgs);
        break;
    }
}

// `cmdParts` put ahead of the first argument that is exactly `before`, or at the end without one
void insertCommandArgsBefore(clang::driver::Compilation *c, llvm::StringRef before, llvm::ArrayRef<const char *> cmdParts)
{
    for (auto &job : c->getJobs())
    {
        llvm::opt::ArgStringList newArgs;
        auto inserted = false;
        for (auto arg : job.getArguments())
        {
            if (!inserted && before == arg)
            {
                newArgs.append(cmdParts.begin(), cmdParts.end());
                inserted = true;
            }

            newArgs.push_back(arg);
        }

        if (!inserted)
        {
            newArgs.append(cmdParts.begin(), cmdParts.end());
        }

        job.replaceArguments(newArgs);
        break;
    }
}

// A Windows program linked by lld-link when there is none, on PATH or next to tslang (#1216): tslang's package
// has wasm-ld next to tslang, which is the same lld, and `-flavor link` makes it lld-link. The link failed with
// "unable to execute command: program not executable". Returns false, having said so, when there is no lld either.
bool useWasmLdAsLldLink(clang::driver::Compilation *c)
{
    for (auto &job : c->getJobs())
    {
        llvm::StringRef executable(job.getExecutable());
        if (!llvm::sys::path::stem(executable).equals_insensitive("lld-link") || llvm::sys::fs::can_execute(executable))
        {
            continue;
        }

        llvm::SmallVector<std::string> dirs;
        auto self = llvm::sys::fs::getMainExecutable(nullptr, nullptr);
        if (!self.empty())
        {
            dirs.push_back(llvm::sys::path::parent_path(self).str());
        }

        llvm::SmallVector<llvm::StringRef> dirRefs(dirs.begin(), dirs.end());
        std::optional<std::string> lld;
        for (auto name : {"wasm-ld", "lld"})
        {
            if (auto found = llvm::sys::findProgramByName(name, dirRefs))
            {
                lld = *found;
                break;
            }

            if (auto found = llvm::sys::findProgramByName(name))
            {
                lld = *found;
                break;
            }
        }

        if (!lld)
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << "the linker lld-link was not found: install LLVM, or put lld-link on PATH or next to tslang "
                   "(tslang's wasm-ld is the same lld: a copy of it named lld-link.exe works)\n";
            return false;
        }

        // `-flavor` has to come first
        llvm::opt::ArgStringList newArgs{"-flavor", "link"};
        for (auto arg : job.getArguments())
        {
            newArgs.push_back(arg);
        }

        job.replaceExecutable(c->getArgs().MakeArgString(*lld));
        job.replaceArguments(newArgs);
    }

    return true;
}

void removeCommandArgs(clang::driver::Compilation *c, llvm::ArrayRef<const char*> cmdParts)
{
    for (auto &job : c->getJobs())
    {
        auto replace = false;
        llvm::opt::ArgStringList newArgs;
        for (auto arg : job.getArguments())
        {
            StringRef argStr(arg);
            if (llvm::any_of(cmdParts, [argStr](auto &cmdPart) { return argStr.contains(cmdPart); }))
            {
                replace = true;
                continue;
            }
            newArgs.push_back(arg);
        }

        if (replace)
        {
            job.replaceArguments(newArgs);
        }
    }
}

// Writes a COFF object for `machine` holding an RT_MANIFEST resource (ID 1, en-US) that asks for
// asInvoker execution, as link.exe's /manifest:embed and lld-link's default manifest do, and for
// UTF-8 as the program's code page (Windows 10 1903 and newer; older ones ignore it), and puts
// its path in `path`. The .res image is built as lld-link builds its own, then converted with the
// same writer llvm-cvtres uses.
static llvm::Error writeAsInvokerManifestObj(llvm::COFF::MachineTypes machine, llvm::SmallVectorImpl<char> &path)
{
    static const char manifest[] =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<assembly xmlns=\"urn:schemas-microsoft-com:asm.v1\" manifestVersion=\"1.0\">\n"
        "  <trustInfo xmlns=\"urn:schemas-microsoft-com:asm.v3\">\n"
        "    <security>\n"
        "      <requestedPrivileges>\n"
        "        <requestedExecutionLevel level=\"asInvoker\" uiAccess=\"false\"/>\n"
        "      </requestedPrivileges>\n"
        "    </security>\n"
        "  </trustInfo>\n"
        "  <application xmlns=\"urn:schemas-microsoft-com:asm.v3\">\n"
        "    <windowsSettings>\n"
        "      <activeCodePage xmlns=\"http://schemas.microsoft.com/SMI/2019/WindowsSettings\">UTF-8</activeCodePage>\n"
        "    </windowsSettings>\n"
        "  </application>\n"
        "</assembly>\n";
    const size_t manifestSize = sizeof(manifest) - 1;
    const uint16_t rtManifest = 24;
    const uint16_t langEnglishUS = 0x0409;

    size_t headerSize =
        sizeof(llvm::object::WinResHeaderPrefix) + sizeof(llvm::object::WinResIDs) + sizeof(llvm::object::WinResHeaderSuffix);
    size_t resSize = llvm::alignTo(llvm::object::WIN_RES_MAGIC_SIZE + llvm::object::WIN_RES_NULL_ENTRY_SIZE + headerSize + manifestSize,
                                   llvm::object::WIN_RES_DATA_ALIGNMENT);
    auto res = llvm::WritableMemoryBuffer::getNewMemBuffer(resSize, "manifest.res");
    if (!res)
    {
        return llvm::createStringError(std::errc::not_enough_memory, "cannot allocate the manifest resource");
    }

    char *buf = res->getBufferStart();
    char *bufEnd = res->getBufferEnd();
    memset(buf, 0, resSize);

    // a copy bounded by what is left of the resource: memcpy_s is MSVC only
    auto copyInto = [&](char *dest, const void *src, size_t count) {
#ifdef _WIN32
        memcpy_s(dest, static_cast<size_t>(bufEnd - dest), src, count);
#else
        assert(count <= static_cast<size_t>(bufEnd - dest));
        memcpy(dest, src, count);
#endif
    };

    // the file header: the magic, then a null entry
    copyInto(buf, llvm::COFF::WinResMagic, sizeof(llvm::COFF::WinResMagic));
    buf += llvm::object::WIN_RES_MAGIC_SIZE + llvm::object::WIN_RES_NULL_ENTRY_SIZE;

    auto *prefix = reinterpret_cast<llvm::object::WinResHeaderPrefix *>(buf);
    prefix->DataSize = manifestSize;
    prefix->HeaderSize = headerSize;
    buf += sizeof(llvm::object::WinResHeaderPrefix);

    auto *ids = reinterpret_cast<llvm::object::WinResIDs *>(buf);
    ids->setType(rtManifest);
    ids->setName(1);
    buf += sizeof(llvm::object::WinResIDs);

    auto *suffix = reinterpret_cast<llvm::object::WinResHeaderSuffix *>(buf);
    suffix->DataVersion = 0;
    suffix->MemoryFlags = llvm::object::WIN_RES_PURE_MOVEABLE;
    suffix->Language = langEnglishUS;
    suffix->Version = 0;
    suffix->Characteristics = 0;
    buf += sizeof(llvm::object::WinResHeaderSuffix);

    copyInto(buf, manifest, manifestSize);

    auto resource = llvm::object::WindowsResource::createWindowsResource(res->getMemBufferRef());
    if (!resource)
    {
        return resource.takeError();
    }

    llvm::object::WindowsResourceParser parser;
    std::vector<std::string> duplicates;
    if (auto error = parser.parse(resource->get(), duplicates))
    {
        return error;
    }

    auto obj = llvm::object::writeWindowsResourceCOFF(machine, parser, /*TimeDateStamp=*/0);
    if (!obj)
    {
        return obj.takeError();
    }

    int fd;
    if (auto ec = llvm::sys::fs::createTemporaryFile("tslang-manifest", "obj", fd, path))
    {
        return llvm::errorCodeToError(ec);
    }

    llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
    os << (*obj)->getBuffer();
    os.close();
    if (os.has_error())
    {
        auto ec = os.error();
        os.clear_error();
        // the caller only takes charge of the file on success
        llvm::sys::fs::remove(path);
        path.clear();
        return llvm::errorCodeToError(ec);
    }

    return llvm::Error::success();
}

// importObjects: the objects of the .ts modules the program imports, compiled with it (tslang.cpp, compileImportedModules)
int buildExe(int argc, char **argv, std::string objFileName, CompileOptions &compileOptions,
             const std::vector<std::string> &importObjects)
{
    // Initialize variables to call the driver
    llvm::InitLLVM x(argc, argv);

    if (outputFilename.empty())
    {
        outputFilename = getDefaultOutputFileName(emitAction);
    }

    LinkRequest request;
    request.objects.push_back(objFileName);
    for (auto &obj : importObjects)
    {
        request.objects.push_back(obj);
    }

    for (auto &obj : objs)
    {
        request.objects.push_back(obj);
    }

    request.output = outputFilename;
    request.shared = emitAction == BuildDll;
    if (auto result = linkBinary(argv[0], request, compileOptions))
    {
        return result;
    }

    if (!request.shared)
    {
        return 0;
    }

    // What a module importing the library reads (TypeScript/LibraryDeclarations.h): this module's,
    // then those of the objects linked with it, written beside each by --emit=obj.
    auto declarations = compileOptions.libraryDeclarations;
    for (auto &obj : objs)
    {
        declarations += readObjectDeclarations(obj);
    }

    return writeLibraryDeclarations(outputFilename, declarations);
}

// An object that starts a thread: the program's own module says so by its options (obj.cpp), but not a module it imports,
// nor an object given with --obj (#2651). One that cannot be read is the linker's to refuse.
static bool startsWasmThread(llvm::StringRef objectPath)
{
    auto object = llvm::object::ObjectFile::createObjectFile(objectPath);
    if (!object)
    {
        llvm::consumeError(object.takeError());
        return false;
    }

    return llvm::any_of(object->getBinary()->symbols(), [](const llvm::object::SymbolRef &symbol) {
        auto name = symbol.getName();
        if (!name)
        {
            llvm::consumeError(name.takeError());
            return false;
        }

        return *name == "tslang_thread_spawn";
    });
}

int linkBinary(const char *argv0, const LinkRequest &request, CompileOptions &compileOptions)
{
    llvm::SmallVector<const char *, 256> args{argv0};

    clang::driver::ParsedClangName targetAndMode("tslang", "--driver-mode=tslang");
    std::string driverPath = getExecutablePath(args[0]);

    llvm::BumpPtrAllocator a;
    llvm::StringSaver saver(a);
    ExpandResponseFiles(saver, args);

    // Check if tslang-new is in the frontend mode
    auto firstArg = std::find_if(args.begin() + 1, args.end(),
                                 [](const char *a)
                                 { return a != nullptr; });
    if (firstArg != args.end())
    {
        if (llvm::StringRef(args[1]).starts_with("-cc1"))
        {
            llvm::errs() << "error: unknown integrated tool '" << args[1] << "'. "
                         << "Valid tools include '-tslang'.\n";
            return 1;
        }

        // Call tslang
        // ...
    }

    llvm::Triple TheTriple;
    std::string targetTriple = llvm::sys::getDefaultTargetTriple();
    if (!TargetTriple.empty())
    {
        targetTriple = llvm::Triple::normalize(TargetTriple);
    }

    TheTriple = llvm::Triple(targetTriple);

    // Specify Visual Studio C runtime library. “static” and “static_dbg” correspond to the cl flags /MT and /MTd which use the multithread, 
    // static version. “dll” and “dll_dbg” correspond to the cl flags /MD and /MDd which use the multithread, dll version. <arg> must be ‘static’, ‘static_dbg’, ‘dll’ or ‘dll_dbg’.    
    //args.insert(args.begin() + 1, "-nodefaultlibs");
    //args.insert(args.begin() + 1, "-fms-omit-default-lib=dll");
    //args.insert(args.begin() + 1, "-fms-runtime-lib=static_dbg");

    std::string gcLibPathOpt;
    std::string tslangLibPathOpt;
    std::string emsdkSysRootPathOpt;
    std::string defaultLibPathOpt;
    std::string defaultLibFile;
    std::string defaultLibFileOpt;
    // Windows programs: the manifest's resource object, removed after the link
    llvm::SmallString<128> manifestObjFileName;
    llvm::FileRemover manifestObjRemover;

    auto isTslangLibNeeded = true;
    auto useMimalloc = false;
    auto reportUncaught = false;
    auto exportProgramPuts = false;

    auto os = TheTriple.getOS();
    auto arch = TheTriple.getArch();
    auto win = os == llvm::Triple::Win32;
    auto wasm = arch == llvm::Triple::wasm32 || arch == llvm::Triple::wasm64;
    auto emscripten = os == llvm::Triple::Emscripten;
    auto shared = request.shared;
    // Windows x86 and x64 link libraries whose machine tslang checks; see resolveWindowsLibPath.
    auto winX86OrX64 = win && (arch == llvm::Triple::x86 || arch == llvm::Triple::x86_64);
    // the same debug/release choice as the CRT below
    std::string libConfig = enableOpt ? "release" : "debug";
    
    std::optional<llvm::Reloc::Model> RM = llvm::codegen::getExplicitRelocModel();

    if (wasm)
    {
        isTslangLibNeeded = false;
    }

    // Android links with the NDK's sysroot and runtime libraries, everything into one
    // position-independent binary (executables must be PIE; obj.cpp defaults the objects to PIC).
    auto android = TheTriple.isAndroid();
    std::string androidSysrootOpt;
    std::string androidResourceDirOpt;
    if (android)
    {
        // The API level picks the sysroot's library directory (usr/lib/<triple>/<api>); without
        // one the driver takes the oldest, which lacks what the default library calls.
        if (TheTriple.getEnvironmentVersion().getMajor() == 0)
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << "an Android target needs its API level in the triple, e.g. -mtriple=" << TheTriple.getArchName()
                << "-linux-android29\n";
            return 1;
        }

        std::string sysroot;
        std::string resourceDir;
        if (!findAndroidNDK(sysroot, resourceDir))
        {
            return 1;
        }

        androidSysrootOpt = "--sysroot=" + sysroot;
        androidResourceDirOpt = "-resource-dir=" + resourceDir;
        args.push_back(androidSysrootOpt.c_str());
        args.push_back(androidResourceDirOpt.c_str());

        if (!RM)
        {
            RM = llvm::Reloc::PIC_;
        }
    }

    // --sanitize=address: the driver links the sanitizer's runtime from the clang resource directory
    std::string sanitizerResourceDirOpt;
    if (compileOptions.sanitizeAddress)
    {
        if (os != llvm::Triple::Linux || android || shared)
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << "--sanitize=address builds a Linux executable; the target is " << TheTriple.str() << "\n";
            return 1;
        }

        auto resourceDir = findSanitizerResourceDir(driverPath, TheTriple);
        if (resourceDir.empty())
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << "--sanitize=address: no clang resource directory with the AddressSanitizer runtime (libclang_rt.asan.a) "
                   "was found. Give it with --clang-resource-dir or TSLANG_CLANG_RESOURCE_DIR: lib/clang/<version> of an LLVM "
                   "installation with compiler-rt\n";
            return 1;
        }

        sanitizerResourceDirOpt = "-resource-dir=" + resourceDir;
        args.push_back("-fsanitize=address");
        args.push_back(sanitizerResourceDirOpt.c_str());
    }

    for (auto &obj : request.objects)
    {
        args.push_back(obj.c_str());
    }

    std::string resultFile = "-o" + request.output;
    args.push_back(resultFile.c_str());
    if (shared)
    {
        args.push_back("-shared");
        if (android)
        {
            // An app loads the library, so an unresolved symbol would only show when it does
            // (UnsatisfiedLinkError); with this it is a link error here instead.
            args.push_back("-Wl,--no-undefined");
        }
        else if (!win)
        {
            // added search path
            args.push_back("-Wl,-rpath=.");
        }
    }

    // add extra libs
    llvm::SmallVector<std::string> libOpts;
    for (auto lib : libs)
    {
        // a library whose borrow facts were read is linked by that file's path, so the file read
        // is the file linked (see borrowfacts.cpp)
        auto resolved = resolveLinkLibrary(lib);
        auto libPathOpt = resolved.empty() ? getLibOpt(lib) : resolved;
        if (!libPathOpt.empty())
        {
            libOpts.push_back(libPathOpt);
        }
    }

    for (auto &lib : libOpts)
    {
        args.push_back(lib.c_str());
    }

    if (!compileOptions.noDefaultLib)
    {

        // default lib path (per-build subfolder: debug/release must match how
        // this program is being compiled so the CRT and default-lib binaries agree).
        // Keyed on --di (generate debug info): with debug info use the debug lib.
        // ...and per memory model: the default lib allocates the way the model it was built for
        // allocates, so a `gc` build linked into an `-mm=rc` program would drag Boehm in and hand
        // back objects this program's ownership rules do not describe. ...and per target triple:
        // a library built for one target fails on every symbol in a program for another. See
        // getDefaultLibSubDir.
        // Android: a shared library links the static default library too, so the app ships one
        // self-contained .so. Its shared default library leaves GC_* to the process, and an app's
        // process (the Java VM) has no collector to give it.
        auto sharedDefaultLib = shared && !android && !request.staticDefaultLib;
        auto defaultLibDir =
            llvm::sys::path::parent_path(getDefaultLibBinary(sharedDefaultLib, compileOptions, TheTriple)).str();

        // Checked here rather than left to the linker. mergeWithDefaultLibPath only joins the
        // path, so a model that has not been built reaches lld as a `-L` to nowhere and comes
        // back as "cannot open input file 'TypeScriptDefaultLib.lib'", which says nothing about
        // which model is missing or how to get it. Deliberately not a fallback to another
        // model's build either: the wrong one links and then misbehaves at run time, which is
        // far harder to diagnose than a directory that is not there.
        if (!defaultLibDir.empty() && !llvm::sys::fs::is_directory(defaultLibDir))
        {
            llvm::errs() << "error: no default library built for " << TheTriple.str() << " -mm="
                         << memoryModelName(compileOptions.memoryModel) << ": " << defaultLibDir
                         << " does not exist. Build it (see the default-lib build scripts), "
                         << "or compile with --no-default-lib.\n";
            return 1;
        }

        // Refused here for the reason resolveWindowsLibPath refuses the other libraries: an x64
        // default library in an x86 program (or the reverse) is a linker warning and then an
        // unresolved symbol for every call into it, which names neither the library nor the fix.
        if (winX86OrX64 && !defaultLibDir.empty())
        {
            llvm::SmallString<256> defaultLibFile(defaultLibDir);
            llvm::sys::path::append(defaultLibFile, DEFAULT_LIB_NAME ".lib");
            if (llvm::sys::fs::exists(defaultLibFile) && !checkWindowsBinaryMachine(TheTriple, defaultLibFile))
            {
                return 1;
            }
        }

        // A shared library links the default library's DLL and shares a process with it. If that
        // DLL predates linking gc.dll it brings a second collector, which frees what the library
        // and its host hold - the case step 4's import check cannot see, since the library does
        // not import it by name. See docs/single-gc-collector-design.md.
        if (win && sharedDefaultLib && compileOptions.needsGCRuntime() && !defaultLibDir.empty())
        {
            llvm::SmallString<256> defaultLibDll(defaultLibDir);
            llvm::sys::path::append(defaultLibDll, DEFAULT_LIB_NAME ".dll");
            if (llvm::sys::fs::exists(defaultLibDll) && Dump::containsGarbageCollector(defaultLibDll))
            {
                llvm::WithColor::error(llvm::errs(), "tslang")
                    << defaultLibDll << " links its own garbage collector (the static gc.lib), so a shared library "
                    << "linked with it would run two collectors in one process. Rebuild the default library: its "
                    << "DLL has to link gc.dll.\n";
                return 1;
            }
        }

        // The static library by its path: the file the borrow facts were read from
        // (borrowfacts.cpp) is the file linked, never one of that name the linker finds first,
        // such as a stray copy in the current folder. The DLL's import library is searched for.
        // Its folder is searched either way: on Linux libTypeScriptDefaultLib.a is a GNU ld
        // script, INPUT(-lTypeScriptDefaultLibCore -ldl), whose archive the linker looks up
        // there.
        if (!sharedDefaultLib && !defaultLibDir.empty())
        {
            defaultLibFile = getDefaultLibBinary(/*shared=*/false, compileOptions, TheTriple);
            args.push_back(defaultLibFile.c_str());
        }
        else
        {
            args.push_back("-l" DEFAULT_LIB_NAME);
        }

        defaultLibPathOpt = getLibsPathOpt(defaultLibDir);
        if (!defaultLibPathOpt.empty())
        {
            args.push_back(defaultLibPathOpt.c_str());
        }
    }

    // Which Boehm. A shared library, and a program that loads one, share a process with other gc
    // code, so they take the collector from gc.dll: linked statically, each binary brings a
    // collector of its own, and one frees objects only the other's memory references. A program
    // that is alone keeps the static gc.lib and ships as one file. Windows only for now - Linux has
    // not been measured. See docs/single-gc-collector-design.md.
    auto useSharedGC = win && compileOptions.needsGCRuntime() && (shared || compileOptions.importsSharedLibrary);
    std::string gcSharedLibPath;
    std::string gcDllPath;
    if (useSharedGC)
    {
        gcSharedLibPath = getGCSharedLibPath();
        if (gcSharedLibPath.empty())
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << (shared ? "a shared library" : "a program that imports a shared library")
                << " built with -mm=gc links the garbage collector from gc.dll, so that the process has only one collector"
                   " - linked statically, it would free objects another module still holds. Point --gc-shared-lib-path"
                   " (or GC_SHARED_LIB_PATH) at the directory with gc.dll's import library 'gc.lib'; the release package"
                   " ships it as 'gcdll'.\n";
            return 1;
        }

        if (winX86OrX64
            && !resolveWindowsLibPath(TheTriple, gcSharedLibPath, "gc.lib", "gc.dll's import library gc.lib",
                                      "--gc-shared-lib-path (or GC_SHARED_LIB_PATH)",
                                      "build_gc_" + libConfig + "_shared_vs_x86",
                                      "3rdParty\\gcdll\\x64\\" + libConfig + "\\lib"))
        {
            return 1;
        }

        gcDllPath = findGCDll(gcSharedLibPath);
        // the DLL the program will load, not only the import library it links against
        if (winX86OrX64 && !gcDllPath.empty() && !checkWindowsBinaryMachine(TheTriple, gcDllPath))
        {
            return 1;
        }
    }

    if (compileOptions.needsGCRuntime())
    {
        auto gcLibPath = useSharedGC ? gcSharedLibPath : getGCLibPath();
        if (!useSharedGC && winX86OrX64
            && !resolveWindowsLibPath(TheTriple, gcLibPath, "gc.lib", "gc.lib", "--gc-lib-path (or GC_LIB_PATH)",
                                      "build_gc_" + libConfig + "_vs_x86", "3rdParty\\gc\\x64\\" + libConfig + "\\lib"))
        {
            return 1;
        }

        gcLibPathOpt = getLibsPathOpt(gcLibPath);
        if (!gcLibPathOpt.empty())
        {
            args.push_back(gcLibPathOpt.c_str());    
        }
    }
    
    if (isTslangLibNeeded)
    {
        auto tslangLibPath = getTslangLibPath();
        if (winX86OrX64
            && !resolveWindowsLibPath(TheTriple, tslangLibPath, "TypeScriptAsyncRuntime.lib", "TypeScriptAsyncRuntime.lib",
                                      "--tslang-lib-path (or TSLANG_LIB_PATH)",
                                      "build_tslang_runtime_" + libConfig + "_x86",
                                      "__build\\tslang-runtime\\" + libConfig))
        {
            return 1;
        }

        if (shared && winX86OrX64 && !checkRuntimeSharesHeap(tslangLibPath))
        {
            return 1;
        }

        // An executable says what an exception nothing catches threw, as the JIT does, instead of ending
        // with no word (TypeScriptAsyncRuntime/UncaughtException.cpp). A runtime older than that has no
        // such file, and its program ends as it did.
        auto linuxExe = !shared && os == llvm::Triple::Linux && !android;
        reportUncaught = (!shared && winX86OrX64 && runtimeDefines(tslangLibPath, "__tslang_report_uncaught").value_or(false))
                         || (linuxExe && runtimeDefines(tslangLibPath, "__tslang_report_uncaught",
                                                        "libTypeScriptAsyncRuntime.a").value_or(false));

        // an executable writes its libraries' print() (TypeScriptAsyncRuntime/ProgramOutput.cpp, #1997), with a
        // runtime that has it
        exportProgramPuts =
            !shared && winX86OrX64 && runtimeDefines(tslangLibPath, "__tslang_library_puts").value_or(false);

        tslangLibPathOpt = getLibsPathOpt(tslangLibPath);
        if (!tslangLibPathOpt.empty())
        {
            args.push_back(tslangLibPathOpt.c_str());    
        }

        // An executable allocates from mimalloc (TypeScriptMimalloc) rather than the system's heap,
        // and every library tslang built that it loads allocates from it too: on Windows through the
        // entry points the executable exports (ProcessHeapExports.inc), on Linux because the
        // executable's malloc is the process's. A library never owns the heap. gc allocates from the
        // collector either way. --process-heap keeps the system's heap, for heap debugging tools.
        auto linuxTarget = os == llvm::Triple::Linux && !android;
        // Not under --sanitize=address: the sanitizer's own malloc is the one that watches every block
        useMimalloc = (winX86OrX64 || linuxTarget) && !shared && !compileOptions.needsGCRuntime() && !processHeap
                      && !compileOptions.sanitizeAddress;
        if (useMimalloc && !tslangLibPath.empty())
        {
            auto mimallocName = getTargetStaticLibName("TypeScriptMimalloc");
            llvm::SmallString<256> mimallocLib(tslangLibPath);
            llvm::sys::path::append(mimallocLib, mimallocName);
            if (!llvm::sys::fs::exists(mimallocLib))
            {
                llvm::WithColor::error(llvm::errs(), "tslang")
                    << mimallocName << ", the heap an executable allocates from, is not in " << tslangLibPath
                    << " next to the async runtime library. Use the runtime libraries of the same tslang build, "
                    << "or link with --process-heap to allocate from the system's heap instead.\n";
                return 1;
            }
        }
    }

    // system
    if (win)
    {
        args.push_back("-luser32");

        // Each function is a COMDAT of its own (obj.cpp), so the linker drops the ones nothing calls
        // (/OPT:REF, its default without /DEBUG). It would also fold functions whose code is
        // identical into one (/OPT:ICF), but two TypeScript functions are two values that must stay
        // apart, so not that.
        args.push_back("-Wl,-opt:noicf");

        // Link the static CRT (/MT[d]) to match the prebuilt static LLVM/MLIR libs,
        // the TypeScript runtime libs and gc.lib. Mixing the static and dynamic CRT
        // gives the generated program a separate heap/stdout buffer from those libs
        // and crashes at startup/teardown (0xC0000005). The release config uses the
        // non-debug import-name suffix; debug uses the 'd' suffix.
        if (enableOpt)
        {
            args.push_back("-llibucrt");
            args.push_back("-llibcmt");
            args.push_back("-llibvcruntime");
            args.push_back("-Wl,-nodefaultlib:libcmtd");
        }
        else
        {
            args.push_back("-llibucrtd");
            args.push_back("-llibcmtd");
            args.push_back("-llibvcruntimed");
            args.push_back("-Wl,-nodefaultlib:libcmt");
        }

        // Windows asks for elevation before starting a 32-bit program that has no
        // requestedExecutionLevel and whose name contains "setup", "install", "update" or "patch"
        // (installer detection), so `my_setup.exe` or `dispatch.exe` would never start. Link an
        // asInvoker manifest in. Every program gets it, as it also makes UTF-8 the program's code
        // page: `main`'s argv and the paths the C runtime opens are then UTF-8, as the program's
        // strings are, and not the system's ANSI code page (#2483). A DLL is never launched and
        // has the code page of the program that loads it, so it needs none. Not `-manifest:embed`: the driver links with MSVC's
        // link.exe when Visual Studio is installed, and link.exe embeds a manifest by running
        // rc.exe, which is only on PATH in a developer prompt (LNK1158: cannot run 'rc.exe').
        // A ready-made resource object needs no tool and serves link.exe and lld-link alike.
        if (!shared)
        {
            auto machine = arch == llvm::Triple::x86       ? llvm::COFF::IMAGE_FILE_MACHINE_I386
                           : arch == llvm::Triple::aarch64 ? llvm::COFF::IMAGE_FILE_MACHINE_ARM64
                                                           : llvm::COFF::IMAGE_FILE_MACHINE_AMD64;
            if (auto error = writeAsInvokerManifestObj(machine, manifestObjFileName))
            {
                llvm::WithColor::error(llvm::errs(), "tslang")
                    << "could not write the manifest object for " << request.output << ": "
                    << llvm::toString(std::move(error)) << "\n";
                return 1;
            }

            manifestObjRemover.setFile(manifestObjFileName);
            args.push_back(manifestObjFileName.c_str());
        }
    }

    // tslang libs
    // ELF: a program that loads a tslang shared object exports its whole collector, so the shared
    // object's calls to GC_* bind to it at load time instead of to the static copy linked into the
    // shared object, and the process runs one collector. Measured: without the export, strings the
    // shared object built were freed while the program held them. The JIT needs nothing here, as
    // libTypeScriptRuntime.so already exports GC_*. See docs/single-gc-collector-design.md.
    auto exportGC = !win && !wasm && !shared && compileOptions.needsGCRuntime() && compileOptions.importsSharedLibrary;
    if (compileOptions.needsGCRuntime())
    {
        if (exportGC)
        {
            // whole archive: the shared object may call GC_* functions this program never does
            args.push_back("-Wl,--whole-archive");
            args.push_back("-lgc");
            args.push_back("-Wl,--no-whole-archive");
            args.push_back("-Wl,--export-dynamic-symbol=GC_*");
        }
        else
        {
            args.push_back("-lgc");
        }
    }

    // ELF: the libraries it loads find the one list of adapted functions by its name (TypeScriptAsyncRuntime/
    // FunctionAdapters.inc)
    if (!win && !wasm && !shared && isTslangLibNeeded && compileOptions.importsSharedLibrary)
    {
        args.push_back("-Wl,--export-dynamic-symbol=__tslang_adapter_chains");
    }

    if (isTslangLibNeeded)
    {
        if (useMimalloc && win)
        {
            // ahead of TypeScriptAsyncRuntime: its process-heap entry points are the ones taken
            args.push_back("-lTypeScriptMimalloc");
        }
        else if (useMimalloc)
        {
            // whole: the archive defines malloc, free and the rest, which the linker would otherwise
            // take from libc
            args.push_back("-Wl,--whole-archive");
            args.push_back("-lTypeScriptMimalloc");
            args.push_back("-Wl,--no-whole-archive");
        }

        // An executable says what an exception nothing catches threw, as the JIT does
        // (TypeScriptAsyncRuntime/UncaughtException.cpp): ahead of the runtime, so the GNU linker takes the file
        if (reportUncaught && win)
        {
            args.push_back(arch == llvm::Triple::x86 ? "-Wl,-include:___tslang_report_uncaught"
                                                     : "-Wl,-include:__tslang_report_uncaught");
        }
        else if (reportUncaught)
        {
            args.push_back("-Wl,-u,__tslang_report_uncaught");
        }

        args.push_back("-lTypeScriptAsyncRuntime");

        // A library says it allocates from the program's heap (`__tslang_heap_shared`, with the
        // entry points that find it), or a program on mimalloc refuses to load it - so every one
        // carries the marker, even one that never allocates and so would not pull it in
        // (TypeScript/ProcessHeap.h, librarySharesHeap). x86 decorates C names with an underscore.
        if (shared && winX86OrX64)
        {
            args.push_back(arch == llvm::Triple::x86 ? "-Wl,-include:___tslang_heap_shared"
                                                     : "-Wl,-include:__tslang_heap_shared");
        }

        // An executable writes a library's print() with its own stdout, so their lines keep their order and none
        // is left in a buffer of the library's (TypeScriptAsyncRuntime/ProgramOutput.cpp, #1997). Not with a
        // runtime older than that, which has none to export: its libraries keep their own, as they did.
        if (exportProgramPuts)
        {
            args.push_back("-Wl,-export:__tslang_puts");
        }

    }

    if (!win && !wasm)
    {
        // (a shared library of an ELF target is position-independent, as obj.cpp compiled it: #2580)
        if (!RM && shared && TheTriple.isOSBinFormatELF())
        {
            RM = llvm::Reloc::PIC_;
        }

        if (RM && *RM == llvm::Reloc::PIC_)
        {
            args.push_back("-fPIC");
            if (!shared)
            {
                args.push_back("-Wl,-pie");
            }
        }
        else
        {
            if (!shared)
            {
                args.push_back("-Wl,-no-pie");
            }
        }

        if (shared)
        {
            // something missing in .so compiling
            args.push_back("-Wl,--build-id");
        }

        // Each function and global is in a section of its own (obj.cpp): drop the ones nothing
        // reaches, as link.exe does by default. What a shared library exports, what the program
        // exports for the libraries it loads (--export-dynamic-symbol) and what a shared library on
        // the command line references (malloc from libc) all stay.
        args.push_back("-Wl,--gc-sections");

        // TODO: review some options
        args.push_back("-frtti");
        args.push_back("-fexceptions");
        if (android)
        {
            // libc++ and libc++abi, statically (the sysroot's libc++.a is a script naming both): the
            // binary keeps its C++ runtime to itself and the app ships no libc++_shared.so for it.
            // Bionic's libc has pthread and rt in it; there is no libcurl (the default library
            // builds http_stub.cpp for Android instead).
            args.push_back("-l:libc++.a");
            args.push_back("-lm");
            args.push_back("-ldl");
        }
        else
        {
            args.push_back("-lstdc++");
            args.push_back("-lm");
            args.push_back("-lpthread");
            args.push_back("-ldl");
            args.push_back("-lrt");
        }

        // No -lcurl: the default library's HTTP wrapper (http_linux.cpp) loads libcurl with dlopen
        // on the first request (GitHub #1212), so a program that never fetches doesn't depend on it.
        // A library built before that names -lcurl in its own ld script, which the linker follows.
        //args.push_back("-rdynamic"); // do we need it?
    }

    if (wasm && emscripten)
    {
        //args.push_back("--sysroot=C:/utils/emsdk/upstream/emscripten/cache/sysroot");
        emsdkSysRootPathOpt = concatIfNotEmpty("--sysroot=", getEMSDKSysRootPath());
        if (!emsdkSysRootPathOpt.empty())
        {
            args.push_back(emsdkSysRootPathOpt.c_str());
        }

        // the builtins library is added to the link below (emscriptenBuiltinsLib)
    }

    if (compileOptions.generateDebugInfo)
    {
        args.push_back("-g");
    }

    for (auto &extraArg : request.extraArgs)
    {
        args.push_back(extraArg.c_str());
    }

    // Create DiagnosticsEngine for the compiler driver
    auto diagOpts = createAndPopulateDiagOpts(args);
    llvm::IntrusiveRefCntPtr<clang::DiagnosticIDs> diagID(new clang::DiagnosticIDs());
    auto *diagClient = new typescript::tslang::TextDiagnosticPrinter(llvm::errs(), &*diagOpts);

    diagClient->setPrefix(
        std::string(llvm::sys::path::stem(driverPath)));

    clang::DiagnosticsEngine diags(diagID, *diagOpts, diagClient);

    // Prepare the driver
    clang::driver::Driver theDriver(driverPath,
                                    targetTriple, diags,
                                    "tslang LLVM compiler");

    theDriver.setTargetAndMode(targetAndMode);
    std::unique_ptr<clang::driver::Compilation> c(theDriver.BuildCompilation(args));

    if (wasm)
    {
        if (emscripten)
        {
            // the driver's own builtins (its resource folder's) out; Emscripten's in: libcompiler_rt.a, which
            // Emscripten 7 calls libclang_rt.builtins.a (GitHub #1144: "unable to find library -lcompiler_rt").
            // After the removal, which would take that name out too.
            removeCommandArgs(c.get(), {"clang_rt.builtins"});
            // the standalone library ahead of libc, as emcc -sSTANDALONE_WASM orders them: its time functions
            // (tzset, localtime_r, mktime, ...) are the ones taken, not libc's, which call Emscripten's JavaScript
            // (_tzset_js ...), which a standalone program has none of. The default library calls them.
            // Its memgrow build grows the memory as malloc needs it (emcc's -sALLOW_MEMORY_GROWTH): the plain one
            // keeps the memory the link gave, 128 KB for a small program, and the next malloc fails.
            auto sysroot = getEMSDKSysRootPath();
            insertCommandArgsBefore(c.get(), "-lc",
                                    {sysroot.empty() || emscriptenHasLib(sysroot, "libstandalonewasm-memgrow.a")
                                         ? "-lstandalonewasm-memgrow"
                                         : "-lstandalonewasm",
                                     "-lstubs"});
            llvm::SmallVector<const char *> libs{"-ldlmalloc", emscriptenBuiltinsLib(sysroot)};
            libs.append(emscriptenCxxRuntimeLibs(sysroot));
            addCommandArgs(c.get(), libs);
        }
        else
        {
            removeCommandArgs(c.get(), {"crt1.o", "-lc", "clang_rt.builtins"});
            addCommandArgs(c.get(), {"--no-entry", "--allow-undefined"});
            if (shared)
            {
                addCommandArgs(c.get(), {"--export-all"});
            }
            else
            {
                // A program exports what the host (tslang/test/wasm/host.mjs) starts it with, and the
                // functions it marks 'export' (ExportFixPass names those). --export-all rooted every
                // default-library function as well, so none of them was ever dropped: a program using
                // a Map came out ten times as large.
                addCommandArgs(c.get(), {"--export-table", "--export-if-defined=main",
                                         "--export-if-defined=__main_void", "--export-if-defined=__original_main",
                                         "--export-if-defined=__wasm_call_ctors", "--export-if-defined=__heap_base",
                                         "--export-if-defined=__tls_size", "--export-if-defined=__wasm_init_tls"});
            }

            if (compileOptions.wasmThreads || llvm::any_of(request.objects, startsWasmThread))
            {
                // threads: each runs the module in a worker of its own, on the one memory, which the host
                // makes and passes in; a shared memory needs a maximum (4 GB, 16 GB for memory64: V8's
                // limits). A worker sets its own stack, through __stack_pointer.
                addCommandArgs(c.get(), {"--shared-memory", "--import-memory",
                                         arch == llvm::Triple::wasm64 ? "--max-memory=17179869184" : "--max-memory=4294967296",
                                         "--export=__stack_pointer"});
            }
        }
    }

    llvm::SmallVector<std::pair<int, const clang::driver::Command *>, 4> failingCommands;

    if (!useWasmLdAsLldLink(c.get()))
    {
        return 1;
    }

    if (verbose.getValue())
        c->getJobs().Print(llvm::errs(), "\n", /*Quote=*/false);

    // A quiet link writes the linker's output to a file, shown only when the link fails: link.exe
    // says "Creating library ..." on stdout, which would land in the middle of a program's output.
    llvm::SmallString<256> linkerOutputFile;
    llvm::FileRemover linkerOutputRemover;
    if (request.quiet)
    {
        if (auto error = llvm::sys::fs::createTemporaryFile("tslang-link", "txt", linkerOutputFile))
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "could not create a file for the linker's output: " << error.message() << "\n";
            return 1;
        }

        linkerOutputRemover.setFile(linkerOutputFile);
        std::optional<llvm::StringRef> redirects[] = {std::nullopt, llvm::StringRef(linkerOutputFile), llvm::StringRef(linkerOutputFile)};
        c->Redirect(redirects);
    }

    // Run the driver
    int res = 1;
    bool isCrash = false;
    res = theDriver.ExecuteCompilation(*c, failingCommands);

    if (request.quiet && (res != 0 || !failingCommands.empty()))
    {
        if (auto linkerOutput = llvm::MemoryBuffer::getFile(linkerOutputFile, /*IsText=*/true))
        {
            llvm::errs() << (*linkerOutput)->getBuffer();
        }
    }

    for (const auto &p : failingCommands)
    {
        int commandRes = p.first;
        const clang::driver::Command *failingCommand = p.second;
        if (!res)
            res = commandRes;

        // If result status is < 0 (e.g. when sys::ExecuteAndWait returns -1),
        // then the driver command signalled an error. On Windows, abort will
        // return an exit code of 3. In these cases, generate additional diagnostic
        // information if possible.
        isCrash = commandRes < 0;
#ifdef _WIN32
        isCrash |= commandRes == 3;
#endif
        if (isCrash)
        {
            theDriver.generateCompilationDiagnostics(*c, *failingCommand);
            break;
        }
    }


    // A binary linked against gc.dll does not start without it, so put it beside the output.
    if (res == 0 && useSharedGC)
    {
        auto outputDir = llvm::sys::path::parent_path(request.output);
        llvm::SmallString<256> destination(outputDir.empty() ? "." : outputDir);
        llvm::sys::path::append(destination, "gc.dll");

        bool sameFile = false;
        if (gcDllPath.empty())
        {
            llvm::WithColor::warning(llvm::errs(), "tslang")
                << "linked against gc.dll, but no gc.dll was found next to '" << gcSharedLibPath
                << "' or in its '../bin'; ship gc.dll beside '" << request.output << "'\n";
        }
        else if (llvm::sys::fs::equivalent(gcDllPath, destination, sameFile) || !sameFile)
        {
            if (auto error = llvm::sys::fs::copy_file(gcDllPath, destination))
            {
                llvm::WithColor::warning(llvm::errs(), "tslang")
                    << "could not copy '" << gcDllPath << "' to '" << destination << "': " << error.message()
                    << "; ship gc.dll beside '" << request.output << "'\n";
            }
        }
    }

    // If we have multiple failing commands, we return the result of the first
    // failing command.
    return res;
}
