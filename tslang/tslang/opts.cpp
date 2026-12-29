#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/WithColor.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/TargetParser/Host.h"

#include "TypeScript/TypeScriptCompiler/Defines.h"
#include "TypeScript/DataStructs.h"
#include "TypeScript/TargetInfo.h"

#define DEBUG_TYPE "tslang"

namespace cl = llvm::cl;

extern cl::opt<std::string> inputFilename;
extern cl::opt<enum Action> emitAction;
extern cl::opt<enum MemoryModel> memoryModelOpt;
extern cl::opt<bool> atomicRCOpt;
extern cl::opt<OwnFallback> ownFallbackOpt;
extern cl::opt<bool> disableWarnings;
extern cl::opt<bool> generateDebugInfo;
extern cl::opt<bool> lldbDebugInfo;
extern cl::opt<std::string> TargetTriple;
extern cl::list<std::string> exportFilters;
extern cl::list<std::string> gpuArchs;
extern cl::opt<bool> enableBuiltins;
extern cl::opt<bool> noDefaultLib;
extern cl::opt<std::string> outputFilename;
extern cl::opt<bool> appendGCtorsToMethod;
extern cl::opt<bool> entryPoint;
extern cl::opt<bool> strictNullChecks;
extern cl::opt<std::string> jsxMode;
extern cl::opt<std::string> jsxFactory;
extern cl::opt<std::string> jsxFragmentFactory;
extern cl::opt<bool> embedExportDeclarationsAction;
extern cl::opt<bool> enableFastMath;
extern cl::opt<bool> fastReductions;
extern cl::opt<bool> checkReads;
extern cl::opt<bool> noAliasTags;
extern cl::opt<bool> noLoopSplitting;
extern cl::opt<bool> enableOpt;
extern cl::opt<std::string> sanitize;
extern cl::opt<bool> checkStringLength;
extern cl::opt<bool> jitCache;
extern cl::opt<bool> dumpObjectFile;

// obj
extern cl::opt<std::string> TargetTriple;

CompileOptions prepareOptions()
{
    auto moduleTargetTriple = TargetTriple.empty() 
        ? llvm::sys::getDefaultTargetTriple() 
        : llvm::Triple::normalize(TargetTriple);

    auto TheTriple = llvm::Triple(moduleTargetTriple);

    CompileOptions compileOptions;
    compileOptions.isJit = emitAction.getValue() == Action::RunJIT;
    compileOptions.findImportDepth = emitAction.getValue() == Action::DumpObj || emitAction.getValue() == Action::DumpAssembly;
    compileOptions.memoryModel = memoryModelOpt.getValue();
    compileOptions.atomicRC = atomicRCOpt.getValue();
    compileOptions.ownFallback = ownFallbackOpt.getValue();
    compileOptions.enableBuiltins = enableBuiltins.getValue();
    compileOptions.noDefaultLib = noDefaultLib.getValue();
    compileOptions.disableWarnings = disableWarnings.getValue();
    compileOptions.exportFilters.assign(exportFilters.begin(), exportFilters.end());
    compileOptions.gpuArchs.assign(gpuArchs.begin(), gpuArchs.end());
    if (compileOptions.gpuArchs.empty())
    {
        // the variable the prototype took the one GPU from
        if (auto fromEnv = llvm::sys::Process::GetEnv("TSLANG_GPU_ARCH"); fromEnv && !fromEnv->empty())
        {
            llvm::SmallVector<llvm::StringRef> archs;
            llvm::StringRef(*fromEnv).split(archs, ',', -1, false);
            for (auto arch : archs)
            {
                compileOptions.gpuArchs.push_back(arch.trim().str());
            }
        }
    }
    compileOptions.embedExportDeclarations = embedExportDeclarationsAction.getValue();
    compileOptions.generateDebugInfo = generateDebugInfo.getValue();
    compileOptions.lldbDebugInfo = lldbDebugInfo.getValue();
    compileOptions.moduleTargetTriple = moduleTargetTriple;
    compileOptions.isWindows = TheTriple.isKnownWindowsMSVCEnvironment();
    compileOptions.isAndroid = TheTriple.isAndroid();
    compileOptions.isWasm = TheTriple.getArch() == llvm::Triple::wasm64 || TheTriple.getArch() == llvm::Triple::wasm32;
    // Emscripten too, with its libc++abi as the C++ runtime (GitHub #1144: its objects had no catch at all)
    compileOptions.wasmExceptions = compileOptions.isWasm;
    compileOptions.targetInfo = TargetInfo::fromTriple(
        TheTriple, llvm::Triple(llvm::sys::getDefaultTargetTriple()));
    compileOptions.isExecutable = emitAction == Action::BuildExe;
    compileOptions.isDLL = emitAction == Action::BuildDll;
    // A DLL never gets one, whatever was asked for: its root initialization runs from the
    // global constructors and there is no program here to enter.
    compileOptions.generateEntryPoint = !compileOptions.isDLL &&
        (compileOptions.isJit || compileOptions.isExecutable || entryPoint.getValue());
    compileOptions.appendGCtorsToMethod = appendGCtorsToMethod.getValue();
    compileOptions.strictNullChecks = strictNullChecks.getValue();
    compileOptions.jsxMode = jsxMode.getValue();
    compileOptions.jsxFactory = jsxFactory.getValue();
    compileOptions.jsxFragmentFactory = jsxFragmentFactory.getValue();
    compileOptions.enableFastMath = enableFastMath.getValue();
    compileOptions.fastReductions = fastReductions.getValue();
    compileOptions.checkReads = checkReads.getValue();
    compileOptions.aliasTags = enableOpt.getValue() && !noAliasTags.getValue();
    compileOptions.loopSplitting = enableOpt.getValue() && !noLoopSplitting.getValue();
    compileOptions.sanitizeAddress = sanitize.getValue() == "address";
    compileOptions.checkStringLength = checkStringLength.getValue();
    // Not for a program read from stdin, which has no folder to keep it in, nor for
    // --dump-object-file, which writes the object the JIT makes of the one module.
    compileOptions.jitCache = compileOptions.isJit && jitCache.getValue() && inputFilename != "-" && !dumpObjectFile && !checkStringLength.getValue();
    compileOptions.sharesParses = compileOptions.jitCache;

    if (!outputFilename.empty())
    {
        llvm::SmallString<256> outputPath(outputFilename);
        llvm::sys::path::remove_filename(outputPath);    
        compileOptions.outputFolder = outputPath.str().str();
    }

    return compileOptions;
}
