#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Support/Timing.h"

// for dump obj
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicsWebAssembly.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/MC/MCTargetOptionsCommandFlags.h"
#include "llvm/Analysis/TargetLibraryInfo.h"

#include "llvm/TargetParser/Host.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/PrettyStackTrace.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/WithColor.h"

#include "TypeScript/TypeScriptCompiler/Defines.h"
#include "TypeScript/DataStructs.h"
#include "TypeScript/Defines.h"

#define DEBUG_TYPE "tslang"

namespace cl = llvm::cl;

extern cl::opt<enum Action> emitAction;
extern cl::opt<bool> enableOpt;
extern cl::opt<int> optLevel;
extern cl::opt<int> sizeLevel;
extern cl::opt<std::string> outputFilename;

std::string getDefaultOutputFileName(enum Action);
std::unique_ptr<llvm::ToolOutputFile> getOutputStream(enum Action, std::string, llvm::raw_ostream &);
int registerMLIRDialects(mlir::ModuleOp);
std::string takeLibraryDeclarations(llvm::Module &, llvm::StringRef);
int writeLibraryDeclarations(llvm::StringRef, llvm::StringRef);
namespace llvm { class TargetMachine; }
std::function<llvm::Error(llvm::Module *)> getTransformer(bool, int, int, CompileOptions &, llvm::TargetMachine *);

static llvm::codegen::RegisterCodeGenFlags CGF;

// Cmdline options
cl::OptionCategory ObjOrAssemblyCategory("OBJ/Assembly Options");

static cl::opt<bool> 
    DiscardValueNames("discard-value-names",
                    cl::desc("Discard names from Value (other than GlobalValue)."),
                    cl::init(false), cl::Hidden, cl::cat(ObjOrAssemblyCategory));

static cl::list<std::string> IncludeDirs("I", cl::desc("include search path"), cl::cat(ObjOrAssemblyCategory));

static cl::opt<std::string>
    BinutilsVersion("binutils-version", cl::Hidden,
                    cl::desc("Produced object files can use all ELF features "
                             "supported by this binutils version and newer."
                             "If -no-integrated-as is specified, the generated "
                             "assembly will consider GNU as support."
                             "'none' means that all ELF features can be used, "
                             "regardless of binutils support"), cl::cat(ObjOrAssemblyCategory));

// TODO: find out why we can't add our 1
// static cl::opt<bool>
//     NoIntegratedAssembler("no-integrated-as", cl::Hidden,
//                       cl::desc("Disable integrated assembler"), cl::cat(ObjOrAssemblyCategory));

static cl::opt<bool>
    PreserveComments("preserve-as-comments", cl::Hidden,
                     cl::desc("Preserve Comments in outputted assembly"),
                     cl::init(true), cl::cat(ObjOrAssemblyCategory));

cl::opt<std::string> TargetTriple("mtriple", 
                                  cl::desc("Override target triple for module"), 
                                  cl::cat(ObjOrAssemblyCategory));

static cl::opt<std::string> SplitDwarfFile("split-dwarf-file", 
                                            cl::desc("Specify the name of the .dwo file to encode in the DWARF output"), cl::cat(ObjOrAssemblyCategory));

static cl::opt<bool> NoVerify("disable-verify", cl::Hidden,
                              cl::desc("Do not verify input module"), cl::cat(ObjOrAssemblyCategory));

static cl::opt<bool> ShowMCEncoding("show-mc-encoding", cl::Hidden,
                                    cl::desc("Show encoding in .s output"), cl::cat(ObjOrAssemblyCategory));

static cl::opt<std::string> SplitDwarfOutputFile("split-dwarf-output", cl::Hidden,
                                                 cl::desc(".dwo output filename"), cl::value_desc("filename"));

static cl::opt<bool> DwarfDirectory("dwarf-directory", cl::Hidden,
                                    cl::desc("Use .file directives with an explicit directory"),
                                    cl::init(true), cl::cat(ObjOrAssemblyCategory));

static cl::opt<bool> AsmVerbose("asm-verbose",
                                cl::desc("Add comments to directives."),
                                cl::init(true), cl::cat(ObjOrAssemblyCategory));


// Records that there was an error: LLVMContext without a handler prints one and goes on, and the compile succeeded
// (#2633). Prints as it does, to the module's messages. An assembler's message comes here too.
struct LLCDiagnosticHandler : public llvm::DiagnosticHandler {
  bool *HasError;
  llvm::raw_ostream &Messages;
  LLCDiagnosticHandler(bool *HasErrorPtr, llvm::raw_ostream &MessageStream)
      : HasError(HasErrorPtr), Messages(MessageStream) {}
  bool handleDiagnostics(const llvm::DiagnosticInfo &DI) override {
    if (DI.getSeverity() == llvm::DS_Error)
      *HasError = true;

    if (auto *Remark = llvm::dyn_cast<llvm::DiagnosticInfoOptimizationBase>(&DI))
      // (a noisy one only with hotness information to sort them, as LLVMContext has it)
      if (!Remark->isEnabled() || (Remark->isVerbose() && !Remark->getHotness()))
        return true;

    llvm::DiagnosticPrinterRawOStream DP(Messages);
    Messages << llvm::LLVMContext::getDiagnosticMessagePrefix(DI.getSeverity()) << ": ";
    DI.print(DP);
    Messages << "\n";
    return true;
  }
};

static char mapToLevel(unsigned optLevel)
{
    switch (optLevel)
    {
    case 0:
        return '0';
    case 1:
        return '1';
    case 2:
        return '2';
    case 3:
        return '3';
    }

    return '0';
}

int setupTargetTriple(llvm::Module *llvmModule, std::unique_ptr<llvm::TargetMachine> &Target, llvm::TargetOptions &Options,
                      llvm::raw_ostream &messages)
{
    auto InitializeOptions = [&](const llvm::Triple &TheTriple) {
        Options = llvm::codegen::InitTargetOptionsFromCodeGenFlags(TheTriple);
        Options.BinutilsVersion = llvm::TargetMachine::parseBinutilsVersion(BinutilsVersion);
        Options.DisableIntegratedAS = false;
        // TODO: investigate
        //Options.DisableIntegratedAS = NoIntegratedAssembler;
        Options.MCOptions.ShowMCEncoding = ShowMCEncoding;
        Options.MCOptions.AsmVerbose = AsmVerbose;
        Options.MCOptions.PreserveAsmComments = PreserveComments;
        Options.MCOptions.IASSearchPaths = IncludeDirs;
        Options.MCOptions.SplitDwarfFile = SplitDwarfFile;
        if (DwarfDirectory.getPosition()) 
        {
            Options.MCOptions.MCUseDwarfDirectory =
            DwarfDirectory ? llvm::MCTargetOptions::EnableDwarfDirectory
                           : llvm::MCTargetOptions::DisableDwarfDirectory;
        } else {
            // -dwarf-directory is not set explicitly. Some assemblers
            // (e.g. GNU as or ptxas) do not support `.file directory'
            // syntax prior to DWARFv5. Let the target decide the default
            // value.
            Options.MCOptions.MCUseDwarfDirectory = llvm::MCTargetOptions::DefaultDwarfDirectory;
        }
    };

    std::optional<llvm::Reloc::Model> RM = llvm::codegen::getExplicitRelocModel();
    std::optional<llvm::CodeModel::Model> CM = llvm::codegen::getExplicitCodeModel();

    llvm::Triple TheTriple;
    const llvm::Target *TheTarget = nullptr;
    
    // If we are supposed to override the target triple, do so now.
    std::string llvmModuleTargetTriple = llvmModule->getTargetTriple().str();
    if (!TargetTriple.empty())
    {
        llvmModuleTargetTriple = llvm::Triple::normalize(TargetTriple);
    }
    
    TheTriple = llvm::Triple(llvmModuleTargetTriple);
    if (TheTriple.getTriple().empty())
    {
        TheTriple.setTriple(llvm::sys::getDefaultTargetTriple());
    }

    std::string Error;
    TheTarget = llvm::TargetRegistry::lookupTarget(llvm::codegen::getMArch(), TheTriple, Error);
    if (!TheTarget) 
    {
        llvm::WithColor::error(messages, "tslang") << Error;
        return -1;
    }

      // On AIX, setting the relocation model to anything other than PIC is
      // considered a user error.
    if (TheTriple.isOSAIX() && RM && *RM != llvm::Reloc::PIC_)
    {
        llvm::WithColor::error(messages, "tslang") << "invalid relocation model, AIX only supports PIC";
        return -1;
    }

    // Android executables must be PIE, and a shared library is PIC anyway: with LLVM's static
    // default the objects would not link (buildExe makes the same choice for the link).
    if (!RM && TheTriple.isAndroid())
    {
        RM = llvm::Reloc::PIC_;
    }

    // #2580: a shared library of an ELF target too. LLVM's default there is static, and what reads a table by an
    // index - a `switch` made a lookup table, the digits of a number's text - has an absolute relocation
    // (R_X86_64_32S) the linker refuses in a shared object.
    if (!RM && ::emitAction == Action::BuildDll && TheTriple.isOSBinFormatELF())
    {
        RM = llvm::Reloc::PIC_;
    }

    // TODO: research
    if (RM && *RM == llvm::Reloc::PIC_)
    {
        llvmModule->setPICLevel(llvm::PICLevel::Level::BigPIC);
        //llvmModule->setPIELevel(llvm::PIELevel::Level::Large);
    }

    auto CPUStr = llvm::codegen::getCPUStr(),
         FeaturesStr = llvm::codegen::getFeaturesStr();

    // wasm: try/catch is wasm exception handling - see WasmExceptionPass. The backend takes it from
    // -wasm-enable-eh (which picks the wasm exception model, prepareCodeGeneration), and the instructions from the
    // exception-handling feature. Emscripten too (GitHub #1144): without them every invoke was a call
    // and no catch was left; link it with emcc -fwasm-exceptions.
    if (TheTriple.isWasm())
    {
        FeaturesStr += FeaturesStr.empty() ? "+exception-handling" : ",+exception-handling";

        // Tail calls (Wasm 3.0, in every current browser and Node 20+): a `tail call` the optimizer
        // marked, in the block of its `ret`, becomes return_call / return_call_indirect. Put first,
        // so -mattr=-tail-call, which comes after it, turns it off (the last of a feature wins).
        FeaturesStr = "+tail-call," + FeaturesStr;

        // Threads share the module's memory: a program that starts one is linked with a shared memory
        // (see exe.cpp), which every object in it - the default library's too - must allow, by having
        // real atomics and passive data segments. Atomics work on an unshared memory as well.
        // Emscripten's too: a program linked with `em++ -pthread` has a shared memory, which wasm-ld
        // refuses an object without them ("--shared-memory is disallowed"), and one linked without
        // takes them as well (its default library is built with -pthread, either way).
        FeaturesStr += ",+atomics,+bulk-memory";
    }

    llvm::CodeGenOptLevel OLvl;
    // TODO: finish it, optimization
    // optimizing for size generates code as -O2 does, whatever the speed level: clang's -Os and -Oz
    auto codeGenLevel = !enableOpt ? '0' : (sizeLevel > 0 && optLevel > 0) ? '2' : mapToLevel(optLevel);
    if (auto Level = llvm::CodeGenOpt::parseLevel(codeGenLevel)) 
    {
        OLvl = *Level;
    } 
    else 
    {
        llvm::WithColor::error(messages, "tslang") << "invalid optimization level.\n";
        return 1;
    }

    InitializeOptions(TheTriple);

    // Every function and global in a section of its own (a COMDAT on Windows), as clang does with
    // -ffunction-sections -fdata-sections: the linker can then drop what a program never uses. Off,
    // a module is one section, and a program that calls one default-library function linked all of
    // lib.ts and, through its references, the RegExp, Date and HTTP wrappers too. --function-sections
    // / --data-sections given on the command line still win.
    auto &registeredOptions = llvm::cl::getRegisteredOptions();
    auto notGiven = [&](llvm::StringRef name) {
        auto it = registeredOptions.find(name);
        return it == registeredOptions.end() || it->second->getNumOccurrences() == 0;
    };
    if (notGiven("function-sections"))
    {
        Options.FunctionSections = true;
    }

    if (notGiven("data-sections"))
    {
        Options.DataSections = true;
    }

    // before the target machine is made: its MCAsmInfo takes the exception model from here, and
    // with none the code generator lowers every invoke to a call (see prepareCodeGeneration)
    if (TheTriple.isWasm())
    {
        Options.ExceptionModel = llvm::ExceptionHandling::Wasm;
    }

    Target =std::unique_ptr<llvm::TargetMachine>(TheTarget->createTargetMachine(
          TheTriple, CPUStr, FeaturesStr, Options, RM, CM, OLvl));
    assert(Target && "Could not allocate target machine!");

    assert(llvmModule && "Should have exited if we didn't have a module!");
    // TODO: seems it should be used in Target
    if (llvm::codegen::getFloatABIForCalls() != llvm::FloatABI::Default)
    {
        Options.FloatABIType = llvm::codegen::getFloatABIForCalls();
    }

    // setting values to module
    llvmModule->setDataLayout(Target->createDataLayout());
    llvmModule->setTargetTriple(TheTriple);

    // Override function attributes based on CPUStr, FeaturesStr, and command line flags.
    llvm::codegen::setFunctionAttributes(*llvmModule, CPUStr, FeaturesStr);

    return 0;
}

// wasm: memory.copy and memory.fill after the memory's size is brought up to date.
//
// V8 (Node 26, wasm32 and wasm64 alike) checks memory.copy and memory.fill against the size of a
// shared memory as this thread last saw it: right after another thread grew the memory, they trap
// ("memory access out of bounds") on a block that thread has just allocated - a queue's array after
// the other thread's push - while plain loads and stores see the new size at once. memory.size gives
// that same size, and memory.grow by 0 brings it up to date. So each llvm.memcpy, memmove and memset
// that becomes one of them (LLVM emits them once bulk-memory is on, which passive data segments - a
// shared memory - need, and has no switch for them alone) is a call to one of these internal
// functions instead: when the copy or fill reaches past memory.size, memory.grow 0 first. A copy of a
// small constant size is left alone: the backend expands it into loads and stores. (A byval
// argument's copy is the backend's own, but it is one thread's stack to its stack.)
static llvm::Function *getWasmMemoryFunction(llvm::Module &module, bool fill)
{
    auto name = fill ? "__tslang_wasm_memset" : "__tslang_wasm_memmove";
    if (auto *existing = module.getFunction(name))
    {
        return existing;
    }

    auto &context = module.getContext();
    auto *ptrTy = llvm::PointerType::get(context, 0);
    auto *sizeTy = module.getDataLayout().getIntPtrType(context);
    auto *i8Ty = llvm::Type::getInt8Ty(context);
    auto *i32Ty = llvm::Type::getInt32Ty(context);
    auto *i64Ty = llvm::Type::getInt64Ty(context);
    auto *fnTy = llvm::FunctionType::get(llvm::Type::getVoidTy(context),
                                         {ptrTy, fill ? (llvm::Type *)i8Ty : ptrTy, sizeTy}, false);
    auto *fn = llvm::Function::Create(fnTy, llvm::GlobalValue::InternalLinkage, name, module);
    fn->addFnAttr(llvm::Attribute::NoUnwind);

    auto *dst = fn->getArg(0);
    auto *second = fn->getArg(1);
    auto *count = fn->getArg(2);

    auto *entry = llvm::BasicBlock::Create(context, "entry", fn);
    auto *refresh = llvm::BasicBlock::Create(context, "refresh", fn);
    auto *copy = llvm::BasicBlock::Create(context, "copy", fn);
    llvm::IRBuilder<> builder(entry);

    // the end of what is touched, in 64 bits (a wasm32 memory's 65536 pages are 2^32 bytes)
    auto *last = builder.CreatePtrToInt(dst, sizeTy);
    if (!fill)
    {
        last = builder.CreateBinaryIntrinsic(llvm::Intrinsic::umax, last, builder.CreatePtrToInt(second, sizeTy));
    }

    auto *end = builder.CreateAdd(builder.CreateZExt(last, i64Ty), builder.CreateZExt(count, i64Ty));
    auto *zeroIndex = llvm::ConstantInt::get(i32Ty, 0);
    auto *pages = builder.CreateIntrinsic(llvm::Intrinsic::wasm_memory_size, {sizeTy}, {zeroIndex});
    auto *size = builder.CreateShl(builder.CreateZExt(pages, i64Ty), 16);
    builder.CreateCondBr(builder.CreateICmpUGT(end, size), refresh, copy);

    builder.SetInsertPoint(refresh);
    builder.CreateIntrinsic(llvm::Intrinsic::wasm_memory_grow, {sizeTy}, {zeroIndex, llvm::ConstantInt::get(sizeTy, 0)});
    builder.CreateBr(copy);

    // memory.copy or memory.fill: this function's own call isn't replaced
    builder.SetInsertPoint(copy);
    if (fill)
    {
        builder.CreateMemSet(dst, second, count, llvm::MaybeAlign(1));
    }
    else
    {
        builder.CreateMemMove(dst, llvm::MaybeAlign(1), second, llvm::MaybeAlign(1), count);
    }

    builder.CreateRetVoid();
    return fn;
}

static void replaceWasmBulkMemory(llvm::Module &module)
{
    // the backend expands a constant copy or fill this small (at most 4 stores of 8 bytes, as at -Os)
    // into loads and stores
    const uint64_t expandedSize = 32;

    llvm::SmallVector<llvm::MemIntrinsic *> calls;
    for (auto &function : module)
    {
        for (auto &instruction : llvm::instructions(function))
        {
            if (auto *call = llvm::dyn_cast<llvm::MemIntrinsic>(&instruction))
            {
                auto *size = llvm::dyn_cast<llvm::ConstantInt>(call->getLength());
                if (!size || size->getZExtValue() > expandedSize)
                {
                    calls.push_back(call);
                }
            }
        }
    }

    for (auto *call : calls)
    {
        auto fill = llvm::isa<llvm::MemSetInst>(call);
        auto *fn = getWasmMemoryFunction(module, fill);
        llvm::IRBuilder<> builder(call);
        auto *length = builder.CreateZExtOrTrunc(call->getLength(), fn->getArg(2)->getType());
        auto *second = fill ? llvm::cast<llvm::MemSetInst>(call)->getValue()
                            : llvm::cast<llvm::MemTransferInst>(call)->getSource();
        auto *replacement = builder.CreateCall(fn, {call->getDest(), second, length});
        replacement->setDebugLoc(call->getDebugLoc());
        call->eraseFromParent();
    }
}

// The object of a program's entry (the one defining main) asks the linker for the uncaught-exception reporter of
// TypeScriptAsyncRuntime (UncaughtException.cpp), which says what an exception nothing catches threw. tslang's own
// link asks for it with -include:__tslang_report_uncaught (exe.cpp); a link of the user's - link.exe with the
// libraries, as CMake does - did not, and the program ended with 0xC0000409 and no word (TSLANG_ISSUES 262).
// /ALTERNATENAME names a stand-in for a link without a runtime that has it (--no-default-lib, an older runtime):
// the linker takes it only when no library defines the reporter.
static void includeUncaughtReporter(llvm::Module &module, const llvm::Triple &triple)
{
    auto *mainFunction = module.getFunction("main");
    if (!mainFunction || mainFunction->isDeclaration())
    {
        return;
    }

    auto &context = module.getContext();
    const char *absentName = "__tslang_report_uncaught.absent";
    if (!module.getNamedGlobal(absentName))
    {
        auto *int32Type = llvm::Type::getInt32Ty(context);
        auto *absent = new llvm::GlobalVariable(module, int32Type, true, llvm::GlobalValue::LinkOnceODRLinkage,
                                                llvm::ConstantInt::get(int32Type, 0), absentName);
        absent->setComdat(module.getOrInsertComdat(absentName));
    }

    // 32-bit Windows decorates a C name with a leading underscore
    std::string prefix = triple.getArch() == llvm::Triple::x86 ? "_" : "";
    std::string reporter = prefix + "__tslang_report_uncaught";
    auto *options = module.getOrInsertNamedMetadata("llvm.linker.options");
    for (auto option : {"/INCLUDE:" + reporter, "/ALTERNATENAME:" + reporter + "=" + prefix + absentName})
    {
        options->addOperand(llvm::MDNode::get(context, llvm::MDString::get(context, option)));
    }
}

// Emscripten (GitHub #1144): C library functions declared without their C result - `puts`, which print calls and
// MLIR's assert lowering declares returning nothing, and the default library's `time` - get it. wasm-ld makes a
// call whose signature is not the definition's a trap: the Math static constructor's time() stopped every program
// before main. Not the other wasm targets: their C library is the host's (host.mjs), whose JavaScript returns
// undefined, which an i64 result would refuse.
static void fixEmscriptenCLibrarySignatures(llvm::Module &module)
{
    auto &context = module.getContext();
    auto *ptrTy = llvm::PointerType::get(context, 0);
    std::pair<llvm::StringRef, llvm::FunctionType *> fixes[] = {
        {"puts", llvm::FunctionType::get(llvm::Type::getInt32Ty(context), {ptrTy}, false)},
        {"time", llvm::FunctionType::get(llvm::Type::getInt64Ty(context), {ptrTy}, false)},
        // `declare function printf(format: string)`, which a program may write
        {"printf", llvm::FunctionType::get(llvm::Type::getInt32Ty(context), {ptrTy}, true)},
    };

    for (auto &[name, cType] : fixes)
    {
        auto *declared = module.getFunction(name);
        if (!declared || !declared->isDeclaration() || declared->getFunctionType() == cType ||
            !declared->getReturnType()->isVoidTy() || declared->arg_size() != cType->getNumParams() ||
            declared->isVarArg() != cType->isVarArg())
        {
            continue;
        }

        declared->setName(name + ".void");
        auto *fixed = llvm::Function::Create(cType, declared->getLinkage(), name, module);
        fixed->copyAttributesFrom(declared);
        fixed->setAttributes(llvm::AttributeList());
        for (auto *user : llvm::make_early_inc_range(declared->users()))
        {
            auto *call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call || call->getCalledOperand() != declared)
            {
                // taken as a value: what it points to is the C function, of whichever type it is called as
                user->replaceUsesOfWith(declared, fixed);
                continue;
            }

            llvm::IRBuilder<> builder(call);
            llvm::SmallVector<llvm::Value *> args(call->args());
            llvm::CallBase *replacement = nullptr;
            if (auto *invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                replacement = builder.CreateInvoke(fixed, invoke->getNormalDest(), invoke->getUnwindDest(), args);
            }
            else
            {
                replacement = builder.CreateCall(fixed, args);
            }

            replacement->setDebugLoc(call->getDebugLoc());
            // nothing reads a void call's result
            call->eraseFromParent();
        }

        if (declared->use_empty())
        {
            declared->eraseFromParent();
        }
    }
}

// A standalone Emscripten program (--emit=exe, exe.cpp) links the C library that grows the memory as malloc
// needs it, which then calls emscripten_notify_memory_growth: in an Emscripten JavaScript runtime, the hook that
// renews its views of the memory. A standalone program has none, and an import of it would keep a WASI runtime
// from instantiating the program, so it is defined here, doing nothing. Weak, and only for an executable tslang
// links itself: an object linked by em++ keeps the JavaScript runtime's.
static void defineEmscriptenMemoryGrowthHook(llvm::Module &module)
{
    constexpr llvm::StringLiteral name = "emscripten_notify_memory_growth";
    if (auto *existing = module.getFunction(name); existing && !existing->isDeclaration())
    {
        return;
    }

    auto &context = module.getContext();
    auto *type = llvm::FunctionType::get(llvm::Type::getVoidTy(context),
                                         {module.getDataLayout().getIntPtrType(context)}, false);
    auto callee = module.getOrInsertFunction(name, type);
    auto *hook = llvm::cast<llvm::Function>(callee.getCallee());
    hook->setLinkage(llvm::GlobalValue::WeakAnyLinkage);
    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", hook));
    builder.CreateRetVoid();
}

// Emscripten: a `main(argc, argv)` is named `__main_argc_argv`, as clang names it on wasm. Emscripten's C runtime
// calls that name (__main_void calls __main_argc_argv), and a standalone link failed with "undefined symbol: main".
static void renameEmscriptenMainWithArguments(llvm::Module &module)
{
    auto *main = module.getFunction("main");
    if (!main || main->isDeclaration() || main->arg_size() != 2 || module.getFunction("__main_argc_argv"))
    {
        return;
    }

    main->setName("__main_argc_argv");
}

mlir::TimingScope &compileTiming();

// A value copied whole (an object literal nesting others by value: `{ a: x12, b: x12, c: x12 }` is 3^13 fields)
// that is megabytes large: instruction selection ran out of stack on its load or store. Reported instead.
static bool reportOversizedValues(llvm::Module &module, llvm::raw_ostream &messages)
{
    constexpr uint64_t limit = 1 << 20;
    const auto &dataLayout = module.getDataLayout();
    auto isOversized = [&](llvm::Type *type) {
        return (type->isStructTy() || type->isArrayTy()) && type->isSized()
            && dataLayout.getTypeAllocSize(type).getKnownMinValue() > limit;
    };

    for (auto &function : module)
    {
        for (auto &block : function)
        {
            for (auto &instruction : block)
            {
                auto *oversized = isOversized(instruction.getType()) ? instruction.getType() : nullptr;
                for (auto &operand : instruction.operands())
                {
                    if (!oversized && isOversized(operand->getType()))
                    {
                        oversized = operand->getType();
                    }
                }

                if (oversized)
                {
                    llvm::WithColor::error(messages, "tslang")
                        << "'" << function.getName() << "' copies a value of "
                        << dataLayout.getTypeAllocSize(oversized).getKnownMinValue()
                        << " bytes, too large to copy whole (an object nesting others by value?)\n";
                    return true;
                }
            }
        }
    }

    return false;
}

// #1543: the module's global constructors as one, at compileOptions.constructorOrder. Each module counts its own from
// the same number (LAST_GLOBAL_CONSTRUCTOR_PRIORITY), and the linker sorts those of every object together, so a
// program's ran among, and before, those of the modules it imports: `const n = w.length` read an import's `w` not
// made yet. As one, a module's run together, the imports' before the program's (tslang.cpp gives each its place).
static void joinGlobalConstructors(llvm::Module &module, int order)
{
    auto *list = module.getNamedGlobal("llvm.global_ctors");
    auto *entries = list && list->hasInitializer() ? llvm::dyn_cast<llvm::ConstantArray>(list->getInitializer()) : nullptr;
    if (!entries)
    {
        return;
    }

    llvm::SmallVector<std::pair<uint64_t, llvm::Function *>> joined;
    llvm::SmallVector<llvm::Constant *> kept;
    for (auto &operand : entries->operands())
    {
        auto *entry = llvm::cast<llvm::Constant>(operand.get());
        auto *structEntry = llvm::dyn_cast<llvm::ConstantStruct>(entry);
        auto *priority = structEntry ? llvm::dyn_cast<llvm::ConstantInt>(structEntry->getOperand(0)) : nullptr;
        auto *function = structEntry ? llvm::dyn_cast<llvm::Function>(structEntry->getOperand(1)) : nullptr;
        // one tied to a symbol goes where that does; one before LAST is the runtime's (the collector's start)
        if (!priority || !function || priority->getZExtValue() < LAST_GLOBAL_CONSTRUCTOR_PRIORITY ||
            !structEntry->getOperand(2)->isNullValue() || !function->arg_empty() ||
            !function->getReturnType()->isVoidTy())
        {
            kept.push_back(entry);
            continue;
        }

        joined.push_back({priority->getZExtValue(), function});
    }

    if (joined.empty())
    {
        return;
    }

    llvm::stable_sort(joined, [](auto &left, auto &right) { return left.first < right.first; });

    auto &context = module.getContext();
    auto *first = joined.front().second;
    auto *all = llvm::Function::Create(first->getFunctionType(), llvm::GlobalValue::InternalLinkage,
                                       "__tslang_module_constructors", module);
    // (the target's, and unwind tables; not what is said of one constructor's body)
    for (auto kind : {llvm::Attribute::UWTable})
    {
        if (first->hasFnAttribute(kind))
        {
            all->addFnAttr(first->getFnAttribute(kind));
        }
    }
    for (auto name : {"target-cpu", "target-features", "frame-pointer"})
    {
        if (first->hasFnAttribute(name))
        {
            all->addFnAttr(first->getFnAttribute(name));
        }
    }

    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", all));
    for (auto &[priority, function] : joined)
    {
        builder.CreateCall(function)->setCallingConv(function->getCallingConv());
    }
    builder.CreateRetVoid();

    auto *entryType = llvm::cast<llvm::StructType>(entries->getType()->getElementType());
    kept.push_back(llvm::ConstantStruct::get(
        entryType, {llvm::ConstantInt::get(entryType->getElementType(0), order),
                    llvm::ConstantExpr::getPointerBitCastOrAddrSpaceCast(all, entryType->getElementType(1)),
                    llvm::Constant::getNullValue(entryType->getElementType(2))}));
    auto *type = llvm::ArrayType::get(entryType, kept.size());
    auto *replaced = new llvm::GlobalVariable(module, type, false, llvm::GlobalValue::AppendingLinkage,
                                              llvm::ConstantArray::get(type, kept));
    replaced->takeName(list);
    list->eraseFromParent();
}

// The .dwo file of a module: `path` for the program's own, `a-one.dwo` for `a.dwo` and the module `one` it imports. All
// of them wrote the one file, and the last module's debug information was all that was left (#2650)
static std::string moduleDwoPath(llvm::StringRef path, const CompileOptions &compileOptions)
{
    if (path.empty() || compileOptions.dwoModuleName.empty())
    {
        return path.str();
    }

    llvm::SmallString<256> modulePath(llvm::sys::path::parent_path(path));
    llvm::sys::path::append(modulePath, llvm::sys::path::stem(path) + "-" + compileOptions.dwoModuleName +
                                            llvm::sys::path::extension(path));
    return modulePath.str().str();
}

// What dumpObjOrAssembly needs of the whole process, set apart from it as modules are finished one beside another:
// called once, before the first of them.
void prepareCodeGeneration()
{
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    // the triple the modules are given (opts.cpp)
    auto triple = llvm::Triple(TargetTriple.empty() ? llvm::sys::getDefaultTargetTriple()
                                                    : llvm::Triple::normalize(TargetTriple));
    if (triple.isWasm())
    {
        auto &registeredOptions = llvm::cl::getRegisteredOptions();
        if (auto it = registeredOptions.find("wasm-enable-eh"); it != registeredOptions.end())
        {
            static_cast<llvm::cl::opt<bool> *>(it->second)->setValue(true);
        }
    }
}

int dumpObjOrAssembly(int argc, char **argv, enum Action emitAction, std::string outputFile, mlir::ModuleOp module, CompileOptions &compileOptions)
{
    registerMLIRDialects(module);

    auto &messages = compileOptions.messageStream();

    // Convert the module to LLVM IR in a new LLVM IR context.
    // Set a diagnostic handler that doesn't exit on the first error (#2633: it has to be the module's own context)
    bool HasError = false;
    llvm::LLVMContext llvmContext;
    llvmContext.setDiagnosticHandler(std::make_unique<LLCDiagnosticHandler>(&HasError, messages));
    auto translationTiming = compileTiming().nest("Translation to LLVM IR");
    std::unique_ptr<llvm::Module> llvmModule;
    {
        // what MLIR prints without a handler (errors alone), to the module's messages
        mlir::ScopedDiagnosticHandler translationMessages(module.getContext(), [&](mlir::Diagnostic &diag) {
            if (diag.getSeverity() != mlir::DiagnosticSeverity::Error)
            {
                return mlir::failure();
            }

            if (!llvm::isa<mlir::UnknownLoc>(diag.getLocation()))
            {
                messages << diag.getLocation() << ": ";
            }

            messages << "error: " << diag << '\n';
            return mlir::success();
        });
        llvmModule = mlir::translateModuleToLLVMIR(module, llvmContext);
    }

    translationTiming.stop();
    if (!llvmModule)
    {
        llvm::WithColor::error(messages, "tslang") << "Failed to emit LLVM IR\n";
        return -1;
    }

    // The declarations an importer reads go in a file beside the object (--emit=obj) or the
    // library linked from it (--emit=dll, exe.cpp), not in the binary.
    compileOptions.libraryDeclarations = takeLibraryDeclarations(*llvmModule, memoryModelName(compileOptions.memoryModel));
    if (compileOptions.constructorOrder)
    {
        joinGlobalConstructors(*llvmModule, compileOptions.constructorOrder);
    }

    //mlir::ExecutionEngine::setupTargetTriple(llvmModule.get());    

    llvm::TargetOptions Options;
    std::unique_ptr<llvm::TargetMachine> Target;
    auto retCode = setupTargetTriple(llvmModule.get(), Target, Options, messages);
    if (retCode != 0)
    {
        return retCode;
    }

    // 32-bit Windows: every function keeps its frame pointer. An uncaught exception's trace walks the chain
    // of them (TypeScript/UncaughtStackTrace.h) - x86 has no unwind tables - and without one in a function
    // its caller was missing from the trace; debuggers and profilers walk it too.
    if (auto triple = llvm::Triple(llvmModule->getTargetTriple());
        triple.getArch() == llvm::Triple::x86 && triple.isOSWindows())
    {
        llvmModule->setFramePointer(llvm::FramePointerKind::All);
        for (auto &function : *llvmModule)
        {
            if (!function.isDeclaration())
            {
                function.addFnAttr("frame-pointer", "all");
            }
        }
    }

    // Windows: the object defining main asks for the uncaught-exception reporter itself (TSLANG_ISSUES 262)
    if (auto triple = llvm::Triple(llvmModule->getTargetTriple()); triple.isWindowsMSVCEnvironment())
    {
        includeUncaughtReporter(*llvmModule, triple);
    }

    // before the optimizer, which crashed on what the verifier reports (a GEP into an unsized struct)
    if (!NoVerify && llvm::verifyModule(*llvmModule.get(), &messages))
    {
        llvm::WithColor::error(messages, "tslang") << "the LLVM IR made for the module is not valid\n";
        return -1;
    }

    if (reportOversizedValues(*llvmModule, messages))
    {
        return -1;
    }

    auto optimizationTiming = compileTiming().nest("LLVM optimization");
    auto optPipeline = getTransformer(enableOpt, optLevel, sizeLevel, compileOptions, Target.get());
    if (auto err = optPipeline(llvmModule.get()))
    {
        llvm::WithColor::error(messages, "tslang") << "Failed to optimize LLVM IR " << err << "\n";
        return -1;
    }

    optimizationTiming.stop();

    // reported already, by the handler
    if (HasError)
    {
        return 1;
    }

    // a wasm program that starts a thread (Thread.spawn, new Worker) is linked with a shared memory
    if (compileOptions.wasmExceptions && !llvm::Triple(llvmModule->getTargetTriple()).isOSEmscripten() &&
        llvmModule->getFunction("tslang_thread_spawn"))
    {
        compileOptions.wasmThreads = true;
    }

    // after the optimizations, which would inline the calls
    if (auto triple = llvm::Triple(llvmModule->getTargetTriple()); triple.isWasm() && !triple.isOSEmscripten())
    {
        replaceWasmBulkMemory(*llvmModule);
    }
    else if (triple.isOSEmscripten())
    {
        fixEmscriptenCLibrarySignatures(*llvmModule);
        renameEmscriptenMainWithArguments(*llvmModule);
        if (::emitAction == Action::BuildExe)
        {
            defineEmscriptenMemoryGrowthHook(*llvmModule);
        }
    }

    //
    // generate Obj
    //
    auto FDOut = getOutputStream(emitAction, outputFile, messages);
    if (!FDOut)
    {
        return -1;
    }

    // Ensure the filename is passed down to CodeViewDebug.
    Target->Options.ObjectFilenameForDebug = FDOut->outputFilename();

    std::unique_ptr<llvm::ToolOutputFile> DwoOut;
    if (!SplitDwarfOutputFile.empty()) {
        std::error_code EC;
        auto dwoPath = moduleDwoPath(SplitDwarfOutputFile, compileOptions);
        // (the name the object has for it)
        Target->Options.MCOptions.SplitDwarfFile = moduleDwoPath(SplitDwarfFile, compileOptions);
        DwoOut = std::make_unique<llvm::ToolOutputFile>(dwoPath, EC, llvm::sys::fs::OF_None);
        if (EC)
        {
            llvm::WithColor::error(messages, "tslang") << EC.message() << ": " << dwoPath << "\n";
            return -1;
        }
    }

    // Build up all of the passes that we want to do to the module.
    llvm::legacy::PassManager PM;

    // Add an appropriate TargetLibraryInfo pass for the module's triple.
    llvm::TargetLibraryInfoImpl TLII(llvm::Triple(llvmModule->getTargetTriple()));

    PM.add(new llvm::TargetLibraryInfoWrapperPass(TLII));

    if (!NoVerify && llvm::verifyModule(*llvmModule.get(), &messages))
    {
        llvm::WithColor::error(messages, "tslang") << "input module cannot be verified\n";
        return -1;        
    }

    auto fileFormat = emitAction == DumpObj ? llvm::CodeGenFileType::ObjectFile : emitAction == DumpAssembly ? llvm::CodeGenFileType::AssemblyFile : llvm::CodeGenFileType::Null;
    if (llvm::mc::getExplicitRelaxAll() && /*llvm::codegen::getFileType()*/ fileFormat != llvm::CodeGenFileType::ObjectFile)
    {
        llvm::WithColor::warning(messages, "tslang") << ": warning: ignoring -mc-relax-all because filetype != obj";
    }

    {
        llvm::raw_pwrite_stream *OS = &FDOut->os();

        // Manually do the buffering rather than using buffer_ostream,
        // so we can memcmp the contents in CompileTwice mode
        llvm::SmallVector<char, 0> Buffer;
        std::unique_ptr<llvm::raw_svector_ostream> BOS;
        if ((/*llvm::codegen::getFileType()*/ fileFormat != llvm::CodeGenFileType::AssemblyFile &&
            !FDOut->os().supportsSeeking())) 
        {
            BOS = std::make_unique<llvm::raw_svector_ostream>(Buffer);
            OS = BOS.get();
        }

        auto *MMIWP = new llvm::MachineModuleInfoWrapperPass(Target.get());

        if (Target->addPassesToEmitFile(
                        PM, *OS, DwoOut ? &DwoOut->os() : nullptr,
                        fileFormat /*llvm::codegen::getFileType()*/, true, MMIWP))
        {
            llvm::WithColor::error(messages, "tslang") << "target does not support generation of this file type\n";
        }

        const_cast<llvm::TargetLoweringObjectFile *>(Target->getObjFileLowering())->Initialize(MMIWP->getMMI().getContext(), *Target);

        // Before executing passes, print the final values of the LLVM options.
        //llvm::cl::PrintOptionValues();

        {
            auto emissionTiming = compileTiming().nest("Code emission");
            PM.run(*llvmModule.get());
        }

        if (HasError)
        {
            llvm::WithColor::error(messages, "tslang") << "diagnostic error(s)\n";
            return 1;
        }

        if (BOS) 
        {
            FDOut->os() << Buffer;
        }
    }

    // (written once the object is made: a compile that failed leaves neither, #2633)
    if (::emitAction == Action::DumpObj && emitAction == Action::DumpObj)
    {
        if (auto result = writeLibraryDeclarations(outputFile, compileOptions.libraryDeclarations))
        {
            return result;
        }
    }

    // Declare success.
    FDOut->keep();
    if (DwoOut)
    {
        DwoOut->keep();
    }

    return 0;
}

int dumpObjOrAssembly(int argc, char **argv, mlir::ModuleOp module, CompileOptions &compileOptions)
{
    std::string fileOutput = outputFilename.empty() ? getDefaultOutputFileName(emitAction) : outputFilename;
    return dumpObjOrAssembly(argc, argv, emitAction, fileOutput, module, compileOptions);
}
