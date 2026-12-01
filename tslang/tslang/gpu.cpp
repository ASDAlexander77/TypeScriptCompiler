// gpuLaunch (GPU prototype): the kernels a program launches, compiled for the GPU and embedded in the program.
//
// MLIRGen (mlirGenGpuLaunch) turns `gpuLaunch(kernel, n, ...args)` into a call of a declared stub
// `__tslang_gpu_launch|<kernel>|<kinds>`; `@kernel` marks the kernel with the attribute "tslang.gpu_kernel".
// Here, on the program's LLVM module before it is optimized:
//   1. a copy of the module becomes the device module: per kernel an entry `__gpu_<kernel>(i32 n, args...)`
//      that runs `kernel(i, args...)` for the thread's i < n; everything else internal, so what the kernels do
//      not reach is dropped; compiled for the GPU
//   2. the device code is a constant of the program, and each stub call a call of the runtime's launcher
//      (lib/TypeScriptAsyncRuntime/GpuRuntime.c) with it: (code, entry, n, argc, kinds, args)
// The kernel stays an ordinary function of the program as well, so `kernel(i, ...)` still runs on the CPU.
// The same happens for --emit=jit (getTransformer runs here first for every path); there the launchers are
// tslang's own copies (jit.cpp), and the JIT cache keys its objects on TSLANG_GPU_ARCH.
//
// Two GPUs, chosen by TSLANG_GPU_ARCH (sm_75 when it is not set):
//   NVIDIA (sm_*):  nvptx64 -> PTX text, which the CUDA driver compiles for the GPU it runs on (PTX is forward
//                   compatible, so sm_75 runs on Turing and newer); __tslang_cuda_launch
//   AMD (gfx*):     amdgcn -> an object linked by ld.lld into a code object for exactly that GPU (gfx1100, ...);
//                   __tslang_hip_launch. ld.lld is TSLANG_LLD, or found next to tslang, in the HIP SDK
//                   (HIP_PATH) or on PATH; failing that, the wasm-ld next to tslang (the same lld, run with
//                   `-flavor gnu`), which tslang's release package has.
// TSLANG_GPU_DUMP writes the device code (the PTX, or the code object) to the file it names.
//
// The device code is what the kernel's own LLVM IR is: an array is its { data, length, capacity } header, which
// the runtime copies to the GPU. A write past an array's end, which would grow it, traps on the GPU instead.
// A kernel that calls anything not in the program (the GC, the C library) is refused here, by name.

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <map>
#include <set>

#define STUB_PREFIX "__tslang_gpu_launch|"
#define KERNEL_ATTR "tslang.gpu_kernel"

namespace
{

struct LaunchStub
{
    llvm::Function *stub;
    std::string kernelName;
    llvm::SmallVector<int32_t> kinds;
};

// the GPU the kernels are compiled for
struct GpuTarget
{
    bool amd;
    std::string arch;

    static GpuTarget fromEnvironment()
    {
        std::string arch = "sm_75";
        if (auto fromEnv = llvm::sys::Process::GetEnv("TSLANG_GPU_ARCH"); fromEnv && !fromEnv->empty())
        {
            arch = *fromEnv;
        }

        return {llvm::StringRef(arch).starts_with("gfx"), arch};
    }

    const char *launcher() const
    {
        return amd ? "__tslang_hip_launch" : "__tslang_cuda_launch";
    }
};

std::string entryName(llvm::StringRef kernelName)
{
    // PTX names: letters, digits, _ and $ (a `.` in a tslang name is not one)
    std::string name = "__gpu_";
    for (auto c : kernelName)
    {
        name += (llvm::isAlnum(c) || c == '_' || c == '$') ? c : '_';
    }

    return name;
}

llvm::Error makeError(const llvm::Twine &message)
{
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "gpuLaunch: " + message);
}

// the thread's index, i = block index * block size + thread index in the block
llvm::Value *threadIndex(llvm::IRBuilder<> &builder, const GpuTarget &target)
{
    if (!target.amd)
    {
        auto tid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x, {});
        auto ctaid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_x, {});
        auto ntid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_ntid_x, {});
        return builder.CreateAdd(builder.CreateMul(ctaid, ntid), tid, "i");
    }

    // the block size is the dispatch packet's workgroup_size_x (a u16 at byte 4 of hsa_kernel_dispatch_packet_t)
    auto workitem = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_workitem_id_x, {});
    auto workgroup = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_workgroup_id_x, {});
    auto packet = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_dispatch_ptr, {});
    auto sizeAddress = builder.CreateConstInBoundsGEP1_64(builder.getInt8Ty(), packet, 4);
    auto size = builder.CreateZExt(builder.CreateAlignedLoad(builder.getInt16Ty(), sizeAddress, llvm::Align(4)),
                                   builder.getInt32Ty());
    return builder.CreateAdd(builder.CreateMul(workgroup, size), workitem, "i");
}

// AMD keeps its stack in address space 5 and its globals in 1, where the host's IR has them in 0 (generic): each
// moves there, and its uses read it through a cast to generic
void moveToAmdAddressSpaces(llvm::Module &device)
{
    const unsigned globalSpace = 1;
    const unsigned privateSpace = 5;

    for (auto &global : llvm::make_early_inc_range(device.globals()))
    {
        if (global.getAddressSpace() != 0)
        {
            continue;
        }

        auto moved = new llvm::GlobalVariable(device, global.getValueType(), global.isConstant(), global.getLinkage(),
                                              global.hasInitializer() ? global.getInitializer() : nullptr, "",
                                              nullptr, llvm::GlobalValue::NotThreadLocal, globalSpace);
        moved->takeName(&global);
        moved->setAlignment(global.getAlign());
        global.replaceAllUsesWith(llvm::ConstantExpr::getAddrSpaceCast(moved, global.getType()));
        global.eraseFromParent();
    }

    llvm::SmallVector<llvm::AllocaInst *> allocas;
    for (auto &function : device)
    {
        for (auto &inst : llvm::instructions(function))
        {
            if (auto alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst); alloca && alloca->getAddressSpace() != privateSpace)
            {
                allocas.push_back(alloca);
            }
        }
    }

    for (auto alloca : allocas)
    {
        llvm::IRBuilder<> builder(alloca);
        auto moved = builder.CreateAlloca(alloca->getAllocatedType(), privateSpace, alloca->getArraySize());
        moved->setAlignment(alloca->getAlign());
        moved->takeName(alloca);
        alloca->replaceAllUsesWith(builder.CreateAddrSpaceCast(moved, alloca->getType()));
        alloca->eraseFromParent();
    }
}

// ld.lld, which links AMD's object into a loadable code object
struct Lld
{
    std::string path;
    // another name of the same lld (wasm-ld, which tslang's package has for wasm): `-flavor gnu` makes it ld.lld
    bool needsGnuFlavor;
};

std::optional<Lld> findLld()
{
    if (auto fromEnv = llvm::sys::Process::GetEnv("TSLANG_LLD"); fromEnv && !fromEnv->empty())
    {
        return Lld{*fromEnv, !llvm::sys::path::stem(*fromEnv).starts_with("ld.lld")};
    }

    llvm::SmallVector<std::string> dirs;
    auto self = llvm::sys::fs::getMainExecutable(nullptr, nullptr);
    if (!self.empty())
    {
        dirs.push_back(llvm::sys::path::parent_path(self).str());
    }

    if (auto hip = llvm::sys::Process::GetEnv("HIP_PATH"); hip && !hip->empty())
    {
        llvm::SmallString<256> bin(*hip);
        llvm::sys::path::append(bin, "bin");
        dirs.push_back(bin.str().str());
    }

    llvm::SmallVector<llvm::StringRef> dirRefs(dirs.begin(), dirs.end());
    if (auto found = llvm::sys::findProgramByName("ld.lld", dirRefs))
    {
        return Lld{*found, false};
    }

    if (auto found = llvm::sys::findProgramByName("ld.lld"))
    {
        return Lld{*found, false};
    }

    // the wasm-ld tslang's package has next to tslang (or on PATH): the same lld
    for (auto name : {"wasm-ld", "lld"})
    {
        if (auto found = llvm::sys::findProgramByName(name, dirRefs))
        {
            return Lld{*found, true};
        }

        if (auto found = llvm::sys::findProgramByName(name))
        {
            return Lld{*found, true};
        }
    }

    return std::nullopt;
}

llvm::Expected<std::string> linkCodeObject(llvm::StringRef object)
{
    auto lld = findLld();
    if (!lld)
    {
        return makeError("AMD GPU code needs lld: set TSLANG_LLD, or put ld.lld (or wasm-ld) next to tslang or "
                         "on PATH (the HIP SDK has one)");
    }

    llvm::SmallString<128> objectPath;
    llvm::SmallString<128> codeObjectPath;
    if (auto ec = llvm::sys::fs::createTemporaryFile("tslang-gpu", "o", objectPath))
    {
        return makeError("cannot create a temporary file: " + ec.message());
    }

    llvm::FileRemover removeObject(objectPath);
    if (auto ec = llvm::sys::fs::createTemporaryFile("tslang-gpu", "hsaco", codeObjectPath))
    {
        return makeError("cannot create a temporary file: " + ec.message());
    }

    llvm::FileRemover removeCodeObject(codeObjectPath);
    {
        std::error_code ec;
        llvm::raw_fd_ostream out(objectPath, ec, llvm::sys::fs::OF_None);
        if (ec)
        {
            return makeError("cannot write " + objectPath + ": " + ec.message());
        }

        out << object;
    }

    // `-flavor` has to come first
    llvm::SmallVector<llvm::StringRef> args{lld->path};
    if (lld->needsGnuFlavor)
    {
        args.append({"-flavor", "gnu"});
    }

    args.append({"-shared", "--no-undefined", "-o", codeObjectPath, objectPath});
    std::string message;
    if (auto rc = llvm::sys::ExecuteAndWait(lld->path, args, std::nullopt, {}, 0, 0, &message); rc != 0)
    {
        return makeError("lld (" + lld->path + ") could not link the AMD code object" +
                         (message.empty() ? "" : ": " + message));
    }

    auto codeObject = llvm::MemoryBuffer::getFile(codeObjectPath);
    if (!codeObject)
    {
        return makeError("cannot read " + codeObjectPath + ": " + codeObject.getError().message());
    }

    return (*codeObject)->getBuffer().str();
}

// the device module: the kernels and what they reach, compiled for the GPU
llvm::Expected<std::string> compileKernels(llvm::Module &hostModule, const std::set<std::string> &kernelNames,
                                           const GpuTarget &target)
{
#ifndef TSLANG_TARGET_NVPTX
    if (!target.amd)
    {
        return makeError("this tslang is built without LLVM's NVPTX backend (NVIDIA GPUs)");
    }
#endif
#ifndef TSLANG_TARGET_AMDGPU
    if (target.amd)
    {
        return makeError("this tslang is built without LLVM's AMDGPU backend (AMD GPUs)");
    }
#endif

    auto device = llvm::CloneModule(hostModule);

    // nothing of the host's: its constructors, what it keeps alive, its debug info, its comdats
    for (auto name : {"llvm.global_ctors", "llvm.global_dtors", "llvm.used", "llvm.compiler.used"})
    {
        if (auto global = device->getGlobalVariable(name))
        {
            global->eraseFromParent();
        }
    }

    llvm::StripDebugInfo(*device);

    // a write past an array's end grows it on the CPU (the heap): on the GPU it traps
    llvm::SmallVector<llvm::CallInst *> growCalls;
    for (auto &function : *device)
    {
        for (auto &inst : llvm::instructions(function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(&inst))
            {
                if (auto callee = call->getCalledFunction(); callee && callee->getName().starts_with(".array_grow."))
                {
                    growCalls.push_back(call);
                }
            }
        }
    }

    for (auto call : growCalls)
    {
        llvm::IRBuilder<> builder(call);
        builder.CreateIntrinsic(llvm::Intrinsic::trap, {});
        call->eraseFromParent();
    }

    // per kernel, its entry: if (i < n) kernel(i, args...)
    auto &context = device->getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    std::set<std::string> entries;
    for (auto &kernelName : kernelNames)
    {
        auto kernel = device->getFunction(kernelName);
        if (!kernel || kernel->isDeclaration())
        {
            return makeError("the kernel '" + kernelName + "' has no body in this module");
        }

        llvm::SmallVector<llvm::Type *> params{i32};
        for (auto &arg : llvm::drop_begin(kernel->args()))
        {
            params.push_back(arg.getType());
        }

        auto entryType = llvm::FunctionType::get(llvm::Type::getVoidTy(context), params, false);
        auto name = entryName(kernelName);
        auto entry = llvm::Function::Create(entryType, llvm::GlobalValue::ExternalLinkage, name, *device);
        if (target.amd)
        {
            entry->setCallingConv(llvm::CallingConv::AMDGPU_KERNEL);
            // the runtime launches blocks of 256
            entry->addFnAttr("amdgpu-flat-work-group-size", "1,256");
        }
        else
        {
            entry->setCallingConv(llvm::CallingConv::PTX_Kernel);
        }

        entries.insert(name);

        auto entryBlock = llvm::BasicBlock::Create(context, "entry", entry);
        auto runBlock = llvm::BasicBlock::Create(context, "run", entry);
        auto doneBlock = llvm::BasicBlock::Create(context, "done", entry);
        llvm::IRBuilder<> builder(entryBlock);
        auto index = threadIndex(builder, target);
        builder.CreateCondBr(builder.CreateICmpSLT(index, entry->getArg(0)), runBlock, doneBlock);

        builder.SetInsertPoint(runBlock);
        llvm::SmallVector<llvm::Value *> callArgs{builder.CreateZExtOrTrunc(index, kernel->getArg(0)->getType())};
        for (auto &arg : llvm::drop_begin(entry->args()))
        {
            callArgs.push_back(&arg);
        }

        builder.CreateCall(kernel, callArgs);
        builder.CreateBr(doneBlock);

        builder.SetInsertPoint(doneBlock);
        builder.CreateRetVoid();
    }

    // everything but the entries internal (what they do not reach goes), and nothing of the host's ABI
    for (auto &function : *device)
    {
        if (!function.isDeclaration() && !entries.count(function.getName().str()))
        {
            function.setLinkage(llvm::GlobalValue::InternalLinkage);
        }

        function.setComdat(nullptr);
        function.setDLLStorageClass(llvm::GlobalValue::DefaultStorageClass);
        function.setPersonalityFn(nullptr);
        function.removeFnAttr("target-cpu");
        function.removeFnAttr("target-features");
        function.removeFnAttr("tune-cpu");
        function.removeFnAttr(llvm::Attribute::UWTable);
    }

    for (auto &global : device->globals())
    {
        if (!global.isDeclaration())
        {
            global.setLinkage(llvm::GlobalValue::InternalLinkage);
        }

        global.setComdat(nullptr);
        global.setDLLStorageClass(llvm::GlobalValue::DefaultStorageClass);
        global.setSection("");
    }

    for (auto &alias : llvm::make_early_inc_range(device->aliases()))
    {
        alias.replaceAllUsesWith(alias.getAliasee());
        alias.eraseFromParent();
    }

    device->getComdatSymbolTable().clear();

    llvm::ModuleAnalysisManager dceAnalyses;
    llvm::GlobalDCEPass().run(*device, dceAnalyses);

    // the kernel subset: what is left to call is the GPU's own (llvm.* intrinsics), or it is refused
    for (auto &function : *device)
    {
        if (function.isDeclaration() && !function.isIntrinsic() && !function.use_empty())
        {
            std::string users;
            for (auto user : function.users())
            {
                if (auto inst = llvm::dyn_cast<llvm::Instruction>(user))
                {
                    users = inst->getFunction()->getName().str();
                    break;
                }
            }

            return makeError("a kernel calls '" + function.getName() + "' (from '" + users +
                             "'), which does not run on the GPU");
        }
    }

    for (auto &global : device->globals())
    {
        if (global.isDeclaration() && !global.use_empty())
        {
            return makeError("a kernel reads '" + global.getName() + "', which is not on the GPU");
        }

        // a variable of the program is set when it runs (its initializer is the startup code's, which the GPU
        // does not run): on the GPU it would stay as it was compiled, and reading it as the program sees it
        // would be wrong, silently. Only constants (literal text, tables) go to the GPU.
        if (!global.isConstant() && !global.use_empty())
        {
            return makeError("a kernel reads the program's variable '" + global.getName() +
                             "', which the GPU does not share: pass it to the kernel as an argument");
        }
    }

    llvm::Triple triple(target.amd ? "amdgcn-amd-amdhsa" : "nvptx64-nvidia-cuda");
    std::string error;
    auto llvmTarget = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!llvmTarget)
    {
        return makeError(error);
    }

    llvm::TargetOptions options;
    std::unique_ptr<llvm::TargetMachine> machine(llvmTarget->createTargetMachine(
        triple, target.arch, "", options, target.amd ? llvm::Reloc::PIC_ : llvm::Reloc::Static, std::nullopt,
        llvm::CodeGenOptLevel::Aggressive));
    if (!machine)
    {
        return makeError("no " + triple.str() + " target machine for '" + target.arch + "'");
    }

    device->setTargetTriple(triple);
    device->setDataLayout(machine->createDataLayout());
    if (target.amd)
    {
        moveToAmdAddressSpaces(*device);
        // code object v5 (ROCm 5.0 and newer load it), not LLVM's newer default v6, which older ROCm refuses
        device->addModuleFlag(llvm::Module::Error, "amdhsa_code_object_version", 500);
    }

    std::string verifyErrors;
    llvm::raw_string_ostream verifyStream(verifyErrors);
    if (llvm::verifyModule(*device, &verifyStream))
    {
        return makeError("the device module is not valid: " + verifyErrors);
    }

    // O3: the kernel inlined into its entry, its locals in registers
    {
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;
        llvm::PassBuilder passBuilder(machine.get());
        passBuilder.registerModuleAnalyses(mam);
        passBuilder.registerCGSCCAnalyses(cgam);
        passBuilder.registerFunctionAnalyses(fam);
        passBuilder.registerLoopAnalyses(lam);
        passBuilder.crossRegisterProxies(lam, fam, cgam, mam);
        passBuilder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3).run(*device, mam);
    }

    // NVIDIA: PTX text; AMD: an object, linked into a code object below
    llvm::SmallString<0> emitted;
    llvm::raw_svector_ostream emittedStream(emitted);
    llvm::legacy::PassManager codegen;
    if (machine->addPassesToEmitFile(codegen, emittedStream, nullptr,
                                     target.amd ? llvm::CodeGenFileType::ObjectFile
                                                : llvm::CodeGenFileType::AssemblyFile))
    {
        return makeError("the " + triple.str() + " backend cannot emit code");
    }

    codegen.run(*device);

    std::string code;
    if (target.amd)
    {
        auto codeObject = linkCodeObject(emitted);
        if (!codeObject)
        {
            return codeObject.takeError();
        }

        code = std::move(*codeObject);
    }
    else
    {
        code = emitted.str().str();
    }

    if (auto dumpTo = llvm::sys::Process::GetEnv("TSLANG_GPU_DUMP"); dumpTo && !dumpTo->empty())
    {
        std::error_code ec;
        llvm::raw_fd_ostream out(*dumpTo, ec, llvm::sys::fs::OF_None);
        if (!ec)
        {
            out << code;
        }
    }

    return code;
}

} // namespace

llvm::Error outlineGpuKernels(llvm::Module &module)
{
    std::vector<LaunchStub> stubs;
    for (auto &function : module)
    {
        auto name = function.getName();
        if (!function.isDeclaration() || !name.starts_with(STUB_PREFIX))
        {
            continue;
        }

        auto [kernelName, kindsText] = name.drop_front(sizeof(STUB_PREFIX) - 1).rsplit('|');
        LaunchStub stub{&function, kernelName.str(), {}};
        llvm::SmallVector<llvm::StringRef> kinds;
        kindsText.split(kinds, ',', -1, false);
        for (auto kind : kinds)
        {
            int32_t value = 0;
            if (kind.getAsInteger(10, value))
            {
                return makeError("bad launch stub " + name);
            }

            stub.kinds.push_back(value);
        }

        // the kernel is the launch's first argument (by name it may not be there: the JIT's private functions
        // are inlined and dropped unless something refers to them)
        llvm::Function *kernel = nullptr;
        for (auto user : function.users())
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(user); call && call->arg_size() > 0)
            {
                kernel = llvm::dyn_cast<llvm::Function>(call->getArgOperand(0)->stripPointerCasts());
                break;
            }
        }

        if (function.use_empty())
        {
            continue;
        }

        if (!kernel || kernel->isDeclaration())
        {
            return makeError("'" + kernelName + "' is not a function of this program");
        }

        if (!kernel->hasFnAttribute(KERNEL_ATTR))
        {
            return makeError("'" + kernelName + "' is not a @kernel function");
        }

        stub.kernelName = kernel->getName().str();
        stubs.push_back(std::move(stub));
    }

    if (stubs.empty())
    {
        return llvm::Error::success();
    }

    std::set<std::string> kernelNames;
    for (auto &stub : stubs)
    {
        kernelNames.insert(stub.kernelName);
    }

    auto target = GpuTarget::fromEnvironment();
    auto code = compileKernels(module, kernelNames, target);
    if (!code)
    {
        return code.takeError();
    }

    // the host: the device code, and the launches
    auto &context = module.getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::getUnqual(context);
    auto launchType = llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr, ptr, i32, i32, ptr, ptr}, false);
    auto launch = module.getOrInsertFunction(target.launcher(), launchType);

    auto codeConstant = llvm::ConstantDataArray::getString(context, *code, true);
    auto codeGlobal = new llvm::GlobalVariable(module, codeConstant->getType(), true, llvm::GlobalValue::PrivateLinkage,
                                               codeConstant, ".gpu.code");
    // a code object is an ELF image the loader reads in place
    codeGlobal->setAlignment(llvm::Align(16));

    for (auto &stub : stubs)
    {
        auto entryConstant = llvm::ConstantDataArray::getString(context, entryName(stub.kernelName), true);
        auto entryGlobal = new llvm::GlobalVariable(module, entryConstant->getType(), true,
                                                    llvm::GlobalValue::PrivateLinkage, entryConstant, ".gpu.entry");
        auto argc = stub.kinds.size();
        auto kindsConstant = llvm::ConstantDataArray::get(context, llvm::ArrayRef<int32_t>(stub.kinds));
        auto kindsGlobal = new llvm::GlobalVariable(module, kindsConstant->getType(), true,
                                                    llvm::GlobalValue::PrivateLinkage, kindsConstant, ".gpu.kinds");

        for (auto user : llvm::make_early_inc_range(stub.stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            // (kernel, n, args...)
            if (!call || call->getCalledOperand() != stub.stub || call->arg_size() != argc + 2)
            {
                return makeError("the launch of '" + stub.kernelName + "' is not a direct call");
            }

            // the arguments, one int64 each, in a slot of the calling function's frame
            auto caller = call->getFunction();
            llvm::IRBuilder<> entryBuilder(&*caller->getEntryBlock().getFirstInsertionPt());
            auto argvType = llvm::ArrayType::get(i64, std::max<size_t>(argc, 1));
            auto argv = entryBuilder.CreateAlloca(argvType, nullptr, ".gpu.argv");

            llvm::IRBuilder<> builder(call);
            for (size_t k = 0; k < argc; k++)
            {
                auto arg = call->getArgOperand(k + 2);
                llvm::Value *slot;
                if (arg->getType()->isPointerTy())
                    slot = builder.CreatePtrToInt(arg, i64);
                else if (arg->getType()->isDoubleTy())
                    slot = builder.CreateBitCast(arg, i64);
                else if (arg->getType()->isFloatTy())
                    slot = builder.CreateZExt(builder.CreateBitCast(arg, i32), i64);
                else if (arg->getType()->isIntegerTy())
                    slot = builder.CreateSExtOrTrunc(arg, i64);
                else
                    return makeError("an argument of '" + stub.kernelName + "' is not a number or an array");

                builder.CreateStore(slot, builder.CreateConstInBoundsGEP2_32(argvType, argv, 0, k));
            }

            auto count = builder.CreateSExtOrTrunc(call->getArgOperand(1), i32);
            builder.CreateCall(launch,
                               {codeGlobal, entryGlobal, count, llvm::ConstantInt::get(i32, argc), kindsGlobal, argv});
            call->eraseFromParent();
        }

        stub.stub->eraseFromParent();
    }

    return llvm::Error::success();
}
