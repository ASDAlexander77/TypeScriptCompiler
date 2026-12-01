// gpuLaunch (GPU prototype): the kernels a program launches, compiled to PTX and embedded in the program.
//
// MLIRGen (mlirGenGpuLaunch) turns `gpuLaunch(kernel, n, ...args)` into a call of a declared stub
// `__tslang_gpu_launch|<kernel>|<kinds>`; `@kernel` marks the kernel with the attribute "tslang.gpu_kernel".
// Here, on the program's LLVM module before it is optimized:
//   1. a copy of the module becomes the device module: per kernel a `ptx_kernel` entry
//      `__gpu_<kernel>(i32 n, args...)` that runs `kernel(i, args...)` for the thread's i < n; everything else
//      internal, so what the kernels do not reach is dropped; compiled for nvptx64 to PTX
//   2. the PTX is a constant of the program, and each stub call a call of the runtime's
//      __tslang_gpu_launch(ptx, entry, n, argc, kinds, args) (lib/TypeScriptAsyncRuntime/GpuRuntime.c)
// The kernel stays an ordinary function of the program as well, so `kernel(i, ...)` still runs on the CPU.
//
// The device code is what the kernel's own LLVM IR is: an array is its { data, length, capacity } header, which
// the runtime copies to the GPU. A write past an array's end, which would grow it, traps on the GPU instead.
// A kernel that calls anything not in the program (the GC, the C library) is refused here, by name.

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Process.h"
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

// the device module: the kernels and what they reach, compiled to PTX
llvm::Expected<std::string> compileKernels(llvm::Module &hostModule, const std::set<std::string> &kernelNames)
{
#ifndef TSLANG_TARGET_NVPTX
    return makeError("this tslang is built without LLVM's NVPTX backend");
#else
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
        for (auto &block : function)
        {
            for (auto &inst : block)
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
    }

    for (auto call : growCalls)
    {
        llvm::IRBuilder<> builder(call);
        builder.CreateIntrinsic(llvm::Intrinsic::trap, {});
        call->eraseFromParent();
    }

    // per kernel, its entry: i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) kernel(i, args...)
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
        entry->setCallingConv(llvm::CallingConv::PTX_Kernel);
        entries.insert(name);

        auto entryBlock = llvm::BasicBlock::Create(context, "entry", entry);
        auto runBlock = llvm::BasicBlock::Create(context, "run", entry);
        auto doneBlock = llvm::BasicBlock::Create(context, "done", entry);
        llvm::IRBuilder<> builder(entryBlock);
        auto tid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x, {});
        auto ctaid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_x, {});
        auto ntid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_ntid_x, {});
        auto index = builder.CreateAdd(builder.CreateMul(ctaid, ntid), tid, "i");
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
    }

    // nvptx64: PTX the driver compiles for the GPU it runs on. sm_75 by default (Turing and newer, PTX is
    // forward compatible); TSLANG_GPU_ARCH chooses another.
    llvm::Triple triple("nvptx64-nvidia-cuda");
    std::string error;
    auto target = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!target)
    {
        return makeError(error);
    }

    std::string arch = "sm_75";
    if (auto fromEnv = llvm::sys::Process::GetEnv("TSLANG_GPU_ARCH"))
    {
        arch = *fromEnv;
    }

    llvm::TargetOptions options;
    std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
        triple, arch, "", options, llvm::Reloc::Static, std::nullopt, llvm::CodeGenOptLevel::Aggressive));
    device->setTargetTriple(triple);
    device->setDataLayout(machine->createDataLayout());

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

    llvm::SmallString<0> ptx;
    llvm::raw_svector_ostream ptxStream(ptx);
    llvm::legacy::PassManager codegen;
    if (machine->addPassesToEmitFile(codegen, ptxStream, nullptr, llvm::CodeGenFileType::AssemblyFile))
    {
        return makeError("the NVPTX backend cannot emit PTX");
    }

    codegen.run(*device);

    if (auto dumpTo = llvm::sys::Process::GetEnv("TSLANG_GPU_DUMP_PTX"))
    {
        std::error_code ec;
        llvm::raw_fd_ostream out(*dumpTo, ec);
        if (!ec)
        {
            out << ptx;
        }
    }

    return std::string(ptx.str());
#endif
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

        auto kernel = module.getFunction(kernelName);
        if (!kernel || kernel->isDeclaration())
        {
            return makeError("'" + kernelName + "' is not a function of this program");
        }

        if (!kernel->hasFnAttribute(KERNEL_ATTR))
        {
            return makeError("'" + kernelName + "' is not a @kernel function");
        }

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

    auto ptx = compileKernels(module, kernelNames);
    if (!ptx)
    {
        return ptx.takeError();
    }

    // the host: the PTX, and the launches
    auto &context = module.getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::getUnqual(context);
    auto launchType = llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr, ptr, i32, i32, ptr, ptr}, false);
    auto launch = module.getOrInsertFunction("__tslang_gpu_launch", launchType);

    auto ptxConstant = llvm::ConstantDataArray::getString(context, *ptx, true);
    auto ptxGlobal = new llvm::GlobalVariable(module, ptxConstant->getType(), true, llvm::GlobalValue::PrivateLinkage,
                                              ptxConstant, ".gpu.ptx");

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
            if (!call || call->getCalledOperand() != stub.stub || call->arg_size() != argc + 1)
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
                auto arg = call->getArgOperand(k + 1);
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

            auto count = builder.CreateSExtOrTrunc(call->getArgOperand(0), i32);
            builder.CreateCall(launch, {ptxGlobal, entryGlobal, count, llvm::ConstantInt::get(i32, argc), kindsGlobal, argv});
            call->eraseFromParent();
        }

        stub.stub->eraseFromParent();
    }

    return llvm::Error::success();
}
