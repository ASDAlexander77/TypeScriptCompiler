#ifndef TYPESCRIPT_TARGETINFO_H_
#define TYPESCRIPT_TARGETINFO_H_

#include "llvm/TargetParser/Triple.h"

// Everything the compiler needs to know about the target beyond the triple string itself,
// derived once in prepareOptions() and carried on CompileOptions.
//
// Predicates are named for the decision they answer, never for the architecture that currently
// needs them - `usesImageBaseRelativeEH`, not `isX64`. A new target then answers the questions,
// instead of every call site growing another arch comparison. This replaces a hand-maintained
// list of 64-bit arches in opts.cpp that had already rotted.
struct TargetInfo
{
    // Width of a pointer, and of the integer type used for sizes and indices.
    unsigned pointerBits = 64;

    // MSVC C++ EH stores the cross-references inside ThrowInfo and CatchableType as
    // image-base-relative RVAs on 64-bit Windows, and as absolute pointers on 32-bit x86. Both
    // are 4 bytes, so the struct layouts coincide and only the stored value differs: x86 must
    // not subtract the image base. See Phase 3.
    bool usesImageBaseRelativeEH = true;

    // _CxxThrowException is __stdcall on 32-bit x86, so the emitted symbol carries the @8
    // suffix that the linker asks for.
    bool stdcallDecoratesCxxThrow = false;

    // Whether tslang.exe - an x64 process - can execute this target's code in-process.
    bool supportsInProcessJit = true;

    // MSVC C++ member functions are __thiscall on 32-bit x86 (`this` in ECX), not the plain C
    // convention a class method is called with, so a @cpp class can't call them.
    bool memberCallsUseThiscall = false;
    // C++ vtables are laid out as MSVC lays them out (overloads grouped, one destructor slot), not as
    // the Itanium ABI does (mlirGenClassCppVirtualSlots)
    bool msvcVTableLayout = false;

    // MSVC returns a C++ record (struct, class) from an instance method through a hidden pointer,
    // passed after `this` and returned in turn (clang's MicrosoftCXXABI::classifyReturnType): the
    // convention of a @cpp method declared to return a tuple. The Itanium ABI passes it
    // before `this`, and only for some records.
    bool hiddenReturnPointerAfterThis = false;

    // The Itanium ABI on x86-64 and AArch64 returns a record with a destructor or a copy
    // constructor (marked @cppnontrivial) through a hidden pointer, passed before `this` and marked
    // `sret` (RDI on x86-64, X8 on AArch64); a record of one or two 8-byte integer or pointer fields
    // without them comes back in RAX:RDX / X0:X1, as a tuple is returned.
    bool hiddenReturnPointerBeforeThis = false;

    // How the C++ ABI passes a record (a trivially copyable struct, a tuple) to a method by value,
    // and returns one in registers (LowerToLLVM's lowerCppCallArgs, after clang's
    // MicrosoftCXXABI / X86_64ABIInfo / AArch64ABIInfo): MSVC x64, the SysV x86-64 one, AAPCS64 -
    // or none it does that for.
    enum class CppRecordAbi
    {
        None,
        MicrosoftX64,
        SysVX86_64,
        AAPCS64
    };
    CppRecordAbi cppRecordAbi = CppRecordAbi::None;

    // How the C ABI passes a record (a tuple) to a declared C function by value, and returns one
    // (LowerToLLVM's classifyCFunctionAbi, after clang's WinX86_64ABIInfo / X86_64ABIInfo /
    // AArch64ABIInfo / ARMABIInfo / WebAssemblyABIInfo / X86_32ABIInfo): MSVC x64, SysV x86-64, AAPCS64,
    // 32-bit ARM with the base (soft-float) standard - Android's armeabi-v7a among them - WebAssembly,
    // 32-bit x86 (MSVC's, which returns a small record in registers, and Linux' and Android's, which return
    // every one through a hidden pointer), or none it does that for (an error). MinGW and the BSDs on 32-bit
    // x86 are none: they return a record of a single float or double in a floating-point register.
    enum class CRecordAbi
    {
        None,
        MicrosoftX64,
        SysVX86_64,
        AAPCS64,
        AAPCS32,
        WebAssembly,
        MicrosoftX86,
        SysVX86
    };
    CRecordAbi cRecordAbi = CRecordAbi::None;

    static TargetInfo fromTriple(const llvm::Triple &target, const llvm::Triple &host)
    {
        TargetInfo info;

        info.pointerBits = target.getArchPointerBitWidth();
        if (info.pointerBits == 0)
        {
            // An unknown arch has no width of its own. Zero would make every size computation
            // degenerate, so take the host's - the same assumption the compiler already makes
            // when no triple is given at all.
            info.pointerBits = host.getArchPointerBitWidth();
        }

        const bool msvc = target.isKnownWindowsMSVCEnvironment();
        const bool x86_32 = target.getArch() == llvm::Triple::x86;

        // By pointer width, as clang's MicrosoftCXXABI::isImageRelative() decides it: 32-bit ARM
        // Windows stores absolute pointers too, not just x86.
        info.usesImageBaseRelativeEH = msvc && info.pointerBits == 64;
        info.stdcallDecoratesCxxThrow = msvc && x86_32;
        info.supportsInProcessJit =
            target.getArch() == host.getArch() && target.getOS() == host.getOS();
        info.memberCallsUseThiscall = msvc && x86_32;
        info.msvcVTableLayout = msvc;
        info.hiddenReturnPointerAfterThis = msvc;
        info.hiddenReturnPointerBeforeThis =
            !msvc && (target.getArch() == llvm::Triple::x86_64 || target.getArch() == llvm::Triple::aarch64);
        info.cppRecordAbi = target.getArch() == llvm::Triple::x86_64 ? (msvc ? CppRecordAbi::MicrosoftX64 : CppRecordAbi::SysVX86_64)
                            : target.getArch() == llvm::Triple::aarch64 && !msvc ? CppRecordAbi::AAPCS64
                                                                                  : CppRecordAbi::None;
        // 32-bit ARM passes floating-point records in VFP registers under the hard-float variant
        const bool armHardFloat = target.isHardFloatABI();
        info.cRecordAbi = target.getArch() == llvm::Triple::x86_64 ? (target.isOSWindows() ? CRecordAbi::MicrosoftX64 : CRecordAbi::SysVX86_64)
                          : target.getArch() == llvm::Triple::aarch64 && !target.isOSWindows() ? CRecordAbi::AAPCS64
                          : (target.isARM() || target.isThumb()) && !target.isOSWindows() && !armHardFloat ? CRecordAbi::AAPCS32
                          : target.isWasm()                                                     ? CRecordAbi::WebAssembly
                          : x86_32 && msvc                                                      ? CRecordAbi::MicrosoftX86
                          : x86_32 && target.isOSLinux()                                        ? CRecordAbi::SysVX86
                                                                                                : CRecordAbi::None;

        return info;
    }
};

#endif // TYPESCRIPT_TARGETINFO_H_
