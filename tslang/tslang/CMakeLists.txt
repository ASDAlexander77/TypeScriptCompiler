set_Options()

# The backends tslang compiles for, of those LLVM was built with. Not AllTargets*: the prebuilt LLVM
# a release links has RISCV, BPF and NVPTX too, several MB of code no tslang target uses.
# tslang.cpp initializes the same list (TSLANG_TARGET_<NAME>).
set(TSLANG_TARGETS X86 ARM AArch64 WebAssembly CACHE STRING "LLVM backends linked into tslang")
set(TSLANG_TARGET_COMPONENTS)
set(TSLANG_TARGET_DEFINITIONS)
foreach(target ${TSLANG_TARGETS})
    if (target IN_LIST LLVM_TARGETS_TO_BUILD)
        list(APPEND TSLANG_TARGET_COMPONENTS ${target}AsmParser ${target}CodeGen ${target}Desc ${target}Info)
        string(TOUPPER ${target} TARGET_UPPER)
        list(APPEND TSLANG_TARGET_DEFINITIONS TSLANG_TARGET_${TARGET_UPPER})
    endif()
endforeach()
# NVPTX, for gpuLaunch (GPU prototype, gpu.cpp): it has no AsmParser, so it is not in the list above
if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
    list(APPEND TSLANG_TARGET_COMPONENTS NVPTXCodeGen NVPTXDesc NVPTXInfo)
    list(APPEND TSLANG_TARGET_DEFINITIONS TSLANG_TARGET_NVPTX)
endif()
# AMDGPU, for gpuLaunch on AMD GPUs (gpu.cpp): code objects only, so no AsmParser or Disassembler
if ("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
    list(APPEND TSLANG_TARGET_COMPONENTS AMDGPUCodeGen AMDGPUDesc AMDGPUInfo AMDGPUUtils)
    list(APPEND TSLANG_TARGET_DEFINITIONS TSLANG_TARGET_AMDGPU)
endif()
# SPIRV, for gpuLaunch on Intel GPUs through Level Zero (gpu.cpp)
if ("SPIRV" IN_LIST LLVM_TARGETS_TO_BUILD)
    list(APPEND TSLANG_TARGET_COMPONENTS SPIRVCodeGen SPIRVDesc SPIRVInfo SPIRVAnalysis)
    list(APPEND TSLANG_TARGET_DEFINITIONS TSLANG_TARGET_SPIRV)
endif()
message(STATUS "tslang backends: ${TSLANG_TARGET_COMPONENTS}")

set(LLVM_LINK_COMPONENTS
    # for Obj/ASM
    ${TSLANG_TARGET_COMPONENTS}
    # end - Obj/ASM
    Core
    Option
    Support
    TargetParser    
    nativecodegen
    native
    OrcJIT
    # the GPU's Math library, read as IR and linked into kernels (gpu.cpp)
    AsmParser
    Linker
    )

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
set(LIBS
    ${dialect_libs}
    ${conversion_libs}
    ${extension_libs}
    clangDriver
    clangBasic    
    MLIRAnalysis
    MLIRBuiltinToLLVMIRTranslation
    MLIRCallInterfaces
    MLIRCastInterfaces
    MLIRExecutionEngine
    MLIRIR
    MLIRJitRunner
    MLIRLLVMIRTransforms
    MLIRLLVMCommonConversion
    MLIRLLVMToLLVMIRTranslation
    MLIROptLib
    MLIRParser
    MLIRPass
    MLIRSideEffectInterfaces
    MLIRSupport
    MLIRTargetLLVMIRExport
    MLIRTransforms
    MLIRTypeScript
    #MLIRTypeScriptGC
    TypeScriptExceptionPass
    TypeScriptDebugInfoPass
    TypeScriptExportPass
    TypeScriptAliasPass
    TypeScriptArrayLoopPass
    TypeScriptMemAllocPass
    )

add_llvm_executable(tslang 
    tslang.cpp 
    compile.cpp 
    transform.cpp 
    dump.cpp 
    jit.cpp 
    jitcache.cpp 
    importscan.cpp
    programbuild.cpp
    jitnative.cpp
    obj.cpp 
    exe.cpp 
    TextDiagnostic.cpp 
    TextDiagnosticPrinter.cpp 
    utils.cpp 
    opts.cpp 
    librarydecls.cpp
    vscode.cpp
    cmake.cpp
    defaultlib.cpp
    borrowfacts.cpp
    defaultlibadapters.cpp
    project.cpp
    gpu.cpp
    heldmessages.cpp
    # gpuLaunch's launchers, for the JIT (jit.cpp): an executable links them from TypeScriptAsyncRuntime
    ../lib/TypeScriptAsyncRuntime/GpuRuntime.c
    ../lib/TypeScriptAsyncRuntime/NpuRuntime.c
    # the f16 conversions LLVM calls, for the JIT under every memory model (jit.cpp): TypeScriptRuntime, which
    # exports them too, is loaded for gc alone
    ../lib/TypeScriptAsyncRuntime/HalfTruncSingle.c
    ../lib/TypeScriptAsyncRuntime/HalfTruncDouble.c
    ../lib/TypeScriptAsyncRuntime/HalfExtendSingle.c
    ../lib/TypeScriptAsyncRuntime/HalfExtendDouble.c)

llvm_update_compile_flags(tslang)

# the GPU's Math library (gpumath/: fdlibm, compiled to IR by gpumath/generate.cmake), carried in tslang as bytes,
# which gpu.cpp links into a kernel that calls Math.sin and the like
set(TSLANG_GPUMATH_IR "${CMAKE_CURRENT_SOURCE_DIR}/gpumath/gpumath.ll")
set(TSLANG_GPUMATH_INC "${CMAKE_CURRENT_BINARY_DIR}/gpumath_ir.inc")
add_custom_command(OUTPUT "${TSLANG_GPUMATH_INC}"
                   COMMAND ${CMAKE_COMMAND} -DIN=${TSLANG_GPUMATH_IR} -DOUT=${TSLANG_GPUMATH_INC}
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/gpumath/embed.cmake"
                   DEPENDS "${TSLANG_GPUMATH_IR}" "${CMAKE_CURRENT_SOURCE_DIR}/gpumath/embed.cmake"
                   COMMENT "Embedding the GPU math library")
add_custom_target(tslang-gpumath DEPENDS "${TSLANG_GPUMATH_INC}")
add_dependencies(tslang tslang-gpumath)
# gpuMatMul's kernels (gpumatmul/: made from MLIR's linalg by gpumatmul/generate.py, run by hand), which gpu.cpp
# links into a kernel that calls gpuMatMul
set(TSLANG_GPUMATMUL_IR "${CMAKE_CURRENT_SOURCE_DIR}/gpumatmul/gpumatmul.ll")
set(TSLANG_GPUMATMUL_INC "${CMAKE_CURRENT_BINARY_DIR}/gpumatmul_ir.inc")
add_custom_command(OUTPUT "${TSLANG_GPUMATMUL_INC}"
                   COMMAND ${CMAKE_COMMAND} -DIN=${TSLANG_GPUMATMUL_IR} -DOUT=${TSLANG_GPUMATMUL_INC} -DNAME=gpumatmulIr
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/gpumath/embed.cmake"
                   DEPENDS "${TSLANG_GPUMATMUL_IR}" "${CMAKE_CURRENT_SOURCE_DIR}/gpumath/embed.cmake"
                   COMMENT "Embedding gpuMatMul's kernels")
add_custom_target(tslang-gpumatmul DEPENDS "${TSLANG_GPUMATMUL_INC}")
add_dependencies(tslang tslang-gpumatmul)
set_source_files_properties(gpu.cpp PROPERTIES OBJECT_DEPENDS "${TSLANG_GPUMATH_INC};${TSLANG_GPUMATMUL_INC}")
target_include_directories(tslang PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(tslang PRIVATE ${LIBS})
if (MSVC)
    # UTF-8 as tslang's code page (Windows 10 1903 and newer): the program the JIT runs and the native libraries
    # it loads then open the paths the program's strings name, which are UTF-8 (#2483). The linker merges it
    # into the manifest it makes.
    target_sources(tslang PRIVATE tslang.manifest)
    # the stack of its threads: code nested deep is parsed, generated and lowered by functions that call themselves, and the
    # 1 MB a program has unless it asks for more ended the compiler with no message (#2942). Address space only: the
    # pages are taken as they are used
    target_link_options(tslang PRIVATE "/STACK:67108864")
endif()
if (WIN32)
    # mimalloc, which the JIT gives the program it runs as its heap (jit.cpp)
    target_link_libraries(tslang PRIVATE TypeScriptMimallocCore)
    # ...and the library an executable it links needs, built with it
    add_dependencies(tslang TypeScriptMimalloc)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # mimalloc as tslang's own malloc: the program the JIT runs and every shared object it loads
    # (the default library's, one tslang built) resolve malloc to it, as an executable tslang links
    # gives them its own (TypeScriptMimalloc overrides malloc). Not under a sanitizer, which has to
    # own malloc itself.
    if ("${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize")
        add_dependencies(tslang TypeScriptMimalloc)
    else()
        # whole: the archive defines malloc, which the linker would otherwise take from libc first
        target_link_libraries(tslang PRIVATE -Wl,--whole-archive TypeScriptMimalloc -Wl,--no-whole-archive)
    endif()
    # the default library's shared object, loaded by the JIT, finds this in tslang for an Error's `stack`
    # (jit.cpp), the second for process.argv(), and any library tslang built the third, the list of adapted functions
    # (FunctionAdapters.inc); an executable's symbols are not looked up by dlsym unless exported
    target_link_options(tslang PRIVATE "-Wl,--export-dynamic-symbol=__tslang_stack_text"
                                       "-Wl,--export-dynamic-symbol=__tslang_program_arguments"
                                       "-Wl,--export-dynamic-symbol=__tslang_adapter_chains")
endif()
target_compile_definitions(tslang PUBLIC TSLANG_PACKAGE_VERSION="${TSLANG_PACKAGE_VERSION}")
target_compile_definitions(tslang PRIVATE ${TSLANG_TARGET_DEFINITIONS})
# --sanitize=address finds the sanitizer runtime there first after what it is given (exe.cpp)
if (DEFINED LLVM_LIBRARY_DIR AND DEFINED LLVM_VERSION_MAJOR)
    target_compile_definitions(tslang PRIVATE TSLANG_LLVM_CLANG_RESOURCE_DIR="${LLVM_LIBRARY_DIR}/clang/${LLVM_VERSION_MAJOR}")
endif()

# TSLANG_PACKAGE_VERSION is only set by a release build (CI passes the tag via
# -DTSLANG_PACKAGE_VERSION / the TSLANG_PACKAGE_VERSION env var); a plain dev
# build leaves it empty, so give `tslang --version` the commit it was built
# from instead of falling back on Version.h's "0.0.0-not-set" placeholder.
find_package(Git QUIET)
if(GIT_EXECUTABLE)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE TSLANG_GIT_COMMIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE TSLANG_GIT_RESULT)
    if(NOT TSLANG_GIT_RESULT EQUAL 0)
        set(TSLANG_GIT_COMMIT_HASH "")
    endif()
endif()

if(TSLANG_GIT_COMMIT_HASH)
    target_compile_definitions(tslang PUBLIC TSLANG_GIT_COMMIT_HASH="${TSLANG_GIT_COMMIT_HASH}")
endif()

MESSAGE (STATUS "VERSION = " ${TSLANG_PACKAGE_VERSION})
MESSAGE (STATUS "GIT COMMIT HASH = " ${TSLANG_GIT_COMMIT_HASH})

tslang_version_details(tslang "TypeScript native compiler")

mlir_check_all_link_libraries(tslang)
