# Makes gpumath.ll, the GPU's Math library as LLVM IR (gpumath.c), which tslang/gpu.cpp links into kernels. It is
# checked in, so building tslang needs no C compiler for it; run this after changing gpumath.c or fdlibm/:
#
#   cmake -DLLVM_BIN=<an LLVM 23 bin folder with clang, llvm-link, llvm-dis> -P generate.cmake
#
# The code is target-independent: plain arithmetic, the words of doubles and floats, and the intrinsics every GPU
# backend has (fabs, floor, sqrt, copysign); tslang sets the GPU's triple and data layout on it when it links it.
# -ffp-contract=off: no a*b+c fused (or not) as a backend likes, so the results are fdlibm's on every GPU.

if (NOT LLVM_BIN)
    message(FATAL_ERROR "give -DLLVM_BIN=<folder with clang, llvm-link and llvm-dis>")
endif()

set(here "${CMAKE_CURRENT_LIST_DIR}")
set(work "${here}/.generate")
file(REMOVE_RECURSE "${work}")
file(MAKE_DIRECTORY "${work}")

file(GLOB sources "${here}/fdlibm/*.c")
list(APPEND sources "${here}/gpumath.c")

set(flags --target=x86_64-unknown-linux-gnu -O2 -ffp-contract=off -fno-builtin -ffreestanding -fno-math-errno
          -fno-vectorize -fno-slp-vectorize -fno-jump-tables -fno-stack-protector -fno-exceptions
          -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-ident -w -D__STDC__=1
          # the classic fdlibm functions, which newlib keeps behind this (it prefers table-driven ones)
          -D__OBSOLETE_MATH=1)

set(bitcode)
foreach(source ${sources})
    get_filename_component(name "${source}" NAME_WE)
    execute_process(COMMAND "${LLVM_BIN}/clang" ${flags} -c -emit-llvm "${source}" -o "${work}/${name}.bc"
                    RESULT_VARIABLE result)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "clang failed on ${source}")
    endif()
    list(APPEND bitcode "${work}/${name}.bc")
endforeach()

execute_process(COMMAND "${LLVM_BIN}/llvm-link" ${bitcode} -o "${work}/gpumath.bc" RESULT_VARIABLE result)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "llvm-link failed")
endif()

execute_process(COMMAND "${LLVM_BIN}/llvm-dis" "${work}/gpumath.bc" -o "${here}/gpumath.ll" RESULT_VARIABLE result)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "llvm-dis failed")
endif()

file(REMOVE_RECURSE "${work}")
message(STATUS "wrote ${here}/gpumath.ll")
