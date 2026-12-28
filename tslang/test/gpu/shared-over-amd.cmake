# A kernel's two shared arrays over AMD's 64 KB together, which the AMD backend alone reports: an error for a GPU named
# in --gpu-arch (ARCH), and without it the AMD targets are left out with a warning and the object is written
# (docs/gpu.md). The backend's error failed neither: the broken image was kept.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(arch_option "")
if(DEFINED ARCH)
    set(arch_option "--gpu-arch=${ARCH}")
endif()

set(object "${WORK_DIR}/shared_over_amd.obj")
execute_process(
    COMMAND "${TSLANG}" --emit=obj --no-default-lib ${arch_option} "${SOURCE}" -o=${object}
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
set(printed "${out}${err}")

if(DEFINED ARCH)
    # (a number: a crash's status is a text)
    if(NOT status MATCHES "^-?[0-9]+$" OR status EQUAL 0 OR EXISTS "${object}" OR
       NOT printed MATCHES "error: Failed to optimize LLVM IR gpuLaunch: [^\n]*local memory")
        message(FATAL_ERROR "--gpu-arch=${ARCH}: exit ${status}: ${printed}")
    endif()
elseif(NOT status EQUAL 0 OR NOT EXISTS "${object}" OR printed MATCHES "error: Failed" OR
       NOT printed MATCHES "are not compiled for gfx11-generic: gpuLaunch: [^\n]*local memory")
    message(FATAL_ERROR "the default GPUs: exit ${status}: ${printed}")
endif()
