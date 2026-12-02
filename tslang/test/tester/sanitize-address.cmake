# --sanitize=address (Linux): builds SOURCE with the flag under MODEL and runs it. EXPECT (a regular expression)
# is what AddressSanitizer must report on stderr - a bug planted in the program; without EXPECT the program must
# run clean: exit 0, "done." and no report. FLAGS (optional) are more options for the compiler (`--di`: debug info
# adds a read of each local, ts.DebugVariable, which the ownership code has to see past).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE MODEL WORK_DIR GC_LIB TSLANG_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

# only the paths given here
set(ENV{TSLANG_LIB_PATH} "")
set(ENV{GC_LIB_PATH} "")
set(ENV{LLVM_LIB_PATH} "")
set(ENV{DEFAULT_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

execute_process(
    COMMAND "${TSLANG}" --emit=exe --sanitize=address -mm=${MODEL} --no-default-lib ${FLAGS}
            "--tslang-lib-path=${TSLANG_LIB}" "--gc-lib-path=${GC_LIB}" "${SOURCE}" -o=program
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
# an LLVM without compiler-rt (the Windows package, a custom build without it) has no sanitizer runtime to link
if(NOT status EQUAL 0 AND "${out}${err}" MATCHES "no clang resource directory with the AddressSanitizer runtime")
    message("SKIPPED: no AddressSanitizer runtime in this LLVM")
    return()
endif()

if(NOT status EQUAL 0)
    message(FATAL_ERROR "--emit=exe --sanitize=address -mm=${MODEL}: exit ${status}: ${out}${err}")
endif()

execute_process(
    COMMAND "${WORK_DIR}/program"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)

if(DEFINED EXPECT)
    if(status EQUAL 0 OR NOT err MATCHES "${EXPECT}")
        message(FATAL_ERROR "the program: exit ${status} (expected an error), stderr '${err}' (expected '${EXPECT}')")
    endif()
elseif(NOT status EQUAL 0 OR NOT out MATCHES "done\\." OR err MATCHES "Sanitizer")
    message(FATAL_ERROR "the program: exit ${status} (expected 0), stdout '${out}' (expected 'done.'), stderr '${err}'")
endif()

message(STATUS "${err}")
