# A library's print() on Windows writes with the program's stdout (TypeScriptAsyncRuntime/ProgramOutput.cpp,
# #1997). Each module carries its own static CRT, so a library had a stdout buffer of its own: under a pipe,
# as here, an executable wrote the library's lines at exit, after all of the program's, and the JIT, which
# ends without unloading anything, lost them. The program prints on both sides of the library's call, so a
# library that only flushed its own lines would still put them ahead of the program's first.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR GC_LIB LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{TSLANG_LIB_PATH} "")
set(ENV{GC_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(common --no-default-lib ${OPT} "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
    "--gc-lib-path=${GC_LIB}")
set(expected "before\nin library 21\ngot 42\ndone.\n")

# run(<what> <command...>) - fails unless it succeeds; leaves its standard output in run_output
function(run what)
    execute_process(COMMAND ${ARGN}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(REPLACE "\r\n" "\n" out "${out}")
    set(run_output "${out}" PARENT_SCOPE)
    if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "Stack dump")
        message(FATAL_ERROR "${what}: exit ${status}\n${out}\n${err}")
    endif()
endfunction()

function(expect what)
    if(NOT run_output STREQUAL expected)
        message(FATAL_ERROR "${what}: the library's line is not where it ran\nexpected:\n${expected}got:\n${run_output}")
    endif()
endfunction()

foreach(mm rc none)
    # `import './library_print_order_lib'` finds the DLL in the working directory before the source
    run("--emit=dll -mm=${mm}" "${TSLANG}" --emit=dll ${common} -mm=${mm} "${TESTS_DIR}/library_print_order_lib.ts"
        -o library_print_order_lib.dll)

    run("--emit=exe -mm=${mm}" "${TSLANG}" --emit=exe ${common} -mm=${mm} "${TESTS_DIR}/library_print_order.ts"
        -o "library_print_order_${mm}.exe")
    run("library_print_order_${mm}.exe" "${WORK_DIR}/library_print_order_${mm}.exe")
    expect("library_print_order_${mm}.exe")

    run("--emit=jit -mm=${mm}" "${TSLANG}" --emit=jit ${common} -mm=${mm} --jit-cache=false
        "${TESTS_DIR}/library_print_order.ts")
    expect("--emit=jit -mm=${mm}")
endforeach()
