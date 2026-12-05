# -mm=own across two modules compiled into objects of their own (TSLANG 246): own_facts246_main.ts, given
# own_facts246_lib.ts's object with --own-facts, relies on what the object now says -
# - a function that calls callbacks, so may destroy anything, still returns a value its caller owns (`surf`),
# - a result that borrows one argument is read through these places (`Ter.near`), so an overwrite of another place
#   of that type (`Map.set`, an `int[]` field reassigned) leaves the borrow alone,
# - a function the library does not export returns a value its caller owns (`cross`, whose declaration the importer
#   re-parses): a call through a value there still hands back a reference of its own (`const q = fn(i, 2.0)`).
# Each module makes its own `V..missing` for a @value class tested for null (TSLANG 243): the two objects link.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR LLVM_LIB TSLANG_LIB GC_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
foreach(file own_facts246_lib.ts own_facts246_main.ts)
    file(COPY "${SOURCE_DIR}/${file}" DESTINATION "${WORK_DIR}")
endforeach()

function(tslang_run what)
    execute_process(COMMAND "${TSLANG}" ${ARGN}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    set(status "${status}" PARENT_SCOPE)
    set(output "${out}${err}" PARENT_SCOPE)
endfunction()

tslang_run(lib --emit=obj -mm=own own_facts246_lib.ts -o own_facts246_lib.obj)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts246_lib: exit ${status}\n${output}")
endif()

tslang_run(link --emit=exe -mm=own "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
           --own-facts=own_facts246_lib.obj --obj=own_facts246_lib.obj own_facts246_main.ts -o own_facts246.exe)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts246_main with --own-facts: exit ${status}\n${output}")
endif()

execute_process(COMMAND "${WORK_DIR}/own_facts246.exe"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "^2 3 2 6 7 1 -1 7 7[\r\n]+done[.]")
    message(FATAL_ERROR "own_facts246.exe: exit ${status}\n${out}${err}")
endif()

# The same two modules under gc: the `V..missing` stub each object makes must not clash at link time (TSLANG 243).
tslang_run(gclib --emit=obj own_facts246_lib.ts -o own_facts246_gclib.obj)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts246_lib (gc): exit ${status}\n${output}")
endif()

tslang_run(gclink --emit=exe "--gc-lib-path=${GC_LIB}" "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
           --obj=own_facts246_gclib.obj own_facts246_main.ts -o own_facts246_gc.exe)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts246_main (gc): exit ${status}\n${output}")
endif()

execute_process(COMMAND "${WORK_DIR}/own_facts246_gc.exe"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "^2 3 2 6 7 1 -1 7 7[\r\n]+done[.]")
    message(FATAL_ERROR "own_facts246_gc.exe: exit ${status}\n${out}${err}")
endif()
