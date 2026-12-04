# -mm=own across two modules compiled into objects of their own and linked into one program
# (docs/superpowers/specs/2026-10-25-own-facts-from-objects-design.md): own_facts_main.ts holds a
# borrow of a field across calls of own_facts_lib.ts's methods. Given the library's object with
# --own-facts it compiles, links and runs; without, the calls may destroy anything and the borrow is
# an error; and with them, a call whose facts say it overwrites the borrowed place (own_facts_main_drops.ts)
# gives the local a count of its own (USER RULING 11-27), which own_facts_main.ts needs not.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR LLVM_LIB TSLANG_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
# the importer finds `./own_facts_lib` beside it, as a source to read declarations from
foreach(file own_facts_lib.ts own_facts_main.ts own_facts_main_drops.ts own_facts_tex_lib.ts own_facts_tex_main.ts)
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

tslang_run(lib --emit=obj -mm=own own_facts_lib.ts -o own_facts_lib.obj)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts_lib: exit ${status}\n${output}")
endif()

# without the library's facts: Cam.reset may destroy anything, the borrow of this.cam among it - given to that call,
# it takes a count of its own across it (USER RULING 12-04, TSLANG 240), where the facts below say it needs none
tslang_run(blind --emit=mlir-affine -mm=own own_facts_main.ts)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump" OR NOT output MATCHES "__own_counted")
    message(FATAL_ERROR "own_facts_main without --own-facts: expected a counted borrow, exit ${status}\n${output}")
endif()

tslang_run(main --emit=obj -mm=own --own-facts=own_facts_lib.obj own_facts_main.ts -o own_facts_main.obj)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts_main with --own-facts: exit ${status}\n${output}")
endif()

# ...the facts say the borrowed place is overwritten: the local takes a count of its own (USER RULING 11-27), where
# with the facts of a call that leaves it alone it takes none
tslang_run(drops --emit=mlir-affine -mm=own --own-facts=own_facts_lib.obj own_facts_main_drops.ts)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump" OR NOT output MATCHES "__own_counted")
    message(FATAL_ERROR "own_facts_main_drops: expected a counted borrow, exit ${status}\n${output}")
endif()

tslang_run(main_ir --emit=mlir-affine -mm=own --own-facts=own_facts_lib.obj own_facts_main.ts)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump|__own_counted")
    message(FATAL_ERROR "own_facts_main with --own-facts counted a borrow, or failed: exit ${status}\n${output}")
endif()

tslang_run(link --emit=exe -mm=own "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
           --own-facts=own_facts_lib.obj --obj=own_facts_lib.obj own_facts_main.ts -o own_facts.exe)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "linking own_facts: exit ${status}\n${output}")
endif()

execute_process(COMMAND "${WORK_DIR}/own_facts.exe"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "^11[\r\n]+done[.]")
    message(FATAL_ERROR "own_facts.exe: exit ${status}\n${out}${err}")
endif()

# TSLANG 74: `cond ? null : device.load(...)` of the library's, pushed where not null, then used
tslang_run(tex_lib --emit=obj -mm=own own_facts_tex_lib.ts -o own_facts_tex_lib.obj)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts_tex_lib: exit ${status}\n${output}")
endif()

tslang_run(tex_link --emit=exe -mm=own "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
           --own-facts=own_facts_tex_lib.obj --obj=own_facts_tex_lib.obj own_facts_tex_main.ts -o own_facts_tex.exe)
if(NOT status EQUAL 0 OR output MATCHES "error:|Stack dump")
    message(FATAL_ERROR "own_facts_tex_main with --own-facts: exit ${status}\n${output}")
endif()

execute_process(COMMAND "${WORK_DIR}/own_facts_tex.exe"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "^false 2 12 16[\r\n]+done[.]")
    message(FATAL_ERROR "own_facts_tex.exe: exit ${status}\n${out}${err}")
endif()
