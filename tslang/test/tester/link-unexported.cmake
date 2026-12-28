# GitHub #2628: what a module uses of another that has no `export` there: the private methods in the vtable of a class
# extending its class, the constructor and the statics of a base that is not exported. Under --opt the module that
# defines them made them its own, or dropped them once they were inlined, and the program did not link ("undefined
# symbol: base_....Core.set"). Here linked by --emit=exe, from objects given, and by the JIT with its cache.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB RUNTIME MODEL)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(COPY "${TESTS_DIR}/link_unexported/" DESTINATION "${WORK_DIR}/src")
set(common --no-default-lib --nowarn --opt -mm=${MODEL})
set(link "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}")
if(NOT WIN32)
    list(APPEND link "--relocation-model=pic")
endif()

function(run label expected)
    execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${WORK_DIR}"
                    OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
    string(REGEX REPLACE "\r?\n" "|" out "${out}")
    if(NOT status EQUAL 0 OR NOT "${err}" STREQUAL "" OR (NOT "${expected}" STREQUAL "" AND NOT "${out}" STREQUAL "${expected}"))
        message(FATAL_ERROR "${label}: exit ${status}: ${out}${err}")
    endif()
endfunction()

set(expected "33 30 40 50 60 70 80 90|5 8 8 12 s! 16|11 70|")

# (gc's executable needs the collector's library, which this test is not about)
if(NOT MODEL STREQUAL "gc")
    set(count 0)
    foreach(extra "" "--export=none" "--whole-program=false")
        math(EXPR count "${count} + 1")
        run("--emit=exe ${extra}" "" "${TSLANG}" --emit=exe ${common} ${extra} ${link} src/main.ts -o=program${count}.exe)
        run("the program ${extra}" "${expected}" "${WORK_DIR}/program${count}.exe")
    endforeach()

    run("--emit=obj" "" "${TSLANG}" --emit=obj ${common} ${link} src/base.ts -o=base.obj)
    run("--emit=exe --obj" "" "${TSLANG}" --emit=exe ${common} ${link} --obj=base.obj src/main.ts -o=linked.exe)
    run("the program of objects" "${expected}" "${WORK_DIR}/linked.exe")
endif()

run("JIT" "${expected}" "${TSLANG}" --emit=jit ${common} "--shared-libs=${RUNTIME}" "--jit-cache-dir=${WORK_DIR}/cache" src/main.ts)

message(STATUS "done")
