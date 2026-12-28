# GitHub #2624: an object read by key in another module than its class's, as a base of it, has its class's keys. Which
# classes a module reads so only the driver knows, once it has every module of the program: it generates the module of
# such a class again. Here every route that sees the whole program: --emit=exe, the JIT with its cache (filled, used,
# and with a module that begins to read by key), and without.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB RUNTIME MODEL OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(COPY "${TESTS_DIR}/read_elsewhere/" DESTINATION "${WORK_DIR}/src")
if(NOT WIN32)
    list(APPEND OPT "--relocation-model=pic")
endif()

function(run label expected)
    execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${WORK_DIR}"
                    OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR NOT "${out}${err}" MATCHES "${expected}" OR "${out}${err}" MATCHES "FAIL")
        message(FATAL_ERROR "${label}: exit ${status}: ${out}${err}")
    endif()
endfunction()

if(NOT MODEL STREQUAL "gc")
    run("--emit=exe" "" "${TSLANG}" --emit=exe --no-default-lib ${OPT} -mm=${MODEL} "--llvm-lib-path=${LLVM_LIB}"
        "--tslang-lib-path=${TSLANG_LIB}" src/main.ts -o=read_elsewhere.exe)
    run("the program" "done\\." "${WORK_DIR}/read_elsewhere.exe")
endif()

set(jit "${TSLANG}" --emit=jit --no-default-lib -mm=${MODEL} "--shared-libs=${RUNTIME}")
run("JIT, no cache" "done\\." ${jit} --jit-cache=false src/main.ts)
run("JIT, cache empty" "done\\." ${jit} "--jit-cache-dir=${WORK_DIR}/cache" src/main.ts)
run("JIT, cached" "done\\." ${jit} "--jit-cache-dir=${WORK_DIR}/cache" src/main.ts)

# a module that begins to read by key what it did not: the class's module is compiled again, though nothing of its own
# changed, nor what the module it imports declares
file(WRITE "${WORK_DIR}/src/edit_reader.ts"
     "export class Base { public a = 1; }\nexport function read(e: Base, k: string): string { return k; }\n")
file(WRITE "${WORK_DIR}/src/edit_main.ts"
     "import { Base, read } from './edit_reader';\nclass Sub extends Base { public b = 2; }\nfunction main() { print('read', read(new Sub(), 'b')); }\n")
run("JIT, before the edit" "read b" ${jit} "--jit-cache-dir=${WORK_DIR}/cache" src/edit_main.ts)
file(WRITE "${WORK_DIR}/src/edit_reader.ts"
     "export class Base { public a = 1; }\nexport function read(e: Base, k: string): string { return `\${e[k]}`; }\n")
run("JIT, after the edit" "read 2" ${jit} "--jit-cache-dir=${WORK_DIR}/cache" src/edit_main.ts)
run("JIT, after the edit, cached" "read 2" ${jit} "--jit-cache-dir=${WORK_DIR}/cache" src/edit_main.ts)

message(STATUS "done")
