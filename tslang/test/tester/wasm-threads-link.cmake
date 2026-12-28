# A wasm program that starts a thread is linked with a shared memory, whichever of its modules starts it: the main file,
# one it imports, one that imports, or an object given with --obj (#2651). A program that starts none is not.
#
# The link command is what is looked at (--verbose), so the test does not need the linker to have the libraries.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(spawn "@cdecl declare function tslang_thread_spawn(entry: (arg: Opaque) => u32, arg: Opaque): Opaque;\nfunction work(arg: Opaque): u32 { return 0; }\n")
file(WRITE "${WORK_DIR}/single.ts" "${spawn}let a: Opaque;\ntslang_thread_spawn(work, a);\n")
file(WRITE "${WORK_DIR}/w.ts" "${spawn}export function start() { let a: Opaque; tslang_thread_spawn(work, a); }\n")
file(WRITE "${WORK_DIR}/imported.ts" "import { start } from './w';\nstart();\n")
file(WRITE "${WORK_DIR}/between.ts" "import { start } from './w';\nexport function begin() { start(); }\n")
file(WRITE "${WORK_DIR}/deep.ts" "import { begin } from './between';\nbegin();\n")
file(WRITE "${WORK_DIR}/n.ts" "export function nothing() { return 1; }\n")
file(WRITE "${WORK_DIR}/none.ts" "import { nothing } from './n';\nnothing();\n")

set(failures "")
foreach(arch wasm32 wasm64)
    foreach(level "--opt" "--opt_level=0")
        set(options -mm=none --no-default-lib -mtriple=${arch}-unknown-unknown ${level})
        execute_process(
            COMMAND "${TSLANG}" --emit=obj ${options} -o=w.o w.ts
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULT_VARIABLE status)
        if(NOT status EQUAL 0)
            message(FATAL_ERROR "wasm-threads-link: ${arch} ${level} w.ts: exit ${status}: ${out}${err}")
        endif()

        foreach(case single imported deep "imported --obj=w.o" none)
            string(REPLACE " " ";" args "${case}")
            list(POP_FRONT args program)
            execute_process(
                COMMAND "${TSLANG}" --emit=exe ${options} --verbose ${args} -o=out.wasm ${program}.ts
                WORKING_DIRECTORY "${WORK_DIR}"
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err)
            set(command "${out}${err}")
            set(shared FALSE)
            if(command MATCHES "--shared-memory")
                set(shared TRUE)
            endif()

            set(wanted TRUE)
            if(program STREQUAL "none")
                set(wanted FALSE)
            endif()

            if(NOT command MATCHES "--export-table" OR NOT shared STREQUAL wanted)
                string(APPEND failures "\n  ${arch} ${level} ${case}: shared memory ${shared}, not ${wanted}:\n${command}")
            endif()
        endforeach()
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "wasm-threads-link:${failures}")
endif()
