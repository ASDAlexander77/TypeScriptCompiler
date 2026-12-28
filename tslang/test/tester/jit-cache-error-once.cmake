# With the JIT cache each file of a program is compiled by itself, and what a file imports is read for each file that
# imports it, and once more to order the compiles. An error found in it each time is printed once (#2646).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# a reference to a file that is not there; an import of one; a syntax error
file(WRITE "${WORK_DIR}/reference.ts" "/// <reference path=\"nothere.d.ts\" />\nprint('a');\n")
file(WRITE "${WORK_DIR}/import.ts" "import './nofile';\nprint('a');\n")
file(WRITE "${WORK_DIR}/syntax.ts" "let x = ;\nprint(1);\n")
# two errors of one text, in two places
file(WRITE "${WORK_DIR}/twice.ts" "/// <reference path=\"nothere.d.ts\" />\n/// <reference path=\"nothere.d.ts\" />\nprint('a');\n")
set(error_reference "can't open file: nothere")
set(error_import "can't open file: [^\n]*nofile")
set(error_syntax "Expression expected")
set(error_twice "can't open file: nothere")

set(failures "")
foreach(kind reference import syntax twice)
    file(WRITE "${WORK_DIR}/${kind}-imported.ts" "import './${kind}';\nprint('b');\n")
    file(WRITE "${WORK_DIR}/${kind}-deep.ts" "import './${kind}-imported';\nimport './${kind}';\nprint('c');\n")
    set(expected 1)
    if(kind STREQUAL "twice")
        set(expected 2)
    endif()

    foreach(program ${kind} ${kind}-imported ${kind}-deep)
        foreach(options "" "--di")
            foreach(run first second)
                execute_process(
                    COMMAND "${TSLANG}" --emit=jit -mm=none --no-default-lib ${options} ${program}.ts
                    WORKING_DIRECTORY "${WORK_DIR}"
                    OUTPUT_VARIABLE out
                    ERROR_VARIABLE err
                    RESULT_VARIABLE status)
                string(REGEX MATCHALL "error: ${error_${kind}}" said "${out}${err}")
                list(LENGTH said count)
                if(status EQUAL 0 OR NOT count EQUAL expected)
                    string(APPEND failures "\n  ${program}.ts ${options}, ${run} run: exit ${status}, said ${count} times, not ${expected}:\n${out}${err}")
                endif()
            endforeach()
        endforeach()
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "jit-cache-error-once:${failures}")
endif()
