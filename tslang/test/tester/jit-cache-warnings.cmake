# Under own the JIT cache holds what the passes say of a file that imports a module not compiled yet, as the file may be
# compiled again once it is. Its warnings were printed after a failure only (#2657).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

file(WRITE "${WORK_DIR}/sound.ts" "export function sound() { return 1; }\n")
set(item "class Item { m: number[] = [1]; replace() { this.m = [2]; } }
export function use() {
    const items: Item[] = [new Item()];
    const y = items[0].m;
    const x = y;
    items[0].replace();
    return x.length;
}
")
# the program's file says it; a module it imports does
file(WRITE "${WORK_DIR}/main.ts" "import { sound } from './sound';\n${item}print(use(), sound());\n")
file(WRITE "${WORK_DIR}/middle.ts" "import { sound } from './sound';\n${item}")
file(WRITE "${WORK_DIR}/imported.ts" "import { use } from './middle';\nprint(use(), 1);\n")

set(failures "")
foreach(program main imported)
    foreach(cache "--jit-cache=false" "--jit-cache-dir=cache-${program}")
        execute_process(
            COMMAND "${TSLANG}" --emit=jit -mm=own --own-fallback=count --no-default-lib ${cache} ${program}.ts
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULT_VARIABLE status)
        string(REGEX MATCHALL "warning: -mm=own counts this object here" said "${out}${err}")
        list(LENGTH said count)
        if(NOT status EQUAL 0 OR NOT count EQUAL 1 OR NOT "${out}${err}" MATCHES "1 1")
            string(APPEND failures "\n  ${program}.ts ${cache}: exit ${status}, said ${count} times, not once:\n${out}${err}")
        endif()
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "jit-cache-warnings:${failures}")
endif()
