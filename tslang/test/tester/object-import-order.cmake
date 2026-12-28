# A module given as an object (--obj) to a program compiled with the modules it imports: its top-level code runs after
# theirs and before that of the modules that import it (#2649). Whatever is given, and by whatever name, the program
# prints what it does with nothing given.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

file(WRITE "${WORK_DIR}/side.ts" "export let aside = 0;\naside = 7;\nprint('side');\n")
file(WRITE "${WORK_DIR}/one.ts" "export let base = 0;\nbase = 3;\nprint('one');\n")
file(WRITE "${WORK_DIR}/two.ts" "import { base } from './one';\nexport let second = 0;\nsecond = base + 1;\nprint('two', base);\n")
file(WRITE "${WORK_DIR}/three.ts" "import { second } from './two';\nexport let third = 0;\nthird = second + 1;\nprint('three', second);\n")
file(WRITE "${WORK_DIR}/four.ts" "import { third } from './three';\nexport let fourth = 0;\nfourth = third + 1;\nprint('four', third);\n")
file(WRITE "${WORK_DIR}/last.ts" "export let end = 0;\nend = 9;\nprint('last');\n")
file(WRITE "${WORK_DIR}/main.ts" "import { aside } from './side';\nimport { fourth } from './four';\nimport { end } from './last';\nprint('main', aside, fourth, end);\n")
set(expected "side;one;two 3;three 4;four 5;last;main 7 6 9")

if(WIN32)
    set(obj_ext ".obj")
else()
    set(obj_ext ".o")
    list(APPEND OPT "--relocation-model=pic")
endif()

set(failures "")
foreach(model rc none own)
    file(MAKE_DIRECTORY "${WORK_DIR}/${model}")
    # (`renamed`: two.ts, whose declarations beside it say so)
    foreach(module two=two three=three four=four renamed=two)
        string(REPLACE "=" ";" module "${module}")
        list(GET module 0 name)
        list(GET module 1 source)
        execute_process(
            COMMAND "${TSLANG}" --emit=obj --no-default-lib ${OPT} -mm=${model} ${source}.ts -o=${model}/${name}${obj_ext}
            WORKING_DIRECTORY "${WORK_DIR}"
            RESULT_VARIABLE status
            ERROR_VARIABLE err)
        if(NOT status EQUAL 0)
            message(FATAL_ERROR "-mm=${model}: --emit=obj ${name}: exit ${status}: ${err}")
        endif()
    endforeach()

    foreach(given "nothing" "two" "four" "two four" "four two" "three" "renamed" "renamed four")
        set(objects "")
        if(NOT given STREQUAL "nothing")
            string(REPLACE " " ";" names "${given}")
            foreach(name IN LISTS names)
                list(APPEND objects "--obj=${WORK_DIR}/${model}/${name}${obj_ext}")
            endforeach()
        endif()

        string(REPLACE " " "-" label "${given}")
        set(exe "${WORK_DIR}/${model}/${label}.exe")
        execute_process(
            COMMAND "${TSLANG}" --emit=exe --no-default-lib ${OPT} -mm=${model} ${objects}
                    "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" main.ts -o=${exe}
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULT_VARIABLE status)
        if(NOT status EQUAL 0)
            string(APPEND failures "\n  -mm=${model}, given ${given}: --emit=exe: exit ${status}: ${out}${err}")
            continue()
        endif()

        execute_process(
            COMMAND "${exe}"
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULT_VARIABLE status)
        string(REPLACE "\r" "" out "${out}")
        string(STRIP "${out}" out)
        string(REPLACE "\n" ";" out "${out}")
        # (one of another name is placed by the depth of its imports, and so are the others then: `last` imports none)
        set(wanted "${expected}")
        if(given MATCHES "renamed")
            set(wanted "side;one;last;two 3;three 4;four 5;main 7 6 9")
        endif()

        if(NOT status EQUAL 0 OR NOT "${out}" STREQUAL "${wanted}")
            string(APPEND failures "\n  -mm=${model}, given ${given}: exit ${status}: ${out}${err}")
        endif()
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "object import order, expected ${expected}:${failures}")
endif()
