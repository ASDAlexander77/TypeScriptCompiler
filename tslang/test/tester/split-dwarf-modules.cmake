# --split-dwarf-output: each module of a program has a .dwo file of its own, and its object names that one (#2650).
# They all wrote the one given, and only the last module's was left. Linux.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR LLVM_LIB TSLANG_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}/out" "${WORK_DIR}/other")

# a name in each module that only its debug information has; two modules of one name
file(WRITE "${WORK_DIR}/one.ts" "export function f1(a: number) { let in_one = a + 1; return in_one * 2; }\n")
file(WRITE "${WORK_DIR}/other/one.ts" "export function f2(a: number) { let in_other = a + 1; return in_other * 2; }\n")
file(WRITE "${WORK_DIR}/main.ts" "import { f1 } from './one';\nimport { f2 } from './other/one';\nfunction main() { let in_main = f1(1) + f2(2); print(in_main); }\n")

execute_process(
    COMMAND "${TSLANG}" --emit=exe -mm=none --no-default-lib --di --opt_level=0 --relocation-model=pic
            --split-dwarf-file=out/a.dwo --split-dwarf-output=out/a.dwo
            "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" main.ts -o=a
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "split-dwarf-modules: exit ${status}: ${out}${err}")
endif()

set(failures "")
file(GLOB files RELATIVE "${WORK_DIR}/out" "${WORK_DIR}/out/*")
list(SORT files)
if(NOT files STREQUAL "a-one.2.dwo;a-one.dwo;a.dwo")
    string(APPEND failures "\n  the files are ${files}")
endif()

foreach(pair a=in_main a-one=in_one a-one.2=in_other)
    string(REPLACE "=" ";" pair "${pair}")
    list(GET pair 0 file)
    list(GET pair 1 local)
    set(found "")
    if(EXISTS "${WORK_DIR}/out/${file}.dwo")
        file(STRINGS "${WORK_DIR}/out/${file}.dwo" found REGEX "${local}")
    endif()
    if(NOT found)
        string(APPEND failures "\n  ${file}.dwo does not have ${local}")
    endif()

    string(REPLACE "." "\\." name "out/${file}.dwo")
    file(STRINGS "${WORK_DIR}/a" found REGEX "${name}")
    if(NOT found)
        string(APPEND failures "\n  the executable does not name ${file}.dwo")
    endif()
endforeach()

if(failures)
    message(FATAL_ERROR "split-dwarf-modules:${failures}")
endif()
