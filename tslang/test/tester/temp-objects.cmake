# A build of --emit=exe or dll leaves no object in the temporary folder (#2648): not one that succeeds, and not one that
# fails after it has written objects - those of the modules compiled before the one that failed, the program's own, and,
# when the link fails, all of them. An object given with --obj is the user's and stays. (An Apple target keeps them with
# --di, so a passing build is not checked there then.)
#
# This drives `tslang` itself, with a temporary folder of its own.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

file(WRITE "${WORK_DIR}/good.ts" "export function fine() {\n}\n")
# an ownership error: the passes find it, once the modules before are written (-mm=own)
set(not_owned "class Item {\n    n = 1;\n}\nclass Box {\n    item: Item | null = null;\n}\nexport function broken(b: Box) {\n    const i = new Item();\n    b.item = i;\n    const c = new Box();\n    c.item = i;\n    print(c.item.n);\n}\n")
file(WRITE "${WORK_DIR}/bad.ts" "${not_owned}")
# an assembler error (#2633), under -mm=none: its modules are compiled at the same time
file(WRITE "${WORK_DIR}/bad-asm.ts" "export function broken() {\n    inline_asm(\"bogus\", \"\");\n}\n")
file(WRITE "${WORK_DIR}/given.ts" "export function given() {\n}\n")
file(WRITE "${WORK_DIR}/passes.ts" "import './good';\n\nfunction main() {\n    fine();\n}\n")
file(WRITE "${WORK_DIR}/library.ts" "import './good';\n\nexport function twice() {\n    fine();\n    fine();\n}\n")
# an import fails after the one before it is written
file(WRITE "${WORK_DIR}/import-fails.ts" "import './good';\nimport './bad';\n\nfunction main() {\n    fine();\n}\n")
# the program fails after its imports are written
file(WRITE "${WORK_DIR}/program-fails.ts" "import './good';\n\n${not_owned}\nfunction main() {\n    fine();\n}\n")
file(WRITE "${WORK_DIR}/import-fails-asm.ts" "import './good';\nimport './bad-asm';\n\nfunction main() {\n    fine();\n    broken();\n}\n")
file(WRITE "${WORK_DIR}/program-fails-asm.ts" "import './good';\n\nfunction main() {\n    fine();\n    inline_asm(\"bogus\", \"\");\n}\n")
# the link fails after every object is written
file(WRITE "${WORK_DIR}/link-fails.ts" "import './good';\n\ndeclare function nowhere(): void;\n\nfunction main() {\n    fine();\n    nowhere();\n}\n")

if(WIN32)
    set(obj_ext ".obj")
    set(exe_ext ".exe")
    set(dll_ext ".dll")
else()
    set(obj_ext ".o")
    set(exe_ext "")
    set(dll_ext ".so")
    list(APPEND OPT "--relocation-model=pic")
endif()

set(options --no-default-lib ${OPT} "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}")

execute_process(
    COMMAND "${TSLANG}" --emit=obj -mm=none ${options} given.ts -o=given${obj_ext}
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "temp-objects: given.ts: exit ${status}: ${out}${err}")
endif()

set(failures "")
set(model none)

# `expected`: what the failed build says; empty for a build that succeeds
function(leaves_nothing label expected)
    set(temp "${WORK_DIR}/temp-${label}")
    file(MAKE_DIRECTORY "${temp}")

    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "TMP=${temp}" "TEMP=${temp}" "TMPDIR=${temp}"
                "${TSLANG}" -mm=${model} ${options} ${ARGN}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)

    set(problems "")
    if(expected STREQUAL "")
        if(NOT status EQUAL 0)
            string(APPEND problems "\n  ${label}: exit ${status}: ${out}${err}")
        endif()
    else()
        if(status EQUAL 0)
            string(APPEND problems "\n  ${label}: exited with 0")
        endif()

        if(NOT "${out}${err}" MATCHES "${expected}")
            string(APPEND problems "\n  ${label}: does not fail as it should: ${out}${err}")
        endif()
    endif()

    file(GLOB left RELATIVE "${temp}" "${temp}/*")
    if(left)
        string(APPEND problems "\n  ${label}: left in the temporary folder: ${left}")
    endif()

    if(NOT EXISTS "${WORK_DIR}/given${obj_ext}")
        string(APPEND problems "\n  ${label}: removed given${obj_ext}")
    endif()

    set(failures "${failures}${problems}" PARENT_SCOPE)
endfunction()

# (x86 says "invalid", AArch64 "unrecognized")
set(assembler_error "(invalid|unrecognized) instruction mnemonic")

if(NOT (APPLE AND "--di" IN_LIST OPT))
    leaves_nothing(exe "" --emit=exe passes.ts -o=passes${exe_ext})
    leaves_nothing(library "" --emit=dll library.ts -o=library${dll_ext})
endif()

# the program's object cannot be made: its file is, empty, before that is found
set(target_error "invalid target 'bogus'")
leaves_nothing(march-imports "${target_error}" --march=bogus --emit=exe passes.ts -o=march-imports${exe_ext})
leaves_nothing(march "${target_error}" --march=bogus --emit=exe given.ts -o=march${exe_ext})

leaves_nothing(link "(unresolved external symbol|undefined reference|[Uu]ndefined symbol)" --emit=exe link-fails.ts -o=link${exe_ext} --obj=given${obj_ext})

leaves_nothing(import-asm "${assembler_error}" --emit=exe import-fails-asm.ts -o=import-asm${exe_ext})
# (one after another, so that `good` is written before `bad-asm` fails)
leaves_nothing(import-in-order "${assembler_error}" --jobs=1 --emit=exe import-fails-asm.ts -o=import-in-order${exe_ext})
leaves_nothing(program-asm "${assembler_error}" --emit=exe program-fails-asm.ts -o=program-asm${exe_ext})
# a library's imports are compiled one at a time, after the library's own object
leaves_nothing(dll-asm "${assembler_error}" --emit=dll import-fails-asm.ts -o=dll-asm${dll_ext})

set(model own)
set(own_error "cannot be stored, returned or captured")
leaves_nothing(import "${own_error}" --emit=exe import-fails.ts -o=import${exe_ext})
leaves_nothing(program "${own_error}" --emit=exe program-fails.ts -o=program${exe_ext})
leaves_nothing(dll "${own_error}" --emit=dll import-fails.ts -o=dll${dll_ext})

if(failures)
    message(FATAL_ERROR "temp-objects:${failures}")
endif()
