# #2633: an instruction the assembler does not know in `inline_asm` printed an error, and the compiler exited with 0 and
# wrote the object or the executable without that instruction. It fails now, and writes neither - in the program's own
# module and in one it imports.
#
# This drives `tslang` itself: test-runner tells a failed compile by what it printed.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

file(WRITE "${WORK_DIR}/one.ts" "function main() {\n    inline_asm(\"bogus\", \"\");\n}\n")
file(WRITE "${WORK_DIR}/helper.ts" "export function broken() {\n    inline_asm(\"bogus\", \"\");\n}\n")
file(WRITE "${WORK_DIR}/imports.ts" "import './helper';\n\nfunction main() {\n    broken();\n}\n")

if(WIN32)
    set(obj_ext ".obj")
    set(exe_ext ".exe")
else()
    set(obj_ext ".o")
    set(exe_ext "")
    list(APPEND OPT "--relocation-model=pic")
endif()

set(failures "")

function(compile_fails label source emit output)
    execute_process(
        COMMAND "${TSLANG}" --emit=${emit} --no-default-lib -mm=none ${OPT}
                "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" "${source}" -o=${output}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)

    set(problems "")
    if(status EQUAL 0)
        string(APPEND problems "\n  ${label}: --emit=${emit} exited with 0")
    endif()

    # (x86 says "invalid", AArch64 "unrecognized")
    if(NOT "${out}${err}" MATCHES "(invalid|unrecognized) instruction mnemonic")
        string(APPEND problems "\n  ${label}: --emit=${emit} does not report the instruction: ${out}${err}")
    endif()

    # (ARGN: the other files a successful compile would have written)
    foreach(file "${output}" ${ARGN})
        if(EXISTS "${WORK_DIR}/${file}")
            string(APPEND problems "\n  ${label}: --emit=${emit} left ${file}")
        endif()
    endforeach()

    set(failures "${failures}${problems}" PARENT_SCOPE)
endfunction()

compile_fails("the program" one.ts obj one${obj_ext})
compile_fails("the program" one.ts exe one${exe_ext})
compile_fails("the program" one.ts asm one.s)
compile_fails("an imported module" imports.ts exe imports${exe_ext})
# (a module that exports has its declarations written beside the object)
compile_fails("a module that exports" helper.ts obj helper${obj_ext} helper.d.ts)

if(failures)
    message(FATAL_ERROR "asm-error:${failures}")
endif()
