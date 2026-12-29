# #2633, --emit=jit: an instruction the assembler does not know in `inline_asm` printed an error, and the program ran
# without it; the JIT cache kept the object, and the next run said nothing. The error is said once, the program does not
# start, the exit code is not 0, and the module is not in the cache - so the next run says it again. The same for an
# error of the code generator (a constraint that cannot be met).
#
# This drives `tslang` itself: test-runner tells a failed compile by what it printed.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# (top.ts: a program with global constructors, which run before its entry point)
set(bogus "    inline_asm(\"bogus\", \"\");\n")
set(constraint "    inline_asm(\"nop\", \"{nosuchregister}\", 1);\n")
file(WRITE "${WORK_DIR}/one.ts" "function main() {\n    print('ran');\n${bogus}}\n")
file(WRITE "${WORK_DIR}/top.ts" "class Early {\n    static make() {\n        print('ran');\n        return 1;\n    }\n    static value: number = Early.make();\n}\n\nprint('ran', Early.value);\n${bogus}")
file(WRITE "${WORK_DIR}/constraint.ts" "function main() {\n    print('ran');\n${constraint}}\n")
file(WRITE "${WORK_DIR}/helper.ts" "print('ran');\n\nexport function broken() {\n${bogus}}\n")
file(WRITE "${WORK_DIR}/sound.ts" "print('ran');\n\nexport function sound() {\n    return 1;\n}\n")
file(WRITE "${WORK_DIR}/imports.ts" "import './sound';\nimport './helper';\n\nfunction main() {\n    print('ran', sound());\n    broken();\n}\n")
file(WRITE "${WORK_DIR}/good.ts" "import './sound';\n\nfunction main() {\n    print('ran', sound());\n}\n")

# under own, a warning of the passes in a file that imports another: such a file is compiled again when its passes fail
file(WRITE "${WORK_DIR}/own.ts" "import './sound';\n\nclass Item {\n    m: number[] = [1];\n    replace() {\n        this.m = [2];\n    }\n}\n\nfunction main() {\n    print('ran', sound());\n    const items: Item[] = [new Item()];\n    const y = items[0].m;\n    const x = y;\n    items[0].replace();\n    print(x.length);\n${bogus}}\n")

# (x86 says "invalid", AArch64 "unrecognized")
set(error_mnemonic "(invalid|unrecognized) instruction mnemonic")
set(error_constraint "could not allocate input reg for constraint")

set(failures "")

function(run program options)
    execute_process(
        COMMAND "${TSLANG}" --emit=jit --no-default-lib "--jit-cache-dir=${WORK_DIR}/cache" ${options} ${program}.ts
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    set(status "${status}" PARENT_SCOPE)
    set(output "${out}${err}" PARENT_SCOPE)
endfunction()

# `kind`: the error said; `module`: the file it is in, which the cache may not have
function(fails program module kind)
    set(options ${ARGN})
    file(REMOVE_RECURSE "${WORK_DIR}/cache")
    foreach(run first second)
        run(${program} "${options}")
        set(problems "")
        # (a number: a crash's status is a text)
        if(NOT status MATCHES "^-?[0-9]+$" OR status EQUAL 0)
            string(APPEND problems " exited with ${status};")
        endif()

        string(REGEX MATCHALL "${error_${kind}}" said "${output}")
        list(LENGTH said count)
        if(NOT count EQUAL 1)
            string(APPEND problems " said ${count} times;")
        endif()

        if("${output}" MATCHES "(^|\n)ran")
            string(APPEND problems " the program ran;")
        endif()

        file(GLOB cached "${WORK_DIR}/cache/${module}.ts.*")
        if(cached)
            string(APPEND problems " ${module}.ts is in the cache;")
        endif()

        if(problems)
            string(APPEND failures "\n  ${program}.ts ${options}, ${run} run:${problems}\n${output}")
        endif()
    endforeach()

    set(failures "${failures}" PARENT_SCOPE)
    set(output "${output}" PARENT_SCOPE)
endfunction()

foreach(mm none rc gc)
    foreach(opt "--opt_level=0" "--opt")
        foreach(cache "--jit-cache=false" "--jit-jobs=1" "--jit-jobs=4")
            fails(one one mnemonic -mm=${mm} ${opt} ${cache})
            fails(imports helper mnemonic -mm=${mm} ${opt} ${cache})
        endforeach()
    endforeach()
endforeach()

foreach(cache "--jit-cache=false" "--jit-cache=true")
    fails(top top mnemonic -mm=none ${cache})
    fails(constraint constraint constraint -mm=none ${cache})
endforeach()

fails(own own mnemonic -mm=own --own-fallback=count)
if(NOT "${output}" MATCHES "warning: -mm=own counts")
    string(APPEND failures "\n  own.ts has no warning of own's: ${output}")
endif()

# the JIT's object, dumped and not run
fails(one one mnemonic -mm=none --dump-object-file --object-filename=dumped.obj)
if(EXISTS "${WORK_DIR}/dumped.obj")
    string(APPEND failures "\n  --dump-object-file left the object")
endif()

# a program without an error runs, and a second time from the cache: its objects are not written again
file(REMOVE_RECURSE "${WORK_DIR}/cache")
foreach(run first second)
    run(good "-mm=none")
    if(NOT status EQUAL 0 OR NOT "${output}" MATCHES "ran 1")
        string(APPEND failures "\n  good.ts, ${run} run: exit ${status}:\n${output}")
    endif()

    set(times "")
    foreach(module good sound)
        file(GLOB objects "${WORK_DIR}/cache/${module}.ts.*.deps")
        list(LENGTH objects count)
        if(NOT count EQUAL 1)
            string(APPEND failures "\n  good.ts, ${run} run: ${count} objects of ${module}.ts in the cache")
        endif()

        foreach(object ${objects})
            file(TIMESTAMP "${object}" written "%Y%m%d%H%M%S%f")
            list(APPEND times "${written}")
        endforeach()
    endforeach()

    if(run STREQUAL "second" AND NOT "${times}" STREQUAL "${first_times}")
        string(APPEND failures "\n  good.ts was compiled again")
    endif()

    set(first_times "${times}")
endforeach()

if(failures)
    message(FATAL_ERROR "jit-asm-error:${failures}")
endif()
