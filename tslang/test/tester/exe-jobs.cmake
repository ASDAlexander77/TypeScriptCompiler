# `--emit=exe` compiles a program's modules at the same time (--jobs, tslang/programbuild.cpp), and what comes out does not
# depend on how many: the program, what the build prints, its exit code and every module's object are those of --jobs=1,
# which compiles them one after another.
#
#   CASE=program       exe-jobs/, under MODEL
#   CASE=repeat        the same again and again, and two builds at once
#   CASE=errors        builds that fail, and those with a module only the scan of the imports finds, or does not
#   CASE=limit         a --jobs far over what a pool can count
#   CASE=jit-limit     ...and a --jit-jobs
#
# This drives `tslang --emit=exe` itself; test-runner compiles every file to an object and links them itself.

cmake_minimum_required(VERSION 3.17.3)

foreach(var CASE TSLANG WORK_DIR LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

if(WIN32)
    set(obj_ext ".obj")
    set(exe_ext ".exe")
else()
    set(obj_ext ".o")
    set(exe_ext "")
    set(pic "--relocation-model=pic")
endif()

set(failures "")

# Builds `source` and gives, by the prefix `out_var`: _STATUS, _TEXT (stderr), and _OBJECTS, a "<name> <hash>" for each
# object. Every build writes to the same places: with --di an object holds the path it was written to.
function(build out_var source)
    file(REMOVE_RECURSE "${WORK_DIR}/objects")
    file(REMOVE "${WORK_DIR}/program${exe_ext}")
    execute_process(
        COMMAND "${TSLANG}" --emit=exe --no-default-lib ${pic} ${ARGN} "--keep-objects=${WORK_DIR}/objects"
                "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" "${source}" -o=program${exe_ext}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)

    set(objects "")
    file(GLOB files RELATIVE "${WORK_DIR}/objects" "${WORK_DIR}/objects/*")
    list(SORT files)
    foreach(file IN LISTS files)
        file(SHA256 "${WORK_DIR}/objects/${file}" hash)
        list(APPEND objects "${file} ${hash}")
    endforeach()

    # (a `;` in a message is no end of a list's item)
    string(REPLACE ";" "," err "${err}")
    set(${out_var}_STATUS "${status}" PARENT_SCOPE)
    set(${out_var}_TEXT "${err}" PARENT_SCOPE)
    set(${out_var}_OBJECTS "${objects}" PARENT_SCOPE)
endfunction()

# The output of the program built, checked against `expected`; appended to `failures`
macro(run_program label expected)
    execute_process(
        COMMAND "${WORK_DIR}/program${exe_ext}"
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(REGEX REPLACE "\r?\n" "|" out "${out}")
    if(NOT status EQUAL 0 OR NOT out STREQUAL "${expected}")
        string(APPEND failures "\n  ${label}: the program: exit ${status}: ${out}${err}")
    endif()
endmacro()

# What a build with more jobs gave, against --jobs=1 (`one`); appended to `failures`
macro(same_as_one label)
    if(NOT many_STATUS STREQUAL one_STATUS)
        string(APPEND failures "\n  ${label}: exit ${many_STATUS}, not ${one_STATUS}")
    endif()

    if(NOT many_TEXT STREQUAL one_TEXT)
        string(APPEND failures "\n  ${label}: prints\n${many_TEXT}\n  and not\n${one_TEXT}")
    endif()
endmacro()

# what exe-jobs/ prints: each module's top-level code after that of the modules it imports, the program's last
set(program_says "box|names|labels|base|shapes|reader|totals|report one 15|main|sub true 1 true 2 false undefined|own 30|done.|")

if(CASE STREQUAL "program")
    foreach(var MODEL SOURCE_DIR GC_LIB)
        if(NOT DEFINED ${var})
            message(FATAL_ERROR "${var} is required")
        endif()
    endforeach()

    set(modules box names labels base shapes reader totals report main)
    list(LENGTH modules module_count)

    foreach(level "OPT" "optimized" "plain")
        if(level STREQUAL "OPT")
            set(options ${OPT})
        elseif(level STREQUAL "optimized")
            set(options --opt --opt_level=3)
        else()
            # (its messages come of the passes too)
            set(options --opt_level=0 --stack-promotion-report)
        endif()

        list(APPEND options "-mm=${MODEL}" "--gc-lib-path=${GC_LIB}")
        foreach(jobs 1 4 16)
            set(label "-mm=${MODEL} ${level} --jobs=${jobs}")
            build(many "${SOURCE_DIR}/main.ts" ${options} "--jobs=${jobs}")
            if(NOT many_STATUS EQUAL 0)
                string(APPEND failures "\n  ${label}: exit ${many_STATUS}: ${many_TEXT}")
                continue()
            endif()

            run_program("${label}" "${program_says}")
            if(jobs EQUAL 1)
                foreach(var STATUS TEXT OBJECTS)
                    set(one_${var} "${many_${var}}")
                endforeach()

                # both warnings, and an object for every module, by its place
                foreach(warning "names.ts:[0-9]+:[0-9]+: warning" "totals.ts:[0-9]+:[0-9]+: warning")
                    if(NOT one_TEXT MATCHES "${warning}")
                        string(APPEND failures "\n  ${label}: does not warn (${warning}): ${one_TEXT}")
                    endif()
                endforeach()

                set(place 0)
                foreach(module IN LISTS modules)
                    if(NOT one_OBJECTS MATCHES "${place}_${module}${obj_ext} ")
                        string(APPEND failures "\n  ${label}: no object ${place}_${module}${obj_ext}: ${one_OBJECTS}")
                    endif()
                    math(EXPR place "${place} + 1")
                endforeach()

                list(LENGTH one_OBJECTS count)
                if(NOT count EQUAL module_count)
                    string(APPEND failures "\n  ${label}: ${count} objects: ${one_OBJECTS}")
                endif()
                continue()
            endif()

            same_as_one("${label}")
            if(NOT many_OBJECTS STREQUAL one_OBJECTS)
                string(APPEND failures "\n  ${label}: other objects:\n    ${many_OBJECTS}\n  and not\n    ${one_OBJECTS}")
            endif()
        endforeach()
    endforeach()
elseif(CASE STREQUAL "repeat")
    foreach(var MODEL SOURCE_DIR GC_LIB REPEATS)
        if(NOT DEFINED ${var})
            message(FATAL_ERROR "${var} is required")
        endif()
    endforeach()

    if(NOT DEFINED JOBS)
        set(JOBS 16)
    endif()

    set(options --opt --opt_level=3 "-mm=${MODEL}" "--gc-lib-path=${GC_LIB}" "--jobs=${JOBS}")
    build(one "${SOURCE_DIR}/main.ts" ${options})
    if(NOT one_STATUS EQUAL 0)
        message(FATAL_ERROR "exe-jobs, repeat: exit ${one_STATUS}: ${one_TEXT}")
    endif()

    run_program("the first" "${program_says}")
    foreach(repeat RANGE 1 ${REPEATS})
        build(many "${SOURCE_DIR}/main.ts" ${options})
        same_as_one("repeat ${repeat}")
        if(NOT many_OBJECTS STREQUAL one_OBJECTS)
            string(APPEND failures "\n  repeat ${repeat}: other objects:\n    ${many_OBJECTS}\n  and not\n    ${one_OBJECTS}")
        endif()
    endforeach()

    # Two at once in one folder, their objects in the one temporary folder (the commands of one execute_process run at the
    # same time)
    set(temp "${WORK_DIR}/temp")
    file(MAKE_DIRECTORY "${temp}")
    set(command "${CMAKE_COMMAND}" -E env "TMP=${temp}" "TEMP=${temp}" "TMPDIR=${temp}"
        "${TSLANG}" --emit=exe --no-default-lib ${pic} ${options}
        "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" "${SOURCE_DIR}/main.ts")
    foreach(repeat RANGE 1 ${REPEATS})
        file(REMOVE "${WORK_DIR}/left${exe_ext}" "${WORK_DIR}/right${exe_ext}")
        execute_process(
            COMMAND ${command} -o=left${exe_ext}
            COMMAND ${command} -o=right${exe_ext}
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULTS_VARIABLE statuses)
        if(NOT statuses STREQUAL "0;0")
            string(APPEND failures "\n  two at once, ${repeat}: exit ${statuses}: ${out}${err}")
            continue()
        endif()

        foreach(name left right)
            file(REMOVE "${WORK_DIR}/program${exe_ext}")
            file(RENAME "${WORK_DIR}/${name}${exe_ext}" "${WORK_DIR}/program${exe_ext}")
            run_program("two at once, ${repeat}, ${name}" "${program_says}")
        endforeach()

        file(GLOB rest RELATIVE "${temp}" "${temp}/*")
        if(rest)
            string(APPEND failures "\n  two at once, ${repeat}: left in the temporary folder: ${rest}")
        endif()
    endforeach()
elseif(CASE STREQUAL "errors")
    # (warns)
    file(WRITE "${WORK_DIR}/fine.ts" "export class Fine {\n    n = 0\n    add(value: number): void {\n        this.n += value\n        const o: { m: string, k: number } = { k: 1, m: \"a\" }\n        const p: { k: number } = o\n    }\n}\n")
    file(WRITE "${WORK_DIR}/wrong-one.ts" "export function one(): number {\n    return missingOne;\n}\n")
    file(WRITE "${WORK_DIR}/wrong-two.ts" "export function two(): number {\n    return missingTwo;\n}\n")
    file(WRITE "${WORK_DIR}/bogus-one.ts" "export function bogusOne(): void {\n    inline_asm(\"bogusone\", \"\");\n}\n")
    file(WRITE "${WORK_DIR}/bogus-two.ts" "export function bogusTwo(): void {\n    inline_asm(\"bogustwo\", \"\");\n}\n")

    file(WRITE "${WORK_DIR}/made.ts" "export function made(): number[] {\n    return [1, 2, 3];\n}\n")
    file(WRITE "${WORK_DIR}/lost.ts" "/// <reference path=\"nothere.d.ts\" />\nexport function lost(): number {\n    return 1;\n}\n")
    file(WRITE "${WORK_DIR}/shared.ts" "function shared(): number {\n    return 7;\n}\n")
    file(WRITE "${WORK_DIR}/extra.ts" "export function extra(): number {\n    return shared();\n}\n")
    file(WRITE "${WORK_DIR}/cycle-a.ts" "import './fine';\nimport { b } from './cycle-b';\n\nexport function a(n: number): number {\n    return n > 0 ? b(n - 1) : 0;\n}\n")
    file(WRITE "${WORK_DIR}/cycle-b.ts" "import { a } from './cycle-a';\n\nexport function b(n: number): number {\n    return a(n);\n}\n")
    file(WRITE "${WORK_DIR}/cycle-back.ts" "import { early } from './cycle-main';\n\nexport function back(): number {\n    return early();\n}\n")

    set(fine_warns "fine.ts:6:34: warning")
    set(assembler_error "(invalid|unrecognized) instruction mnemonic")

    # check(<label> <source> SAYS <regular expressions, in their order> [NOT <...>] [RUNS <the program's output>] [OPTIONS <...>])
    function(check label source)
        cmake_parse_arguments(arg "" "RUNS" "SAYS;NOT;OPTIONS" ${ARGN})
        file(WRITE "${WORK_DIR}/${label}.ts" "${source}")
        foreach(jobs 1 2 16)
            build(many "${label}.ts" -mm=none ${OPT} ${arg_OPTIONS} "--jobs=${jobs}")
            if(jobs EQUAL 1)
                set(one_STATUS "${many_STATUS}")
                set(one_TEXT "${many_TEXT}")
            else()
                same_as_one("${label} --jobs=${jobs}")
            endif()

            if(arg_RUNS)
                if(many_STATUS EQUAL 0)
                    run_program("${label} --jobs=${jobs}" "${arg_RUNS}")
                else()
                    string(APPEND failures "\n  ${label} --jobs=${jobs}: exit ${many_STATUS}: ${many_TEXT}")
                endif()
            elseif(many_STATUS EQUAL 0 OR EXISTS "${WORK_DIR}/program${exe_ext}")
                string(APPEND failures "\n  ${label} --jobs=${jobs}: exit ${many_STATUS}, or there is a program")
            endif()

            set(rest "${many_TEXT}")
            foreach(said IN LISTS arg_SAYS)
                if("${rest}" MATCHES "${said}")
                    string(FIND "${rest}" "${CMAKE_MATCH_0}" at)
                    string(LENGTH "${CMAKE_MATCH_0}" length)
                    math(EXPR at "${at} + ${length}")
                    string(SUBSTRING "${rest}" ${at} -1 rest)
                else()
                    string(APPEND failures "\n  ${label} --jobs=${jobs}: does not say, in this place, ${said}: ${many_TEXT}")
                endif()
            endforeach()

            foreach(not_said IN LISTS arg_NOT)
                if("${many_TEXT}" MATCHES "${not_said}")
                    string(APPEND failures "\n  ${label} --jobs=${jobs}: says ${not_said}: ${many_TEXT}")
                endif()
            endforeach()
        endforeach()

        set(failures "${failures}" PARENT_SCOPE)
    endfunction()

    # errors in two imports: the first one's alone
    check(two-imports "import './fine';\nimport { one } from './wrong-one';\nimport { two } from './wrong-two';\n\nfunction main() {\n    print(one(), two());\n}\n"
          SAYS "${fine_warns}" "missingOne" NOT "missingTwo")
    # in the program and in an import: the program's alone
    check(program-and-import "import './fine';\nimport { one } from './wrong-one';\n\nfunction main() {\n    print(one(), missingMain);\n}\n"
          SAYS "missingMain" NOT "missingOne" "${fine_warns}")
    # the assembler's, once a module is finished: after what finishing an earlier one said (its report), and what
    # generating every one did
    check(assembler "import './fine';\nimport { bogusOne } from './bogus-one';\n\nfunction main() {\n    bogusOne();\n}\n"
          SAYS "${fine_warns}" "${assembler_error} 'bogusone'")
    check(assembler-report "import { made } from './made';\nimport { bogusOne } from './bogus-one';\n\nfunction main() {\n    print(made().length);\n    bogusOne();\n}\n"
          OPTIONS --stack-promotion-report
          SAYS "made.ts:[0-9]+:[0-9]+: remark: stack-promotion" "${assembler_error} 'bogusone'" NOT "assembler-report.ts")
    # ...in two imports, and in the program too: the first import's alone
    check(assembler-three "import { bogusOne } from './bogus-one';\nimport { bogusTwo } from './bogus-two';\n\nfunction main() {\n    bogusOne();\n    bogusTwo();\n    inline_asm(\"bogusmain\", \"\");\n}\n"
          SAYS "${assembler_error} 'bogusone'" NOT "bogustwo" "bogusmain")
    # the assembler's in an import, and a later one that cannot be generated: none is finished then
    check(assembler-and-wrong "import { bogusOne } from './bogus-one';\nimport { two } from './wrong-two';\n\nfunction main() {\n    bogusOne();\n    print(two());\n}\n"
          SAYS "missingTwo" NOT "bogusone")

    # A reference that is missing is said once (#2646), by the program that reaches it
    check(missing-reference "import { lost } from './lost';\n\nfunction main() {\n    print(lost());\n}\n"
          SAYS "nothere.d.ts" NOT "nothere.d.ts.*nothere.d.ts.*nothere.d.ts")

    # A module the scan finds and generation does not follow: it is in the program's own module by its reference, and has
    # an error compiled by itself
    check(not-followed "/// <reference path=\"shared.ts\" />\n/// <reference path=\"extra.ts\" />\nimport './fine';\nimport './extra';\n\nfunction main() {\n    print(\"done.\", extra());\n}\n"
          SAYS "${fine_warns}" NOT "error:" RUNS "done. 7|")
    # ...and one the scan does not find
    check(not-found "import fine = require('./fine');\n\nfunction main() {\n    const it = new fine.Fine();\n    it.add(2);\n    print(\"done.\", it.n);\n}\n"
          SAYS "${fine_warns}" NOT "${fine_warns}.*${fine_warns}" RUNS "done. 2|")

    # That the modules are compiled at the same time at all, by --jobs and not by the machine: the build then says how many
    # files the scan of the imports gave it to compile, whatever order the threads run in
    file(WRITE "${WORK_DIR}/route.ts" "import './fine';\nimport './made';\n\nfunction main() {\n}\n")
    set(ENV{TSLANG_MLIRGEN_STATS} 1)
    foreach(jobs 1 2 16)
        set(scanned "")
        if(jobs GREATER 1)
            set(scanned "importsScanned=2")
        endif()

        build(many route.ts -mm=none ${OPT} "--jobs=${jobs}")
        string(REGEX MATCH "importsScanned=[0-9]+" found "${many_TEXT}")
        if(NOT many_STATUS EQUAL 0 OR NOT found STREQUAL scanned)
            string(APPEND failures "\n  route --jobs=${jobs}: exit ${many_STATUS}, says '${found}', not '${scanned}': ${many_TEXT}")
        endif()
    endforeach()
    unset(ENV{TSLANG_MLIRGEN_STATS})

    # ...but with TSLANG_GPU_DUMP one after another: its files are named by the GPU only
    set(ENV{TSLANG_MLIRGEN_STATS} 1)
    set(ENV{TSLANG_GPU_DUMP} "${WORK_DIR}/dump")
    build(many route.ts -mm=none ${OPT} --jobs=16)
    if(NOT many_STATUS EQUAL 0 OR many_TEXT MATCHES "importsScanned")
        string(APPEND failures "\n  route, TSLANG_GPU_DUMP: exit ${many_STATUS}: ${many_TEXT}")
    endif()
    unset(ENV{TSLANG_GPU_DUMP})
    unset(ENV{TSLANG_MLIRGEN_STATS})

    # An error of LLVM that ends the process, in a module after one that has failed: the first one's error. The later one
    # is long, and LLVM stops at its last function, when the first has long failed - but on a busy machine perhaps not: one
    # right answer of several is enough, as LLVM's error was the only answer without the rule (OrderedMessages::endAt).
    if(X86)
        set(long "")
        foreach(i RANGE 1500)
            string(APPEND long "function f${i}(a: i32, b: i32): i32 {\n    let sum = a;\n    for (let i = 0; i < b; i++) {\n        sum += i * ${i};\n    }\n    return sum;\n}\n\n")
        endforeach()
        file(WRITE "${WORK_DIR}/floaty.ts" "${long}export function floaty(value: number): number {\n    return value * 1.5;\n}\n")
        file(WRITE "${WORK_DIR}/fatal-later.ts" "import { bogusOne } from './bogus-one';\nimport { floaty } from './floaty';\n\nfunction main() {\n    bogusOne();\n    print(floaty(2));\n}\n")
        build(one fatal-later.ts -mm=none ${OPT} --mattr=-sse2 --jobs=1)
        if(one_STATUS EQUAL 0 OR NOT one_TEXT MATCHES "${assembler_error} 'bogusone'" OR one_TEXT MATCHES "LLVM ERROR")
            string(APPEND failures "\n  fatal-later --jobs=1: exit ${one_STATUS}: ${one_TEXT}")
        endif()

        foreach(jobs 2 16)
            foreach(try RANGE 1 5)
                build(many fatal-later.ts -mm=none ${OPT} --mattr=-sse2 "--jobs=${jobs}")
                if(many_STATUS STREQUAL one_STATUS AND many_TEXT STREQUAL one_TEXT)
                    break()
                endif()
            endforeach()

            same_as_one("fatal-later --jobs=${jobs}, the last of 5 tries")
        endforeach()
    endif()

    # an import cycle, built one module at a time: what was said before that was known is not said twice
    check(cycle "import { a } from './cycle-a';\n\nfunction main() {\n    print(\"done.\", a(3));\n}\n"
          SAYS "${fine_warns}" NOT "${fine_warns}.*${fine_warns}" RUNS "done. 0|")
    # ...the program's own module in it
    check(cycle-main "import { back } from './cycle-back';\n\nexport function early(): number {\n    return 1;\n}\n\nfunction main() {\n    print(\"done.\", back());\n}\n"
          RUNS "done. 1|")
    # no module but the program
    check(single "function main() {\n    print(\"done.\");\n}\n" RUNS "done.|")
    check(single-wrong "function main() {\n    print(missingMain);\n}\n" SAYS "missingMain")
    check(no-such-import "import './no-such-file';\n\nfunction main() {\n}\n" SAYS "no-such-file")
elseif(CASE STREQUAL "limit" OR CASE STREQUAL "jit-limit")
    file(WRITE "${WORK_DIR}/one.ts" "export function one(): number {\n    return 1;\n}\n")
    file(WRITE "${WORK_DIR}/main.ts" "import { one } from './one';\n\nfunction main() {\n    print(\"done.\", one());\n}\n")

    # (a count the pool cannot take hung it: ended by the TIMEOUT)
    if(CASE STREQUAL "limit")
        set(command --emit=exe ${pic} --jobs=4294967295 "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
            main.ts -o=program${exe_ext})
    else()
        set(command --emit=jit "--jit-cache-dir=${WORK_DIR}/cache" --jit-jobs=4294967295 main.ts)
    endif()

    execute_process(
        COMMAND "${TSLANG}" --no-default-lib -mm=none ${OPT} ${command}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status
        TIMEOUT 60)
    if(NOT status EQUAL 0)
        string(APPEND failures "\n  exit ${status}: ${out}${err}")
    elseif(CASE STREQUAL "limit")
        run_program("--jobs=4294967295" "done. 1|")
    elseif(NOT out MATCHES "done\\. 1")
        string(APPEND failures "\n  --jit-jobs=4294967295 prints: ${out}${err}")
    endif()
else()
    message(FATAL_ERROR "CASE=${CASE}?")
endif()

if(failures)
    message(FATAL_ERROR "exe-jobs, ${CASE}:${failures}")
endif()
