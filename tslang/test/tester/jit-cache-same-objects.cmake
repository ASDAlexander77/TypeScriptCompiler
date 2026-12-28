# GitHub #2626: a file's object in the JIT cache is the same whether its imports were compiled before it in the run (it
# declares them from their declarations) or beside it (from their sources): the same at 1, 2 and 8 jobs. mid.ts's kept
# a function nothing calls when leaf.ts was declared from its declarations: an instance of a library generic, made in
# full there, names `Error`'s helpers. With the default library of each model that has one built.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR RUNTIME DEFAULT_LIB_CANDIDATES)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(WRITE "${WORK_DIR}/leaf.ts" "export function plain(n: number): number { return n + 1; }
export class Bag { m = new Map<string, number>(); put(k: string): void { this.m.set(k, 1); } }
")
file(WRITE "${WORK_DIR}/mid.ts" "import { plain } from './leaf';
export function twice(n: number): number { const a: any = n; print(`\${a}`); return plain(n); }
")
file(WRITE "${WORK_DIR}/prog.ts" "import { twice } from './mid';
function main() { print(twice(1)); }
")

set(ran 0)
foreach(mm gc rc none)
    execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=dll --opt --opt_level=3 -mm=${mm}
        OUTPUT_VARIABLE default_lib_subdir OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR default_lib_subdir STREQUAL "")
        message(FATAL_ERROR "tslang --print-default-lib-dir=dll -mm=${mm}: exit ${status}")
    endif()

    set(default_lib "")
    foreach(candidate "$ENV{DEFAULT_LIB_PATH}" ${DEFAULT_LIB_CANDIDATES})
        if(NOT candidate STREQUAL "" AND IS_DIRECTORY "${candidate}/${default_lib_subdir}")
            set(default_lib "${candidate}")
            break()
        endif()
    endforeach()

    if(default_lib STREQUAL "")
        if("$ENV{TSLANG_REQUIRE_DEFAULT_LIB}" STREQUAL "1")
            message(FATAL_ERROR "no ${mm} default library built in ${default_lib_subdir}")
        endif()
        continue()
    endif()

    set(first "")
    foreach(jobs 1 2 8)
        set(cache "${WORK_DIR}/${mm}-${jobs}")
        execute_process(COMMAND "${TSLANG}" --emit=jit -mm=${mm} "--default-lib-path=${default_lib}" "--shared-libs=${RUNTIME}"
                                "--jit-jobs=${jobs}" "--jit-cache-dir=${cache}" prog.ts
            WORKING_DIRECTORY "${WORK_DIR}" OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
        string(REGEX REPLACE "\r?\n" "|" out "${out}")
        if(NOT status EQUAL 0 OR NOT out STREQUAL "1|2|")
            message(FATAL_ERROR "-mm=${mm}, ${jobs} jobs: exit ${status}\n${out}${err}")
        endif()

        file(GLOB manifests "${cache}/*.deps")
        list(SORT manifests)
        set(objects "")
        foreach(manifest IN LISTS manifests)
            file(STRINGS "${manifest}" object REGEX "^object ")
            get_filename_component(name "${manifest}" NAME)
            list(APPEND objects "${name} ${object}")
        endforeach()

        if(first STREQUAL "")
            set(first "${objects}")
        elseif(NOT objects STREQUAL first)
            message(FATAL_ERROR "-mm=${mm}: the objects at ${jobs} jobs are not those at 1:\n${first}\n${objects}")
        endif()
    endforeach()

    math(EXPR ran "${ran} + 1")
endforeach()

if(ran EQUAL 0)
    message("SKIPPED: no default library built (set DEFAULT_LIB_PATH to the folder holding 'defaultlib')")
    return()
endif()

message(STATUS "${ran} models: done")
