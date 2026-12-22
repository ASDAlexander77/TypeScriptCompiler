# The line table a debugger steps through, for a program built WITH debug info and no optimisation
# (`--di --opt_level=0`, as a debug build compiles), under every memory model: the lines each
# function stops at, in order (DebugStepLocationsPass).
#
# Every op had the place of the expression it was made for, so a debugger stopped at each of them -
# the Visual Studio debugger at every column, a dozen times for one `return` - went back and forth
# over a statement written on two lines, went back to a variable's declaration to release it at the
# end of its scope, returned through the function's first line, and stepped into the compiler's glue
# (a class's `.new`, the reference counting routines) shown at the user's lines.
#
# The rows of a function are the lines of its instructions with a location, in the order they are in
# the IR, without repeats and without line 0 (no stop of its own: CodeView adds no row for it, DWARF
# debuggers skip it). A run, not this, shows where a debugger goes; the IR has the table it goes by.

if(NOT DEFINED TSLANG OR NOT DEFINED TESTS_DIR)
    message(FATAL_ERROR "TSLANG and TESTS_DIR are both required")
endif()

set(name 00debug_steps.ts)

# function -> its rows up to its `ret` (the cold paths laid out after it, an allocation that failed, are
# no step); see 00debug_steps.ts. The loop's `v` steps back to the `for` from the loop's head, not from
# the end of its body. Under gc `main` starts the collector first, at the function's own line.
set(expected_sum "12 13 14 15 18 19")
set(expected_Point.len "6 7 9")
set(expected_make "22 23")
# the constructor's line, its fields' initializers (one written after it too), then its own statements
set(expected_Fields.constructor "30 29 33 31 32")
# `noop();` keeps its row though `noop` has none; the callback's own rows end at its own brace
set(expected_main "37 38 39 40 41 42 43 44 47 50 51 52 53")
set(expected_main_gc "36 37 38 39 40 41 42 43 44 47 50 51 52 53")
set(expected_callback "47 48 49")
set(expected_helpers "56 57 58")
set(functions sum Point.len make Fields.constructor main callback helpers)

# the program's last line: the code made from the compiler's own TypeScript (a helper's source, Math.max's)
# was shown at its lines in that text, as lines of the program, past its end
file(READ "${TESTS_DIR}/${name}" source)
string(REGEX MATCHALL "\n" newlines "${source}")
list(LENGTH newlines last_line)

set(failures "")
foreach(model gc rc none own)
    set(ll "${name}.${model}.ll")
    execute_process(
        COMMAND "${TSLANG}" --emit=llvm --di --opt_level=0 -mm=${model} --no-default-lib
                "${TESTS_DIR}/${name}" -o=${ll}
        OUTPUT_QUIET
        ERROR_VARIABLE diagnostics
        RESULT_VARIABLE status)

    if(NOT status EQUAL 0)
        string(REGEX MATCH "[^\n]*error:[^\n]*" first_line "${diagnostics}")
        list(APPEND failures "  -mm=${model}: exit ${status}: ${first_line}")
        continue()
    endif()

    # (not the constants: a `[` alone in a string makes one list element of all that follows)
    file(STRINGS "${ll}" ir_lines REGEX "^[^@]")
    file(REMOVE "${ll}")

    # !N = !DILocation(line: L, ...) -> line_N = L
    # !N = !DIFile(filename: "00debug_steps.ts", ...): the program's file
    set(program_file "")
    foreach(ir_line IN LISTS ir_lines)
        if(ir_line MATCHES "^(![0-9]+) = !DIFile\\(filename: \"${name}\"")
            set(program_file "${CMAKE_MATCH_1}")
        endif()
    endforeach()

    # a function stepped over has no line of its own either: CodeView gives a function a row at its
    # subprogram's scope line, where a step into it stopped
    foreach(ir_line IN LISTS ir_lines)
        if(ir_line MATCHES "^define [^@]*@\"?(Point\\.\\.new|Point\\.\\.instanceOf|\\.math_[^\"( ]*|\\.inspect_[^\"( ]*|tsrelv?_[0-9]+|tsretv?_[0-9]+|__ts_[^\"( ]*)\"?\\(.* !dbg (![0-9]+)")
            set(glue_subprogram_${CMAKE_MATCH_2} "${CMAKE_MATCH_1}")
            list(APPEND glue_subprograms "${CMAKE_MATCH_2}")
        endif()
    endforeach()
    foreach(ir_line IN LISTS ir_lines)
        if(ir_line MATCHES "^(![0-9]+) = distinct !DISubprogram\\(.*[( ](line|scopeLine): [1-9]")
            if(DEFINED glue_subprogram_${CMAKE_MATCH_1})
                list(APPEND failures "  -mm=${model}: ${glue_subprogram_${CMAKE_MATCH_1}} has a line")
            endif()
        endif()
    endforeach()
    foreach(subprogram IN LISTS glue_subprograms)
        unset(glue_subprogram_${subprogram})
    endforeach()
    set(glue_subprograms "")

    # the helpers made from the compiler's own TypeScript are not in the program's file
    foreach(ir_line IN LISTS ir_lines)
        if(program_file AND ir_line MATCHES "!DISubprogram\\(name: \"(\\.(math|inspect)_[^\"]*)\".* file: ${program_file},")
            list(APPEND failures "  -mm=${model}: ${CMAKE_MATCH_1} is in ${name}")
        endif()
    endforeach()

    set(past_end "")
    foreach(ir_line IN LISTS ir_lines)
        if(ir_line MATCHES "^!([0-9]+) = !DILocation\\(line: ([0-9]+)")
            set(line_${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
            if(CMAKE_MATCH_2 GREATER last_line)
                list(APPEND past_end "${CMAKE_MATCH_2}")
            endif()
        endif()
    endforeach()
    if(past_end)
        list(REMOVE_DUPLICATES past_end)
        list(APPEND failures "  -mm=${model}: rows at lines [${past_end}] past the end of ${name} (${last_line} lines)")
    endif()

    set(current "")
    set(rows "")
    set(last "")
    set(returned FALSE)
    set(defined "")
    foreach(ir_line IN LISTS ir_lines)
        if(ir_line MATCHES "^define [^@]*@\"?([^\"( ]+)\"?\\(")
            set(current "${CMAKE_MATCH_1}")
            list(APPEND defined "${current}")
            set(rows "")
            set(last "")
            set(returned FALSE)
        elseif(ir_line STREQUAL "}" AND current)
            string(STRIP "${rows}" rows)
            set(rows_${current} "${rows}")
            set(current "")
        # (the alloca test first: a MATCHES that fails clears CMAKE_MATCH_1)
        elseif(current AND NOT returned AND NOT ir_line MATCHES " = alloca "
               AND ir_line MATCHES "^  [^#].*!dbg !([0-9]+)")
            set(row "${line_${CMAKE_MATCH_1}}")
            if(NOT row STREQUAL "" AND NOT row STREQUAL "0" AND NOT row STREQUAL last)
                string(APPEND rows " ${row}")
                set(last "${row}")
            endif()
            if(ir_line MATCHES "^  ret ")
                set(returned TRUE)
            endif()
        endif()
    endforeach()

    # the arrow given to forEach, by its generated name
    unset(rows_callback)
    foreach(function IN LISTS defined)
        if(function MATCHES "^\\.f_main\\.\\.af")
            set(rows_callback "${rows_${function}}")
        endif()
    endforeach()

    foreach(function IN LISTS functions)
        set(expected "${expected_${function}}")
        if(DEFINED expected_${function}_${model})
            set(expected "${expected_${function}_${model}}")
        endif()
        if(NOT "${rows_${function}}" STREQUAL "${expected}")
            list(APPEND failures "  -mm=${model}: ${function} stops at [${rows_${function}}], expected [${expected}]")
        endif()
    endforeach()

    # the reference counting routines the lowering makes are not stepped into either, nor the helpers
    foreach(function IN LISTS defined)
        if(function MATCHES "^(tsrelv?_|tsretv?_|__tslang_|\\.math_|\\.inspect_)" AND NOT rows_${function} STREQUAL "")
            list(APPEND failures "  -mm=${model}: ${function} stops at [${rows_${function}}], expected none")
        endif()
        unset(rows_${function})
    endforeach()

    # the class's own glue is not stepped into
    foreach(glue "Point..new" "Point..instanceOf")
        if(DEFINED rows_${glue} AND NOT rows_${glue} STREQUAL "")
            list(APPEND failures "  -mm=${model}: ${glue} stops at [${rows_${glue}}], expected none")
        endif()
        unset(rows_${glue})
    endforeach()

    foreach(function IN LISTS functions)
        unset(rows_${function})
    endforeach()
endforeach()

# A generic of another file made in the program is in that file, its blocks too: the blocks were in the
# program's file, so a debugger showed the generic's lines (a default library's Array.sort) as the
# program's, past its end.
set(work "${CMAKE_CURRENT_BINARY_DIR}/debug_steps_import")
file(MAKE_DIRECTORY "${work}")
file(WRITE "${work}/steps_module.ts" [=[
export function largest<T>(items: T[], less: (a: T, b: T) => boolean) {
    let best = items[0];
    for (const item of items) {
        if (less(best, item)) {
            best = item;
        }
    }

    return best;
}
]=])
file(WRITE "${work}/steps_main.ts" [=[
import { largest } from "./steps_module";

function main() {
    print(largest([3, 1, 2], (a, b) => a < b));
}
]=])
execute_process(
    COMMAND "${TSLANG}" --emit=llvm --di --opt_level=0 --no-default-lib steps_main.ts -o=steps_main.ll
    WORKING_DIRECTORY "${work}"
    OUTPUT_QUIET
    ERROR_VARIABLE diagnostics
    RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    string(REGEX MATCH "[^\n]*error:[^\n]*" first_line "${diagnostics}")
    list(APPEND failures "  import: exit ${status}: ${first_line}")
else()
    file(STRINGS "${work}/steps_main.ll" ir_lines)
    set(blocks "")
    set(generic_file "")
    foreach(ir_line IN LISTS ir_lines)
        if(ir_line MATCHES "^(![0-9]+) = !DIFile\\(filename: \"([^\"]+)\"")
            set(file_name_${CMAKE_MATCH_1} "${CMAKE_MATCH_2}")
        elseif(ir_line MATCHES "^(![0-9]+) = distinct !DISubprogram\\(name: \"([^\"]*)\".* file: (![0-9]+),")
            set(scope_file_${CMAKE_MATCH_1} "${CMAKE_MATCH_3}")
            # (kept first: a MATCHES sets CMAKE_MATCH_n again)
            set(subprogram_file "${CMAKE_MATCH_3}")
            if(CMAKE_MATCH_2 MATCHES "^largest")
                set(generic_file "${subprogram_file}")
            endif()
        elseif(ir_line MATCHES "^(![0-9]+) = distinct !DILexicalBlock\\(scope: (![0-9]+), file: (![0-9]+),")
            set(parent_${CMAKE_MATCH_1} "${CMAKE_MATCH_2}")
            set(block_file_${CMAKE_MATCH_1} "${CMAKE_MATCH_3}")
            list(APPEND blocks "${CMAKE_MATCH_1}")
        endif()
    endforeach()

    if(NOT generic_file OR NOT file_name_${generic_file} STREQUAL "steps_module.ts")
        list(APPEND failures "  import: largest is in [${file_name_${generic_file}}], expected steps_module.ts")
    endif()
    if(NOT blocks)
        list(APPEND failures "  import: no lexical blocks")
    endif()

    # each block is in the file of the function it is in
    foreach(block IN LISTS blocks)
        set(scope "${parent_${block}}")
        foreach(depth RANGE 32)
            if(DEFINED scope_file_${scope} OR NOT DEFINED parent_${scope})
                break()
            endif()
            set(scope "${parent_${scope}}")
        endforeach()
        if(DEFINED scope_file_${scope} AND NOT block_file_${block} STREQUAL scope_file_${scope})
            list(APPEND failures "  import: a block of a function of ${file_name_${scope_file_${scope}}} is in ${file_name_${block_file_${block}}}")
        endif()
    endforeach()
endif()
file(REMOVE_RECURSE "${work}")

if(failures)
    list(REMOVE_DUPLICATES failures)
    string(REPLACE ";" "\n" report "${failures}")
    message(FATAL_ERROR "debug info steps:\n${report}")
endif()

message(STATUS "debug info steps: each function stops once at each statement")
