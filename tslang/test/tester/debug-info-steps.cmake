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
set(functions sum Point.len make Fields.constructor main callback)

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

    file(STRINGS "${ll}" ir_lines)
    file(REMOVE "${ll}")

    # !N = !DILocation(line: L, ...) -> line_N = L
    foreach(ir_line IN LISTS ir_lines)
        if(ir_line MATCHES "^!([0-9]+) = !DILocation\\(line: ([0-9]+)")
            set(line_${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
        endif()
    endforeach()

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

    # the reference counting routines the lowering makes are not stepped into either
    foreach(function IN LISTS defined)
        if(function MATCHES "^(tsrelv?_|tsretv?_|__tslang_)" AND NOT rows_${function} STREQUAL "")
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

if(failures)
    string(REPLACE ";" "\n" report "${failures}")
    message(FATAL_ERROR "debug info steps:\n${report}")
endif()

message(STATUS "debug info steps: each function stops once at each statement")
