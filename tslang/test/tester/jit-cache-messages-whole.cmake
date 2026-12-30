# With the JIT cache the files of a program are compiled at the same time, and read at the same time to find what they
# import. Each message is printed whole: one of another file is not printed in the middle of it (#2785).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# files of about one length, so that many are done at the same time, each with its own errors
set(errors_files 24)
set(errors_each 6)
set(program_syntax "")
set(program_types "")
foreach(index RANGE 1 ${errors_files})
    string(APPEND program_syntax "import './syntax${index}';\n")
    string(APPEND program_types "import './types${index}';\n")
    set(syntax "")
    set(types "")
    foreach(error RANGE 1 ${errors_each})
        string(APPEND syntax "let s${index}_${error} = ;\n")
        string(APPEND types "print(missing${index}_${error});\n")
    endforeach()
    file(WRITE "${WORK_DIR}/syntax${index}.ts" "${syntax}")
    file(WRITE "${WORK_DIR}/types${index}.ts" "${types}")
endforeach()
file(WRITE "${WORK_DIR}/syntax.ts" "${program_syntax}")
file(WRITE "${WORK_DIR}/types.ts" "${program_types}")

set(failures "")
foreach(kind syntax types)
    foreach(run RANGE 1 6)
        execute_process(
            COMMAND "${TSLANG}" --emit=jit -mm=none --no-default-lib --jit-jobs=8 ${kind}.ts
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULT_VARIABLE status)
        # each `error:` follows its own place, `<file>.ts:<line>:<column>: `, at the start of a line, and its text
        # follows it on that line (matched without its `[tslang(...)]`: a list of texts with one bracket is one text)
        string(REGEX MATCHALL "error:" all "${out}${err}")
        string(REGEX MATCHALL "(^|\n)[^\n]*${kind}[0-9]*\\.ts:[0-9]+:[0-9]+: error: [A-Za-z][A-Za-z]" whole "\n${out}${err}")
        list(LENGTH all all_count)
        list(LENGTH whole whole_count)
        if(status EQUAL 0 OR all_count EQUAL 0 OR NOT all_count EQUAL whole_count)
            string(APPEND failures "\n  ${kind}.ts, run ${run}: exit ${status}, ${whole_count} of ${all_count} errors whole:\n${out}${err}")
            break()
        endif()
        message(STATUS "${kind}.ts, run ${run}: ${all_count} errors, each whole")
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "jit-cache-messages-whole:${failures}")
endif()
