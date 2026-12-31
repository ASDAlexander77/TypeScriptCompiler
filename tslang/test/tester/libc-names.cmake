# A test program's own function called `read` replaces libc's in the object file test-runner links on Linux: the collector
# reads /proc/stat through it when it starts, and the program crashes there about half the times it is run. Named here,
# on every platform, so that such a test does not first fail in the Linux debug job.
set(names "read|write|open|close|free|malloc|calloc|realloc|mmap|munmap|signal|sigaction|time|access|getpid|getenv|memcpy|memset|strlen|exit|abort")
# (run by the JIT only: it is about these names. A generic function is no clash, its symbol names its types; and an
# error test is never linked. No IN_LIST: CMake 3 refuses it in a script that sets no policy)

file(GLOB programs "${TESTS_DIR}/tests/*.ts" "${TESTS_DIR}/defaultlib/*.ts")
set(found "")
foreach(program ${programs})
    get_filename_component(name "${program}" NAME)
    if(name STREQUAL "00libc_names.ts" OR name MATCHES "_error[.]ts$")
        continue()
    endif()

    file(STRINGS "${program}" lines REGEX "^(export )?(async )?(function|const|let|var)[ *]+(${names})[ (:=]")
    foreach(line ${lines})
        string(APPEND found "\n  ${name}: ${line}")
    endforeach()
endforeach()

if(found)
    message(FATAL_ERROR "a test program's function has the name of a libc function, rename it:${found}")
endif()
