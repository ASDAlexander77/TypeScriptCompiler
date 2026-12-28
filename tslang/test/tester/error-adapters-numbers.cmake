# An executable that takes the default library's keys adapters (--default-lib-adapters=auto) and uses no Date has nothing
# of Date in it: not its valueOf, its `.number_of_class<Date>`, its member table, nor any other method. The adapters make
# numbers of what an `any` holds, and once did so by a function that named every class with a valueOf, Date among them:
# about 115 KB of its code in every program that throws. The number of an object is asked of the object's own class now
# (MEMBERS_HEADER_NUMBER), so only a program that makes a Date has one.
#
# What is in an executable is what the linker kept: read from its map on Windows (an .exe has no symbols), and from the
# executable elsewhere. A program that does make a Date is looked at the same way first: there Date has to be found.
#
# The default library is a separate build (TypeScriptCompilerDefaultLib). With none built for the memory model MM, or one
# built before its adapters could be taken (no __tskeys_contract_ marker), the test prints SKIPPED (an error with
# TSLANG_REQUIRE_DEFAULT_LIB=1).

cmake_minimum_required(VERSION 3.17.3)

foreach(var MM TSLANG SOURCE_DIR WORK_DIR LLVM_BIN GC_LIB LLVM_LIB TSLANG_LIB DEFAULT_LIB_CANDIDATES)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(default_lib "")
foreach(candidate "$ENV{DEFAULT_LIB_PATH}" ${DEFAULT_LIB_CANDIDATES})
    if(NOT candidate STREQUAL "" AND IS_DIRECTORY "${candidate}/defaultlib")
        set(default_lib "${candidate}")
        break()
    endif()
endforeach()
set(ENV{DEFAULT_LIB_PATH} "")
set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

if(WIN32)
    set(static_name "TypeScriptDefaultLib.lib")
else()
    # (libTypeScriptDefaultLib.a is a linker script naming it)
    set(static_name "libTypeScriptDefaultLibCore.a")
endif()

set(why "")
execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib -mm=${MM}
    OUTPUT_VARIABLE lib_subdir OUTPUT_STRIP_TRAILING_WHITESPACE)
set(static_lib "${default_lib}/${lib_subdir}/${static_name}")
if(default_lib STREQUAL "" OR NOT EXISTS "${static_lib}")
    set(why "no default library for -mm=${MM} (set DEFAULT_LIB_PATH to the folder holding 'defaultlib')")
else()
    execute_process(COMMAND "${LLVM_BIN}/llvm-nm" --defined-only --extern-only "${static_lib}"
        OUTPUT_VARIABLE symbols ERROR_QUIET)
    if(NOT symbols MATCHES " __tskeys_contract_[0-9]+[\r\n]")
        set(why "${static_lib} has no __tskeys_contract_ marker (rebuild it)")
    endif()
endif()
if(NOT why STREQUAL "")
    if("$ENV{TSLANG_REQUIRE_DEFAULT_LIB}" STREQUAL "1")
        message(FATAL_ERROR "${why}")
    endif()
    message("SKIPPED: ${why}")
    return()
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
set(saved_link "$ENV{LINK}")

# date_symbols(<program> <out-var>) - the lines naming a symbol of Date in what the linker kept of the program
function(date_symbols program out_var)
    set(exe "${WORK_DIR}/${program}.exe")
    set(map "${WORK_DIR}/${program}.map")
    set(show_ir "")
    if(WIN32)
        # (link.exe and lld-link both read more options from LINK)
        set(ENV{LINK} "${saved_link} /MAP:\"${map}\"")
    else()
        # (the executable does not say whose a symbol is: what the program's own object defines is read here)
        set(show_ir "--print-after=pre-isel-intrinsic-lowering")
    endif()
    execute_process(COMMAND "${TSLANG}" --emit=exe --opt --opt_level=3 -mm=${MM} --default-lib-adapters=auto ${show_ir}
            "--default-lib-path=${default_lib}" "--gc-lib-path=${GC_LIB}" "--llvm-lib-path=${LLVM_LIB}"
            "--tslang-lib-path=${TSLANG_LIB}" "${SOURCE_DIR}/${program}.ts" -o "${exe}"
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
    set(ENV{LINK} "${saved_link}")
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "-mm=${MM} ${program}: --emit=exe: exit ${status}\n${out}\n${err}")
    endif()
    if(NOT WIN32)
        execute_process(COMMAND "${LLVM_BIN}/llvm-nm" --defined-only "${exe}"
            OUTPUT_FILE "${map}" ERROR_VARIABLE nm_err RESULT_VARIABLE status)
        if(NOT status EQUAL 0)
            message(FATAL_ERROR "llvm-nm ${exe}: exit ${status}\n${nm_err}")
        endif()
    endif()

    # the library's adapters are what is looked at: taken, not left out, and not the program's own
    set(adapter_of_error "[.]any_keys_[0-9]+<!ts[.]class<[A-Za-z]*Error,")
    file(STRINGS "${map}" adapters REGEX "${adapter_of_error}")
    if(adapters STREQUAL "")
        message(FATAL_ERROR "-mm=${MM} ${program}: no keys adapter of an error class in ${map}")
    endif()
    if(WIN32)
        # (the last column is the object, `<library>:<object>` for one of a library)
        file(STRINGS "${map}" own REGEX "${adapter_of_error}.*[ :][^ :]+$")
        list(FILTER own EXCLUDE REGEX " TypeScriptDefaultLib:[^ :]+$")
    else()
        string(REGEX MATCHALL "\ndefine [^\n]*${adapter_of_error}" own "\n${out}${err}")
    endif()
    if(NOT own STREQUAL "")
        list(GET own 0 own)
        message(FATAL_ERROR "-mm=${MM} ${program}: a keys adapter of an error class is not the default library's:\n${own}")
    endif()
    # (`Date.valueOf`, `Date..members`, `...<!ts.class<Date, ...`; not the C runtime's `GetDateFormatEx`)
    file(STRINGS "${map}" found REGEX "[ <]Date[.,]")
    set(${out_var} "${found}" PARENT_SCOPE)
endfunction()

date_symbols(date found)
foreach(symbol "Date[.]valueOf" "[.]number_of_class<!ts[.]class<Date," "Date[.][.]members")
    if(NOT found MATCHES "${symbol}")
        message(FATAL_ERROR "-mm=${MM}: a program that makes a Date has no '${symbol}': this test finds nothing\n${found}")
    endif()
endforeach()

foreach(program throw adapter_numbers)
    date_symbols(${program} found)
    if(NOT found STREQUAL "")
        string(REPLACE ";" "\n" found "${found}")
        message(FATAL_ERROR "-mm=${MM} ${program}: makes no Date, and its executable has\n${found}")
    endif()
endforeach()

message("-mm=${MM}: checked with ${static_lib}")
