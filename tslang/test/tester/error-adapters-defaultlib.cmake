# An executable takes the keys adapters of the default library's Error classes (`.any_keys_<hash><Error>`: what reads an
# error held in an `any` by key) from the static default library, not made again in the program
# (--default-lib-adapters, tslang/defaultlibadapters.cpp): with them went all that makes text of an `any`, reads its
# keys and unboxes it, in every program that throws.
#
#   CASE=ir            what --emit=llvm gives with `on` and with `off`
#   CASE=run           an executable takes them by default, and prints what it prints with `off`
#   CASE=same          PROGRAM built with OPT (0 or 3) prints the same by default as with `off`, and takes the adapters of
#                      the library's classes it throws, and makes those of its own. With LINKED, that one is built to an object
#                      by itself, and linked with it
#   CASE=memory        rc_loop.ts, 200000 errors, under rc: its peak memory is the same by default as with `off`
#   CASE=heap          PROGRAM built with OPT under rc, on a heap that stops it at the first use of a freed block (guard-heap.c, GUARD_HEAP):
#                      it is not stopped, and makes and leaves as many blocks by default as with `off`. Windows
#   CASE=heap-sees     what `heap` and `memory` look for is seen, in a library whose adapter gives a text back once too
#                      often, or keeps it (error-adapters-fault.c, FAULT_RELEASE and FAULT_RETAIN)
#   CASE=own-names     a program's own classes named as the library's are not given the library's adapters, and its own
#                      TypeError is not what an adapter throws
#   CASE=no-marker     a library without the marker (one built before it): the adapters are made as before
#   CASE=missing-one   a library with the marker but not RangeError's adapter: that one is made
#   CASE=jit-unchanged the JIT and object files make their own by default; `on` is refused for the JIT and a DLL
#   CASE=x86           as `ir` for 32-bit Windows, whose symbols have a `_` in front: with a library of the Error classes
#                      made here (library_x86.ts), as the default library is rarely built for it. Of the default library
#                      it needs the declarations only
#   MM                 the memory model
#
# The default library is a separate build (TypeScriptCompilerDefaultLib). With none built for the model, or one built
# before the marker, the test prints SKIPPED (an error with TSLANG_REQUIRE_DEFAULT_LIB=1, which the workflows set for the
# tests named test-(jit|compile)-<model>-defaultlib-*: a compiler that no longer writes the marker is found there).

cmake_minimum_required(VERSION 3.17.3)

foreach(var CASE MM TSLANG TSLANG_BIN SOURCE_DIR WORK_DIR LLVM_BIN GC_LIB LLVM_LIB TSLANG_LIB DEFAULT_LIB_CANDIDATES)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

# says ${why} (a variable, not an argument: a macro's is pasted in, and a Windows path is no CMake string then)
macro(skip)
    if("$ENV{TSLANG_REQUIRE_DEFAULT_LIB}" STREQUAL "1")
        message(FATAL_ERROR "${why}")
    endif()
    message("SKIPPED: ${why}")
    return()
endmacro()

set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

set(default_lib "")
foreach(candidate "$ENV{DEFAULT_LIB_PATH}" ${DEFAULT_LIB_CANDIDATES})
    if(NOT candidate STREQUAL "" AND IS_DIRECTORY "${candidate}/defaultlib")
        set(default_lib "${candidate}")
        break()
    endif()
endforeach()
set(ENV{DEFAULT_LIB_PATH} "")
if(default_lib STREQUAL "")
    set(why "no default library built (set DEFAULT_LIB_PATH to the folder holding 'defaultlib')")
    skip()
endif()

if(WIN32)
    set(static_name "TypeScriptDefaultLib.lib")
    set(runtime "${TSLANG_BIN}/TypeScriptRuntime.dll")
else()
    # (libTypeScriptDefaultLib.a is a linker script naming it)
    set(static_name "libTypeScriptDefaultLibCore.a")
    set(runtime "${TSLANG_LIB}/libTypeScriptRuntime.so")
endif()

# (with the option, so that a compiler that has not got it fails here)
execute_process(COMMAND "${TSLANG}" --default-lib-adapters=auto --print-default-lib-dir=lib -mm=${MM}
    OUTPUT_VARIABLE lib_subdir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_VARIABLE err RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "tslang --default-lib-adapters=auto --print-default-lib-dir=lib: exit ${status}\n${err}")
endif()

# library_symbols(<library> <out-var>) - the text llvm-nm gives of what it defines
function(library_symbols library out_var)
    execute_process(COMMAND "${LLVM_BIN}/llvm-nm" --defined-only --extern-only "${library}"
        OUTPUT_VARIABLE out ERROR_QUIET RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "llvm-nm ${library}: exit ${status}")
    endif()
    set(${out_var} "${out}" PARENT_SCOPE)
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# run(<what> <out-var> <command...>) - fails unless it exits 0
function(run what out_var)
    execute_process(COMMAND ${ARGN}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "Stack dump|Assertion failed")
        message(FATAL_ERROR "-mm=${MM} ${what}: exit ${status}\n${out}\n${err}")
    endif()
    set(${out_var} "${out}${err}" PARENT_SCOPE)
endfunction()

if(CASE STREQUAL "x86")
    set(target "-mtriple=i686-pc-windows-msvc")
    set(library "${WORK_DIR}/library")
    file(COPY "${default_lib}/defaultlib" DESTINATION "${library}" REGEX "/defaultlib/(lib|dll)$" EXCLUDE)
    execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib -mm=${MM} ${target}
        OUTPUT_VARIABLE x86_subdir OUTPUT_STRIP_TRAILING_WHITESPACE)
    file(MAKE_DIRECTORY "${library}/${x86_subdir}")
    set(static_lib "${library}/${x86_subdir}/TypeScriptDefaultLib.lib")
    run("the x86 library --emit=obj" out
        "${TSLANG}" --emit=obj --export=none --no-default-lib -mm=${MM} ${target} "${SOURCE_DIR}/library_x86.ts"
        -o "${WORK_DIR}/library_x86.obj")
    run("the x86 library" out "${LLVM_BIN}/llvm-ar" rcs "${static_lib}" "${WORK_DIR}/library_x86.obj")
    library_symbols("${static_lib}" symbols)
    if(NOT symbols MATCHES " ___tskeys_contract_[0-9]+[\r\n]")
        message(FATAL_ERROR "-mm=${MM}: the x86 library has no marker\n${symbols}")
    endif()
else()
    set(library "${default_lib}")
    set(static_lib "${default_lib}/${lib_subdir}/${static_name}")
    if(NOT EXISTS "${static_lib}")
        set(why "no default library for -mm=${MM}: ${static_lib}")
        skip()
    endif()

    library_symbols("${static_lib}" symbols)
    if(NOT symbols MATCHES " (__tskeys_contract_[0-9]+)[\r\n]")
        set(why "${static_lib} has no __tskeys_contract_ marker (rebuild it)")
        skip()
    endif()
    set(marker "${CMAKE_MATCH_1}")
endif()

set(link_options "--gc-lib-path=${GC_LIB}" "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}")
# what an executable's module is when its code is made: --emit=exe writes no IR of its own
set(show_ir "--print-after=pre-isel-intrinsic-lowering")

# llvm_ir(<program> <mode> <library> <out-var>) - its LLVM IR, not optimized, for ${target}
function(llvm_ir program mode library out_var)
    set(file "${WORK_DIR}/${program}-${mode}.ll")
    run("${program} --emit=llvm, adapters ${mode}" out
        "${TSLANG}" --emit=llvm --opt_level=0 -mm=${MM} ${target} --default-lib-adapters=${mode} "--default-lib-path=${library}"
        "${SOURCE_DIR}/${program}.ts" -o "${file}")
    file(READ "${file}" ir)
    set(${out_var} "\n${ir}" PARENT_SCOPE)
endfunction()

# build_and_run(<program> <mode> <library> <ir-var> <out-var> [<tslang options...>]) - an executable's module, and what it
# prints
function(build_and_run program mode library ir_var out_var)
    set(exe "${WORK_DIR}/${program}-${mode}.exe")
    run("${program} --emit=exe, adapters ${mode}" ir
        "${TSLANG}" --emit=exe -mm=${MM} --default-lib-adapters=${mode} "--default-lib-path=${library}" ${link_options} ${show_ir} ${ARGN}
        "${SOURCE_DIR}/${program}.ts" -o "${exe}")
    run("${program} built with adapters ${mode}" out "${exe}")
    if(NOT out MATCHES "ALL DONE")
        message(FATAL_ERROR "-mm=${MM} ${program} built with adapters ${mode}: no ALL DONE\n${out}")
    endif()
    set(${ir_var} "\n${ir}" PARENT_SCOPE)
    set(${out_var} "${out}" PARENT_SCOPE)
endfunction()

set(adapter_of_error "[^\n]*@\"[.]any_keys_[0-9]+<!ts[.]class<")
# all that the adapters bring with them
set(chain "\ndefine [^\n]*@\"[.](any_keys_|any_string|any_key<|unbox)[^\n(]*")

# expect(<what> <ir-var> <defined|declared|none> <class>) - how the adapter of a library's class is there
function(expect what ir_var how class)
    set(there "none")
    if("${${ir_var}}" MATCHES "\ndefine ${adapter_of_error}${class},")
        set(there "defined")
    elseif("${${ir_var}}" MATCHES "\ndeclare ${adapter_of_error}${class},")
        set(there "declared")
    endif()
    if(NOT there STREQUAL how)
        message(FATAL_ERROR "-mm=${MM} ${what}: the keys adapter of ${class}: expected ${how}, is ${there}")
    endif()
endfunction()

# same(<program> <out-var> <the library's classes> <its own classes> [<tslang options...>]) - it prints the same with the
# library's adapters, which it takes for those classes, as with its own
function(same program out_var library_classes own_classes)
    # (with none, nothing would say that it takes an adapter)
    if("${library_classes}" STREQUAL "")
        message(FATAL_ERROR "${program}: no library_classes_${program}")
    endif()
    build_and_run(${program} auto "${default_lib}" ir taken ${ARGN})
    foreach(class ${library_classes})
        expect("${program}.exe, adapters auto" ir declared ${class})
    endforeach()
    foreach(class ${own_classes})
        expect("${program}.exe, adapters auto" ir defined ${class})
    endforeach()
    build_and_run(${program} off "${default_lib}" ir made ${ARGN})
    foreach(class ${library_classes} ${own_classes})
        expect("${program}.exe, adapters off" ir defined ${class})
    endforeach()
    if(NOT taken STREQUAL made OR NOT taken MATCHES "${printed_${program}}")
        message(FATAL_ERROR "-mm=${MM} ${program}: with the library's adapters it prints\n${taken}\nand with its own\n${made}")
    endif()
    set(${out_var} "${taken}" PARENT_SCOPE)
endfunction()

# the classes a program throws and boxes: the default library's, and its own
set(library_classes_every_error Error RangeError TypeError SyntaxError URIError ReferenceError EvalError AggregateError
    SuppressedError)
set(library_classes_subclass Error RangeError TypeError)
set(own_classes_subclass MyError DeeperError MyRangeError NotAnError)
set(library_classes_valueof Error TypeError)
set(own_classes_valueof Celsius)
set(library_classes_merged Error RangeError TypeError)
set(library_classes_import_main Error RangeError TypeError)
# (MiddleError is read by key in another module only: its adapter is there if the driver generated its module again)
set(library_classes_elsewhere_main Error RangeError TypeError)
set(own_classes_elsewhere_main "elsewhere_main_[0-9]+[.]MainError" "elsewhere_main_[0-9]+[.]DeepError"
    "elsewhere_middle_[0-9]+[.]MiddleError" "elsewhere_reader_[0-9]+[.]ReaderError")
set(library_classes_rc_loop RangeError)
set(library_classes_write_loop RangeError TypeError)
set(library_classes_refused_loop RangeError TypeError)
# (its adapter is there only as this module, which takes RangeError's, asks for what one made here would)
set(library_classes_object_main RangeError)
set(own_classes_object_main MyError)
set(library_classes_base_only_main Error)
set(own_classes_base_only_main "base_only_classes_[0-9]+[.]OwnTypeError" "base_only_classes_[0-9]+[.]OwnRangeError")
set(library_classes_base_only_program Error)
set(own_classes_base_only_program "base_only_program_[0-9]+[.]OwnTypeError" "base_only_program_[0-9]+[.]OwnRangeError")
# what a program prints, where to print the same with `off` is not enough
# (its fields that are not set, `filename` and `line`, are keys too, #2886)
set(printed_object_main "true 42 6\r?\n")
set(printed_base_only_main "cause=undefined&limit=10\r?\n.*cause=undefined&least=20\r?\n")
set(printed_base_only_program "${printed_base_only_main}")

# faulty_library(<name> <object> <out-var>) - the default library with <object>'s adapter of RangeError
# (error-adapters-fault.c), which calls the library's
function(faulty_library name object out_var)
    if(NOT symbols MATCHES " ([.]any_keys_[0-9]+<!ts[.]class<RangeError,[^\r\n]*)")
        message(FATAL_ERROR "no adapter of RangeError in ${static_lib}")
    endif()
    set(adapter "${CMAKE_MATCH_1}")
    copy_library(${name} changed)
    set(file "${changed}/${lib_subdir}/${static_name}")
    run("llvm-objcopy, the library" out "${LLVM_BIN}/llvm-objcopy" "--redefine-sym=${adapter}=the_library_adapter" "${file}")
    run("llvm-objcopy, the fault" out "${LLVM_BIN}/llvm-objcopy" "--redefine-sym=faulty_adapter=${adapter}"
        "${object}" "${WORK_DIR}/${name}.obj")
    run("llvm-ar" out "${LLVM_BIN}/llvm-ar" q "${file}" "${WORK_DIR}/${name}.obj")
    set(${out_var} "${changed}" PARENT_SCOPE)
endfunction()

# many_errors(<out-var>) - the source of rc_loop.ts with 200000 errors: a text kept of each is more than half as much memory again
function(many_errors out_var)
    file(READ "${SOURCE_DIR}/rc_loop.ts" source)
    string(REPLACE "const N = 2000;" "const N = 200000;" more "${source}")
    if(more STREQUAL source)
        message(FATAL_ERROR "rc_loop.ts: no N")
    endif()
    file(WRITE "${WORK_DIR}/rc_loop_200000.ts" "${more}")
    set(${out_var} "${WORK_DIR}/rc_loop_200000.ts" PARENT_SCOPE)
endfunction()

# peak_memory(<source> <mode> <library> <out-var> <printed-var>) - in tenths of a MiB, as mimalloc says at exit: the least
# of three runs, as what else the machine does adds to one
function(peak_memory source mode library out_var printed_var)
    get_filename_component(name "${library}" NAME)
    set(exe "${WORK_DIR}/peak-${mode}-${name}.exe")
    run("${source} --emit=exe, adapters ${mode}" out
        "${TSLANG}" --emit=exe -mm=${MM} --opt --opt_level=3 --default-lib-adapters=${mode} "--default-lib-path=${library}"
        ${link_options} "${source}" -o "${exe}")
    set(least "")
    set(ENV{MIMALLOC_SHOW_STATS} "1")
    foreach(i RANGE 1 3)
        run("${source} built with adapters ${mode}" out "${exe}")
        if(NOT out MATCHES "^(.*ALL DONE).* rss: ([0-9]+)[.]([0-9]) MiB")
            message(FATAL_ERROR "-mm=${MM} ${source}: no ALL DONE, or no peak memory\n${out}")
        endif()
        set(printed "${CMAKE_MATCH_1}")
        set(peak "${CMAKE_MATCH_2}${CMAKE_MATCH_3}")
        if(least STREQUAL "" OR peak LESS least)
            set(least ${peak})
        endif()
    endforeach()
    unset(ENV{MIMALLOC_SHOW_STATS})
    message("peak memory, adapters ${mode}: ${least} tenths of a MiB")
    set(${out_var} ${least} PARENT_SCOPE)
    set(${printed_var} "${printed}" PARENT_SCOPE)
endfunction()

# within_5_percent(<peak> <of> <out-var>)
function(within_5_percent peak of out_var)
    math(EXPR difference "(${peak} - ${of}) * 100")
    math(EXPR allowed "${of} * 5")
    if(difference GREATER allowed OR difference LESS -${allowed})
        set(${out_var} FALSE PARENT_SCOPE)
    else()
        set(${out_var} TRUE PARENT_SCOPE)
    endif()
endfunction()

# the options of OPT, of the cases that have it
if(OPT STREQUAL "0")
    set(opt --opt_level=0)
else()
    set(opt --opt --opt_level=${OPT})
endif()
set(on_guard_heap ${opt} --process-heap "--obj=${GUARD_HEAP}")

# blocks_left(<printed> <out-var>) - as guard-heap.c says at exit
function(blocks_left printed out_var)
    if(NOT printed MATCHES "GUARD HEAP: [0-9]+ blocks made, ([0-9]+) left")
        message(FATAL_ERROR "-mm=${MM}: not on the guard heap\n${printed}")
    endif()
    set(${out_var} ${CMAKE_MATCH_1} PARENT_SCOPE)
endfunction()

# copy_library(<name of a folder> <out-var>) - the default library as this model's programs link it, to be changed
function(copy_library name out_var)
    file(COPY "${default_lib}/defaultlib" DESTINATION "${WORK_DIR}/${name}"
        REGEX "/defaultlib/(lib|dll)$" EXCLUDE)
    get_filename_component(model_dir "${default_lib}/${lib_subdir}" ABSOLUTE)
    get_filename_component(parent "${WORK_DIR}/${name}/${lib_subdir}" DIRECTORY)
    file(COPY "${model_dir}" DESTINATION "${parent}")
    set(${out_var} "${WORK_DIR}/${name}" PARENT_SCOPE)
endfunction()

# rename_symbol(<library folder> <symbol>)
function(rename_symbol library symbol)
    set(file "${library}/${lib_subdir}/${static_name}")
    run("llvm-objcopy ${symbol}" out "${LLVM_BIN}/llvm-objcopy" "--redefine-sym=${symbol}=renamed_by_the_test" "${file}")
    library_symbols("${file}" renamed)
    string(FIND "${renamed}" " ${symbol}" at)
    if(NOT at EQUAL -1 OR NOT renamed MATCHES " renamed_by_the_test[\r\n]")
        message(FATAL_ERROR "${symbol} was not renamed in ${file}")
    endif()
endfunction()

if(CASE STREQUAL "ir" OR CASE STREQUAL "x86")
    foreach(program_class "throw|Error" "indexer|RangeError")
        string(REPLACE "|" ";" program_class "${program_class}")
        list(GET program_class 0 program)
        list(GET program_class 1 class)
        llvm_ir(${program} on "${library}" ir)
        if(ir MATCHES "${chain}")
            message(FATAL_ERROR "-mm=${MM} ${program}, adapters on: ${CMAKE_MATCH_0}")
        endif()
        expect("${program}, adapters on" ir declared ${class})
        llvm_ir(${program} off "${library}" ir)
        expect("${program}, adapters off" ir defined ${class})
    endforeach()
elseif(CASE STREQUAL "run")
    foreach(program_class "throw|Error" "indexer|RangeError" "map|Error")
        string(REPLACE "|" ";" program_class "${program_class}")
        list(GET program_class 0 program)
        list(GET program_class 1 class)
        build_and_run(${program} auto "${default_lib}" ir taken)
        expect("${program}.exe, adapters auto" ir declared ${class})
        build_and_run(${program} off "${default_lib}" ir made)
        expect("${program}.exe, adapters off" ir defined ${class})
        if(NOT taken STREQUAL made)
            message(FATAL_ERROR "-mm=${MM} ${program}: with the library's adapters it prints\n${taken}\nand with its own\n${made}")
        endif()
    endforeach()
elseif(CASE STREQUAL "same")
    if(DEFINED LINKED)
        run("${LINKED} --emit=obj" out "${TSLANG}" --emit=obj -mm=${MM} "--default-lib-path=${default_lib}" ${opt}
            "${SOURCE_DIR}/${LINKED}.ts" -o "${WORK_DIR}/${LINKED}.obj")
        list(APPEND opt "--obj=${WORK_DIR}/${LINKED}.obj")
    endif()
    same(${PROGRAM} out "${library_classes_${PROGRAM}}" "${own_classes_${PROGRAM}}" ${opt})
elseif(CASE STREQUAL "memory")
    many_errors(source)
    peak_memory("${source}" auto "${default_lib}" taken taken_out)
    peak_memory("${source}" off "${default_lib}" made made_out)
    within_5_percent(${taken} ${made} close)
    if(NOT close OR NOT taken_out STREQUAL made_out)
        message(FATAL_ERROR "-mm=${MM}: with the library's adapters ${taken} tenths of a MiB\n${taken_out}\nand with its own ${made}\n${made_out}")
    endif()
elseif(CASE STREQUAL "heap")
    same(${PROGRAM} out "${library_classes_${PROGRAM}}" "${own_classes_${PROGRAM}}" ${on_guard_heap})
    # (the count of blocks is in what is compared)
    blocks_left("${out}" left)
    message("${PROGRAM}: ${left} blocks left, with the library's adapters and with its own")
elseif(CASE STREQUAL "heap-sees")
    build_and_run(rc_loop off "${default_lib}" ir made ${on_guard_heap})

    # a text given back once too often: the error, which holds it still, is stopped at it
    faulty_library(release "${FAULT_RELEASE}" library)
    set(exe "${WORK_DIR}/release.exe")
    run("rc_loop with the fault" out "${TSLANG}" --emit=exe -mm=${MM} "--default-lib-path=${library}" ${link_options}
        ${on_guard_heap} "${SOURCE_DIR}/rc_loop.ts" -o "${exe}")
    execute_process(COMMAND "${exe}" OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
    if(NOT status EQUAL 99 OR NOT out MATCHES "GUARD HEAP: a (read|write) of memory that is freed")
        message(FATAL_ERROR "-mm=${MM}: a text released once too often is not seen: exit ${status}\n${out}\n${err}")
    endif()
    message("released once too often: ${out}")

    # a text kept: more blocks are left, and more memory is taken
    faulty_library(retain "${FAULT_RETAIN}" library)
    build_and_run(rc_loop auto "${library}" ir taken ${on_guard_heap})
    blocks_left("${taken}" taken_left)
    blocks_left("${made}" made_left)
    if(NOT taken_left GREATER made_left)
        message(FATAL_ERROR "-mm=${MM}: a text retained once too often is not seen\n${taken}\nand without the fault\n${made}")
    endif()
    message("retained once too often: ${taken_left} blocks left, and ${made_left} without")
    many_errors(source)
    peak_memory("${source}" auto "${library}" taken taken_out)
    peak_memory("${source}" off "${default_lib}" made made_out)
    within_5_percent(${taken} ${made} close)
    if(close)
        message(FATAL_ERROR "-mm=${MM}: 200000 texts kept are not seen: ${taken} tenths of a MiB, and ${made} without")
    endif()
elseif(CASE STREQUAL "own-names")
    build_and_run(own_names auto "${default_lib}" ir taken)
    foreach(class Error RangeError TypeError)
        expect("own_names.exe, adapters auto" ir declared ${class})
    endforeach()
    # (each of the program's own: `NS.TypeError`, `Other.Error`, and those of a function)
    foreach(class NS.RangeError NS.TypeError Other.Error)
        expect("own_names.exe, adapters auto" ir defined "\"?${class}\"?")
    endforeach()
    build_and_run(own_names off "${default_lib}" ir made)
    if(NOT taken STREQUAL made)
        message(FATAL_ERROR "-mm=${MM} own_names: with the library's adapters it prints\n${taken}\nand with its own\n${made}")
    endif()

    # (a name an adapter's source has, `throw new TypeError(...)`, that is the program's at its top level)
    build_and_run(own_type_error auto "${default_lib}" ir taken)
    expect("own_type_error.exe, adapters auto" ir declared RangeError)
    build_and_run(own_type_error off "${default_lib}" ir made)
    expect("own_type_error.exe, adapters off" ir defined RangeError)
    if(NOT taken STREQUAL made OR NOT taken MATCHES "has not got: TypeError\r?\n.*has not got: TypeError\r?\n")
        message(FATAL_ERROR "-mm=${MM} own_type_error: with the library's adapters it prints\n${taken}\nand with its own\n${made}")
    endif()
elseif(CASE STREQUAL "no-marker")
    copy_library(library changed)
    rename_symbol("${changed}" "${marker}")
    llvm_ir(throw on "${changed}" ir)
    expect("throw, adapters on" ir defined Error)
    build_and_run(throw on "${changed}" ir out)
    expect("throw.exe, adapters on" ir defined Error)
elseif(CASE STREQUAL "missing-one")
    if(NOT symbols MATCHES " ([.]any_keys_[0-9]+<!ts[.]class<RangeError,[^\r\n]*)")
        message(FATAL_ERROR "no adapter of RangeError in ${static_lib}")
    endif()
    set(missing "${CMAKE_MATCH_1}")
    copy_library(library changed)
    rename_symbol("${changed}" "${missing}")
    build_and_run(indexer auto "${changed}" ir out)
    expect("indexer.exe" ir defined RangeError)
    # (what the one made throws has its own in the library still)
    expect("indexer.exe" ir declared TypeError)
elseif(CASE STREQUAL "jit-unchanged")
    if(WIN32)
        set(ENV{PATH} "${GC_LIB}/../bin;$ENV{PATH}")
    endif()
    execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=dll -mm=${MM}
        OUTPUT_VARIABLE dll_subdir OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT IS_DIRECTORY "${default_lib}/${dll_subdir}")
        set(why "the default library for -mm=${MM} has no DLL: ${default_lib}/${dll_subdir}")
        skip()
    endif()
    run("throw --emit=jit" out
        "${TSLANG}" --emit=jit -mm=${MM} "--default-lib-path=${default_lib}" "--jit-cache-dir=${WORK_DIR}/cache"
        "--shared-libs=${runtime}" "${SOURCE_DIR}/throw.ts")
    if(NOT out MATCHES "caught\r?\nALL DONE")
        message(FATAL_ERROR "-mm=${MM} throw --emit=jit:\n${out}")
    endif()

    run("throw --emit=obj" out
        "${TSLANG}" --emit=obj -mm=${MM} "--default-lib-path=${default_lib}" "${SOURCE_DIR}/throw.ts" -o "${WORK_DIR}/throw.obj")
    library_symbols("${WORK_DIR}/throw.obj" defined)
    if(NOT defined MATCHES " [.]any_keys_[0-9]+<!ts[.]class<Error,")
        message(FATAL_ERROR "-mm=${MM} throw --emit=obj: the object has no keys adapter of Error\n${defined}")
    endif()

    foreach(kind jit dll)
        execute_process(COMMAND "${TSLANG}" --emit=${kind} --default-lib-adapters=on -mm=${MM} "--default-lib-path=${default_lib}"
                "${SOURCE_DIR}/throw.ts"
            WORKING_DIRECTORY "${WORK_DIR}" OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
        string(FIND "${err}" "--default-lib-adapters=on is not supported with --emit=${kind}" at)
        if(status EQUAL 0 OR at EQUAL -1)
            message(FATAL_ERROR "-mm=${MM} --emit=${kind} --default-lib-adapters=on: exit ${status}\n${out}\n${err}")
        endif()
    endforeach()
else()
    message(FATAL_ERROR "no such CASE: ${CASE}")
endif()

message("-mm=${MM} ${CASE}: checked with ${static_lib}")
