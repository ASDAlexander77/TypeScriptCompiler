# A method no virtual call names leaves its class's vtable (#1339): the optimized IR of FILE, taken as the whole
# program (--whole-program, as --emit=exe takes its modules), under each memory model in MODELS, defines none of
# the functions in ABSENT (comma-separated) and still defines each in PRESENT.
cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG FILE WORK_DIR MODELS ABSENT PRESENT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

# comma-separated on the command line, as add_test splits a CMake list into arguments
foreach(var MODELS ABSENT PRESENT)
    string(REPLACE "," ";" ${var} "${${var}}")
endforeach()

get_filename_component(file_name "${FILE}" NAME_WE)
foreach(mm ${MODELS})
    set(ll "${WORK_DIR}/${file_name}_${mm}.ll")
    execute_process(COMMAND "${TSLANG}" --emit=llvm --opt --whole-program --no-default-lib -mm=${mm} "${FILE}" -o "${ll}"
                    OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "-mm=${mm}: tslang failed (${result}):\n${stdout}${stderr}")
    endif()

    file(READ "${ll}" ir)
    foreach(name ${ABSENT})
        string(REPLACE "." "\\." pattern "${name}")
        string(REGEX MATCH "\ndefine [^\n]*@${pattern}\\(" found "${ir}")
        if(NOT found STREQUAL "")
            message(FATAL_ERROR "-mm=${mm}: ${name} is still defined: its vtable slot keeps it")
        endif()
    endforeach()

    foreach(name ${PRESENT})
        string(REPLACE "." "\\." pattern "${name}")
        string(REGEX MATCH "@${pattern}[,( }]" found "${ir}")
        if(found STREQUAL "")
            message(FATAL_ERROR "-mm=${mm}: ${name} is gone, but a call reads its slot")
        endif()
    endforeach()
endforeach()
