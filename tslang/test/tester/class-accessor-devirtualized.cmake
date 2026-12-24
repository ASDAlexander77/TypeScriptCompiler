# A getter or setter no class overrides is called directly (MLIRGenImpl::devirtualizeClosedMethods); one an override
# exists for is read of the vtable (tests/00class_accessor_devirtualized.ts). The IR is read (--emit=mlir).
cmake_minimum_required(VERSION 3.17.3)
execute_process(COMMAND "${TSLANG}" --emit=mlir --no-default-lib "${FILE}"
                OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE result)
# the IR is printed to stderr
string(APPEND out "${err}")
if(NOT result EQUAL 0)
    message(FATAL_ERROR "tslang failed (${result}):\n${out}")
endif()

# the body of a function, from its `ts.Func` to the next one
function(body_of name var)
    string(FIND "${out}" "ts.Func @${name} " begin)
    if(begin EQUAL -1)
        message(FATAL_ERROR "no function `${name}` in:\n${out}")
    endif()
    string(SUBSTRING "${out}" ${begin} -1 body)
    string(SUBSTRING "${body}" 1 -1 rest)
    string(FIND "${rest}" "ts.Func @" end)
    if(NOT end EQUAL -1)
        math(EXPR end "${end} + 1")
        string(SUBSTRING "${body}" 0 ${end} body)
    endif()
    set(${var} "${body}" PARENT_SCOPE)
endfunction()

body_of(addTo closed_body)
if(closed_body MATCHES "VirtualSymbolRef|ThisIndirectAccessor" OR NOT closed_body MATCHES "@Plain[.]get_n" OR NOT closed_body MATCHES "@Plain[.]set_n")
    message(FATAL_ERROR "`addTo` does not call the accessors of `Plain` directly:\n${closed_body}")
endif()

body_of(labelOf virtual_body)
if(NOT virtual_body MATCHES "VirtualSymbolRef")
    message(FATAL_ERROR "`labelOf` does not read `Base.label` through the vtable:\n${virtual_body}")
endif()
