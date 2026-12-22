# Under rc the result of a call through a function value is given back after its last use when every function of the
# program hands back what it returns (#2402). No run shows the leak, so the IR is read, after OwnedReturnConsumptionPass
# (--emit=mlir): `use` (and `useVirtual`, where there is one) releases what its call returned once - and not at all in a
# program with a function that may run off its end (EXPECTED=0).
cmake_minimum_required(VERSION 3.17.3)
execute_process(COMMAND "${TSLANG}" --emit=mlir --nowarn --no-default-lib -mm=rc "${FILE}"
                OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE result)
# the IR is printed to stderr
string(APPEND out "${err}")
if(NOT result EQUAL 0)
    message(FATAL_ERROR "tslang failed (${result}):\n${out}")
endif()

set(found 0)
foreach(function use useVirtual)
    string(REGEX MATCH "ts[.]Func @[^ ]*${function} " header "${out}")
    if(NOT header)
        continue()
    endif()
    math(EXPR found "${found} + 1")
    string(FIND "${out}" "${header}" begin)
    string(SUBSTRING "${out}" ${begin} -1 body)
    string(SUBSTRING "${body}" 1 -1 rest)
    string(FIND "${rest}" "ts.Func @" end)
    if(NOT end EQUAL -1)
        string(SUBSTRING "${rest}" 0 ${end} body)
    endif()

    string(REGEX MATCH "%([0-9]+) = \"ts[.]CallIndirect\"" call "${body}")
    if(NOT call)
        message(FATAL_ERROR "no call in `${function}`:\n${body}")
    endif()
    string(REGEX MATCHALL "\"ts[.]Release\"[(]%${CMAKE_MATCH_1}[)]" releases "${body}")
    list(LENGTH releases n)
    if(NOT n EQUAL EXPECTED)
        message(FATAL_ERROR "`${function}` releases its call's result ${n} times, not ${EXPECTED}:\n${body}")
    endif()
endforeach()
if(found EQUAL 0)
    message(FATAL_ERROR "no function `use` in:\n${out}")
endif()
