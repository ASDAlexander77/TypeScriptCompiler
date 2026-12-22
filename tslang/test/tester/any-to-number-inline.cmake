# `<number>a` of an `any` holding a number is inlined (#2403): in `sum` of 00any_to_number_every_kind.ts the `any` made
# and read in the loop is no block on the heap, and no helper is called. No run shows how fast it is, so the IR is read.
cmake_minimum_required(VERSION 3.17.3)
execute_process(COMMAND "${TSLANG}" --emit=llvm --opt --opt_level=3 --nowarn --no-default-lib -mm=${MM} "${FILE}" -o -
                OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE result)
string(APPEND out "${err}")
if(NOT result EQUAL 0)
    message(FATAL_ERROR "tslang failed (${result}):\n${out}")
endif()

string(REGEX MATCH "define [^\n]*[@.]sum[(][^\n]*\n" header "${out}")
if(NOT header)
    message(FATAL_ERROR "no function `sum` in:\n${out}")
endif()
string(FIND "${out}" "${header}" begin)
string(SUBSTRING "${out}" ${begin} -1 body)
string(FIND "${body}" "\n}" end)
string(SUBSTRING "${body}" 0 ${end} body)
if(body MATCHES "call [^\n]*(malloc|[.]unbox)")
    message(FATAL_ERROR "`sum` makes a block or calls the helper:\n${body}")
endif()
