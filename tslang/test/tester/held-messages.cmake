# The messages of modules compiled beside each other (tslang/heldmessages.h) are printed in the modules' order, however
# the modules finish, and nothing after the first that failed: held-messages-host.cpp makes the modules and checks the
# rest itself, and what it prints to stderr is compared here.

cmake_minimum_required(VERSION 3.17.3)

if(NOT DEFINED HOST)
    message(FATAL_ERROR "HOST is required")
endif()

execute_process(COMMAND "${HOST}" OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "held-messages: exit ${status}:\n${out}")
endif()

# the 120 orders of five modules; the unfinished one; four modules finished third, first, second, last (each call is
# followed by what it finished, and what it printed is before that); the ones ended in the middle; 300 rounds of 16 modules, the 13th the first to fail
string(REPEAT "m0;m1;\n" 120 expected)
string(APPEND expected "a;b;\n")
string(APPEND expected "<2>m0;<0>m1;m2;<1>m3;<3>\n")
# (what is before `<` was printed as soon as it could be)
string(APPEND expected "m0;<m2;>\nm0;<m2;>\n<m1;>\n<m1;>\n<m1;m4;>\n<m4;>\n<>\n")
string(REPEAT "0;1;2;3;4;5;6;7;8;9;10;11;12;\n" 300 rounds)
string(APPEND expected "${rounds}")

string(REPLACE "\r\n" "\n" err "${err}")
if(NOT err STREQUAL expected)
    message(FATAL_ERROR "held-messages: printed:\n${err}")
endif()
