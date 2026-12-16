# SpeculativeDirectCallPass leaves the `any` run time's adapters out (00speculative_any_adapter.ts):
# `.any_call_1_1<...>`, made for a function given to `any`, has the type of `Shape.next(other)`. As a
# target it put a test that never passes (with the adapter's body inlined) before every such call,
# and here, with three adapters and two methods, it made more targets than the pass tries, so the
# methods were not tried either. The optimized `step` tests the methods and no adapter.
cmake_minimum_required(VERSION 3.17.3)
foreach(mm none rc)
    set(ll "${WORK_DIR}/speculative_any_adapter_${mm}.ll")
    execute_process(COMMAND "${TSLANG}" --emit=llvm --opt --opt_level=3 --no-default-lib -mm=${mm} "${FILE}" -o "${ll}"
                    OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "-mm=${mm}: tslang failed (${result}):\n${out}${err}")
    endif()
    file(READ "${ll}" ir)
    # (an exported name carries its file's module, `m_00x_<hash>.f` (#1577): the checks name f)
    string(REGEX REPLACE "@[A-Za-z0-9_]+_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]+[.]" "@" ir "${ir}")
    string(FIND "${ir}" "@step(" begin)
    if(begin EQUAL -1)
        message(FATAL_ERROR "-mm=${mm}: no function `step` in:\n${ir}")
    endif()
    string(SUBSTRING "${ir}" ${begin} -1 body)
    string(FIND "${body}" "\n}" end)
    string(SUBSTRING "${body}" 0 ${end} body)
    if(body MATCHES "any_call")
        message(FATAL_ERROR "-mm=${mm}: `step` tests an `any` adapter:\n${body}")
    endif()
    if(NOT body MATCHES "@Square\\.next" AND NOT body MATCHES "@Shape\\.next")
        message(FATAL_ERROR "-mm=${mm}: `step` does not try the methods directly:\n${body}")
    endif()
endforeach()
