# npuMatMul and npuRun (docs/npu.md), tested without an NPU: the calls are compiled (npuMatMul to the runtime's
# __tslang_npu_matmul, one form each; npuRun's arrows to the runtime's programs), and the errors are checked. Running
# them needs an NPU and its driver: npu_matmul.ts and npu_run.ts (against the CPU), npu_matmul_bench.ts and
# npu_run_bench.ts (speed) by hand.

set(npu_compile_dir "${CMAKE_CURRENT_SOURCE_DIR}/compile")
set(npu_fail_pattern "error:|Stack dump|Assertion failed")

# a·b, a·bᵀ, aᵀ·b: forms 0, 1 and 2, after the snippet's checks
add_test(NAME test-npu-compile-matmul
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/matmul.ts" -o -)
set_tests_properties(test-npu-compile-matmul PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_matmul\\(ptr [^,]+, ptr [^,]+, ptr [^,]+, i32 2, i32 3, i32 4, i32 0\\).*call void @__tslang_npu_matmul\\([^)]*i32 1\\).*call void @__tslang_npu_matmul\\([^)]*i32 2\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)

function(tslang_add_npu_error_test name file message)
    add_test(NAME test-npu-error-${name}
             COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib ${ARGN} "${npu_compile_dir}/${file}")
    set_tests_properties(test-npu-error-${name} PROPERTIES PASS_REGULAR_EXPRESSION "${message}"
                                                           FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed"
                                                           TIMEOUT 120)
endfunction()

# the NPU computes in f16: float[] (or number[]) arrays are an error, not narrowed
tslang_add_npu_error_test(float-arrays float_arrays.ts
    "npuMatMul's arrays are f16\\[\\] \\(the NPU computes in f16\\): c is 'f32\\[\\]', a is 'f32\\[\\]', b is 'f32\\[\\]'")
tslang_add_npu_error_test(both-transposes both_transposes.ts "npuMatMul takes transposeA or transposeB, not both")
tslang_add_npu_error_test(unknown-option unknown_option.ts
    "npuMatMul's options are transposeA and transposeB, not 'accumulate'")
tslang_add_npu_error_test(rc matmul.ts "npuMatMul is supported under the default memory model \\(-mm=gc\\) only" -mm=rc)

# npuRun: each arrow is its program (postfix: inputs, constants, operations), the inputs' sizes passed as they run
add_test(NAME test-npu-compile-run
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/run.ts")
set_tests_properties(test-npu-compile-run PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 mm01 p2 add c0 max\".*\"p0 neg c2.5 mul softmax c2 pow\".*\"p0 abs sqrt p1 sigmoid min c1 min p0 c3 pow div\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(run-free-name run_free_name.ts
    "not 's' \\(only the arrow's own parameters: give it as an input\\)")
tslang_add_npu_error_test(run-inputs run_inputs.ts "npuRun's arrow takes 2 parameters, and is given 1 input")
tslang_add_npu_error_test(run-input-form run_input_form.ts
    "npuRun's input 1 is written in the call as \\[array, its sizes \\(1 to 4\\)\\]")
tslang_add_npu_error_test(run-numbers run_numbers.ts
    "npuRun's arrays are f16\\[\\] \\(the NPU computes in f16\\): input 1 is 'number\\[\\]'")
