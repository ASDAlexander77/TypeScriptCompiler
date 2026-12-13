# npuMatMul (docs/npu.md), tested without an NPU: the call is compiled to the runtime's __tslang_npu_matmul, one form
# each, and the errors are checked. Running it needs an NPU and its driver: npu_matmul.ts (the products against the
# CPU) and npu_matmul_bench.ts (its speed against gpuMatMul's) by hand.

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
