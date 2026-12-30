# npuMatMul, npuRun and npuLaunch (docs/npu.md), tested without an NPU: the calls are compiled (npuMatMul to the runtime's
# __tslang_npu_matmul, one form each; npuRun's arrows to the runtime's programs), and the errors are checked. Running
# them needs an NPU and its driver: npu_matmul.ts and npu_run.ts (against the CPU), npu_matmul_bench.ts and
# npu_run_bench.ts (speed) by hand; npu_conv_reduce.ts too (convolutions and reductions against the CPU), and
# npu_call.ts (@npu functions launched by calling them, against loops on the CPU),
# npu_kernels.ts (npuLaunch's kernels against the same kernels on the CPU), npu_stencils.ts (kernels reading
# neighbours and comparing their index, against the CPU), npu_gather.ts (kernels reading x[a * i + b] and
# x[idx[i]], against the CPU), npu_rows.ts (gathers by a
# scaled index, against the CPU), npu_values.ts (the index as
# a value, against the CPU), npu_index_values.ts (an int[]'s elements as values), npu_loop_bounds.ts (loops bounded by a
# parameter), npu_sparse.ts (an int[] at other elements than i), npu_ints.ts (ints past 2048, changed by ifs and loops), npu_batches.ts (npuRun of batches run in parts), npu_views.ts (npuRun of inputs reshaped, transposed and sliced),
# npu_group_repeat.ts (a group repeated on arrays that are one another's in changing ways, against the CPU),
# npu_array.ts (NpuArrays against f16[]s, bit for bit),
# npu_pools.ts (poolings, pads, resizes, 3-D convolutions and batched products the NPU's compiler gets wrong), npu_calls.ts (kernels calling functions, inlined, against the CPU), npu_index.ts (gathers by int[] and number[] index arrays and through locals, against
# the CPU), npu_loops.ts (kernels with loops, unrolled, against the CPU), and npu_groups.ts (calls one after another
# run as one graph, against the CPU; TSLANG_NPU_GROUP=0 runs them one at a time, the same results).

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
    "npuMatMul's arrays are f16\\[\\], Float16Array or NpuArray \\(the NPU computes in f16\\): c is 'f32\\[\\]', a is 'f32\\[\\]', b is 'f32\\[\\]'")
tslang_add_npu_error_test(both-transposes both_transposes.ts "npuMatMul takes transposeA or transposeB, not both")
tslang_add_npu_error_test(unknown-option unknown_option.ts
    "npuMatMul's options are transposeA and transposeB, not 'accumulate'")
# -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md): compiled as under gc and rc
add_test(NAME test-npu-compile-matmul-own
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${npu_compile_dir}/matmul.ts" -o -)
set_tests_properties(test-npu-compile-matmul-own PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_matmul\\([^)]*i32 0\\).*call void @__tslang_npu_matmul\\([^)]*i32 1\\).*call void @__tslang_npu_matmul\\([^)]*i32 2\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-run-own
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${npu_compile_dir}/run.ts" -o -)
set_tests_properties(test-npu-compile-run-own PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_begin.*call void @__tslang_npu_run_input.*call void @__tslang_npu_run_end"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)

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
    "npuRun's input 1 is written in the call as \\[array, its sizes \\(1 to 5\\)\\]")
tslang_add_npu_error_test(run-numbers run_numbers.ts
    "npuRun's arrays are f16\\[\\], Float16Array or NpuArray \\(the NPU computes in f16\\): input 1 is 'number\\[\\]'")

# npuRun's conditions: comparisons, && || ! and ? : (a select), and a condition left as the result
add_test(NAME test-npu-compile-run-conditions
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/run_conditions.ts")
set_tests_properties(test-npu-compile-run-conditions PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 c0 gt p0 c3 eq not and p0 c2 mul p0 neg sel\".*\"p0 c1 le p0 c2 ge or\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)

# npuLaunch: element-wise @kernels made programs - a number argument an input, locals inlined and a value used twice
# named once (s<k>, g<k>), ifs made selects, each written array a result, op=; under -mm=own too
add_test(NAME test-npu-compile-launch
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch.ts")
set_tests_properties(test-npu-compile-launch PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 c0 gt p0 p1 mul p2 add p2 sel s0\".*\"p0 c2 mul s0 c-1 lt s1 c1 p1 sel s5 g1 c-1 g0 c1 gt p0 c0.75 eq not and s2 c1 g0 sel s3 sel s4\".*\"p0 p1 p2 mul add s0\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-launch-own
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${npu_compile_dir}/launch.ts" -o -)
set_tests_properties(test-npu-compile-launch-own PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_begin.*call void @__tslang_npu_run_output.*call void @__tslang_npu_run_end"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# calls one after another whose arguments are names and numbers: a group, ended before each check's throw; a call
# whose arguments read an earlier call's result: none (the group's begin, its calls' and its end, then plain calls)
add_test(NAME test-npu-compile-groups
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/groups.ts" -o -)
set_tests_properties(test-npu-compile-groups PROPERTIES
                     PASS_REGULAR_EXPRESSION "define[^\n]*grouped.*call void @__tslang_npu_group_begin.*call void @__tslang_npu_group_end.*call void @__tslang_npu_run_end.*call void @__tslang_npu_run_end.*call void @__tslang_npu_run_end.*call void @__tslang_npu_group_end"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-groups-alone
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/groups.ts" -o -)
set_tests_properties(test-npu-compile-groups-alone PROPERTIES
                     PASS_REGULAR_EXPRESSION "define void @alone.*call void @__tslang_npu_run_end"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}|define void @alone.*call void @__tslang_npu_group_begin" TIMEOUT 120)
add_test(NAME test-npu-compile-groups-own
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${npu_compile_dir}/groups.ts" -o -)
set_tests_properties(test-npu-compile-groups-own PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_group_begin.*call void @__tslang_npu_run_end.*call void @__tslang_npu_group_end"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# a number given to a kernel: its value to the runtime (no array of one made for it)
add_test(NAME test-npu-compile-launch-number
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch.ts" -o -)
set_tests_properties(test-npu-compile-launch-number PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_input\\([^\n]*\n *call void @__tslang_npu_run_number\\(double 1.5"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-neighbour launch_neighbour.ts
    "npuLaunch: 'squares' runs on the NPU element-wise, so it reads x\\[i\\], x\\[i \\+ k\\], x\\[a \\* i \\+ b\\] or x\\[idx\\[i\\]\\] of its arrays")
tslang_add_npu_error_test(launch-gather-scaled launch_gather_scaled.ts
    "npuLaunch: 'evens' runs on the NPU element-wise, so it reads x\\[i\\], x\\[i \\+ k\\], x\\[a \\* i \\+ b\\] or x\\[idx\\[i\\]\\] of its arrays")
tslang_add_npu_error_test(launch-index-written launch_index_written.ts
    "npuLaunch: 'chase' runs on the NPU element-wise, so it reads another element than i only of an array it does not write: 'idx' is written")
# the index as a value (i * 2 + w, i % w == 0), and x[i * i]: made on the CPU, element by element
add_test(NAME test-npu-compile-launch-index
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_index.ts" -o -)
set_tests_properties(test-npu-compile-launch-index PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_values\\(i32 3\\).*call void @__tslang_npu_run_value\\(i32.*call void @__tslang_npu_run_elements\\(ptr [^,]+, i32 3\\).*call void @__tslang_npu_run_element\\(i32"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-int-branch launch_int_branch.ts
    "npuLaunch: 'k' runs on the NPU element-wise, so an int made of its index 'i' is made of it and numbers alone")
# an int assigned again stays the CPU's value: i * p, p 2 and then 3
add_test(NAME test-npu-compile-launch-int-assigned
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_assigned.ts")
set_tests_properties(test-npu-compile-launch-int-assigned PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-int-value launch_int_value.ts
    "npuLaunch: 'k' runs on the NPU element-wise, so its int 'p' is given whole numbers only")
tslang_add_npu_error_test(launch-shift-written launch_shift_written.ts
    "npuLaunch: 'prefix' runs on the NPU element-wise, so it reads another element than i only of an array it does not write")
# a stencil: its index compared with bounds (masks) and its neighbours (windows), 0 to 1 and n - 1, offsets -1 and 1
add_test(NAME test-npu-compile-launch-stencil
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_stencil.ts" -o -)
set_tests_properties(test-npu-compile-launch-stencil PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_mask\\(i32 0, double 0.0+e\\+00, i32 4\\).*call void @__tslang_npu_run_mask\\(i32 2, double 3.0+e\\+00, i32 4\\).*call void @__tslang_npu_run_window\\(ptr [^,]+, i32 -1, i32 4\\).*call void @__tslang_npu_run_window\\(ptr [^,]+, i32 1, i32 4\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# strides and a gather: x[2 * i + 1], x[3 - i] and x[idx[i]], their scales and offsets
add_test(NAME test-npu-compile-launch-gather
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_gather.ts" -o -)
set_tests_properties(test-npu-compile-launch-gather PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_stride\\(ptr [^,]+, double 2.0+e\\+00, double 1.0+e\\+00, i32 2\\).*call void @__tslang_npu_run_stride\\(ptr [^,]+, double -1.0+e\\+00, double 3.0+e\\+00, i32 2\\).*call void @__tslang_npu_run_gather\\(ptr [^,]+, ptr [^,]+, double 1.0+e\\+00, double 0.0+e\\+00, i32 2\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-loop launch_loop.ts
    "npuLaunch: 'powers' runs on the NPU element-wise, so a loop whose bound is known only when the program runs says its most passes too: `k < n && k < 16`")
tslang_add_npu_error_test(launch-loop-changed launch_loop_changed.ts
    "npuLaunch: 'k' runs on the NPU element-wise, so a loop's body does not change its bound")
# a bound the launch gives a constant: 2 passes, and 3
add_test(NAME test-npu-compile-launch-loop-argument
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_loop_argument.ts")
set_tests_properties(test-npu-compile-launch-loop-argument PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 c5 mul s0 c6 mul s1\".*\"p0 c5 mul s0 c6 mul s1 c7 mul s2\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# gathers through locals: by an int[] and a number[] (the runtime's own, exact past 2048) and by an f16[]
add_test(NAME test-npu-compile-launch-index-local
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_index_local.ts" -o -)
set_tests_properties(test-npu-compile-launch-index-local PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_gather_int\\(ptr [^,]+, ptr [^,]+, double 1.0+e\\+00, double 0.0+e\\+00, i32 3\\).*call void @__tslang_npu_run_gather\\(ptr [^,]+, ptr [^,]+, double 1.0+e\\+00, double 0.0+e\\+00, i32 3\\).*call void @__tslang_npu_run_gather_number\\(ptr [^,]+, ptr [^,]+, double 1.0+e\\+00, double 0.0+e\\+00, i32 3\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# an int[] index of "none" guarding its read: a mask of the index's values (j >= 0), then the gather
add_test(NAME test-npu-compile-launch-index-mask
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_index_mask.ts" -o -)
set_tests_properties(test-npu-compile-launch-index-mask PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_mask_int\\(ptr [^,]+, i32 1, double 0.0+e\\+00, i32 3\\).*call void @__tslang_npu_run_gather_int\\(ptr [^,]+, ptr [^,]+, double 1.0+e\\+00, double 0.0+e\\+00, i32 3\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# calls inlined: square(x[i]) (a parameter named i, the function's own), a function calling another
add_test(NAME test-npu-compile-launch-call
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_call.ts")
set_tests_properties(test-npu-compile-launch-call PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p0 mul s0 g0 mul s1 g0 add s2\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-call-outer launch_call_outer.ts
    "npuLaunch: 'twice' runs on the NPU element-wise, so a function it calls reads its own parameters and locals only, not 'scale'")
tslang_add_npu_error_test(launch-call-array launch_call_array.ts
    "npuLaunch: 'copy' runs on the NPU element-wise, so a function it calls takes f16 and number parameters: not 'a' of 'first'")
tslang_add_npu_error_test(launch-call-int launch_call_int.ts
    "npuLaunch: 'k' runs on the NPU element-wise, so a function it calls takes f16 and number parameters: not 'v' of 'f'")
tslang_add_npu_error_test(launch-call-global launch_call_global.ts
    "npuLaunch: 'k' runs on the NPU element-wise, so it assigns its own locals and its arrays' element i only, not 'count'")
tslang_add_npu_error_test(launch-int-local launch_int_local.ts
    "npuLaunch: 'k' runs on the NPU element-wise, so its int 'p' is given whole numbers only")
add_test(NAME test-npu-compile-launch-call-loop
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_call_loop.ts")
set_tests_properties(test-npu-compile-launch-call-loop PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p0 mul c0 add s0 p0 mul c1 add s1 p0 mul c2 add s2\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-call-recursive launch_call_recursive.ts
    "npuLaunch: 'ground' runs on the NPU element-wise, so a function it calls is not called again inside its own call: 'down'")
tslang_add_npu_error_test(launch-call-return launch_call_return.ts
    "npuLaunch: 'relu' runs on the NPU element-wise, so a function it calls has one return, `return value`, its last statement")
# an int[] index scaled and offset: (idx[i] + 1) * 4 - 2 is one scale and offset, as is 5 - idx[i]
add_test(NAME test-npu-compile-launch-rows
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_rows.ts" -o -)
set_tests_properties(test-npu-compile-launch-rows PROPERTIES
                     PASS_REGULAR_EXPRESSION "run_gather_int\\(ptr [^,]+, ptr [^,]+, double 4.0+e\\+00, double 2.0+e\\+00, i32 3\\).*run_gather_int\\(ptr [^,]+, ptr [^,]+, double -1.0+e\\+00, double 5.0+e\\+00, i32 3\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# an int parameter given 2.5 is 2, in an index and as a value
add_test(NAME test-npu-compile-launch-int-argument
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --opt --no-default-lib "${npu_compile_dir}/launch_int_argument.ts" -o -)
set_tests_properties(test-npu-compile-launch-int-argument PROPERTIES
                     PASS_REGULAR_EXPRESSION "run_stride\\(ptr [^,]+, double 2.0+e\\+00, double 0.0+e\\+00, i32 2\\).*run_number\\(double 2.0+e\\+00\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# x[i * s], s an f16: an index the CPU computes, as it rounds there
add_test(NAME test-npu-compile-launch-index-half
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_index_half.ts" -o -)
set_tests_properties(test-npu-compile-launch-index-half PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_elements\\(ptr [^,]+, i32 3\\).*call void @__tslang_npu_run_element\\(i32"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# an int[]'s or number[]'s element as a value (x[i] + idx[i]), one through a local also an index, and indices made of it
# the runtime's gathers do not take ((idx[i] + 1) * 4 of a number[], idx[i] * s of an f16 s, one an int local truncates)
function(tslang_add_npu_llvm_test name pattern)
    string(REPLACE "-" "_" file "${name}")
    add_test(NAME test-npu-compile-${name}
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/${file}.ts" -o -)
    set_tests_properties(test-npu-compile-${name} PROPERTIES PASS_REGULAR_EXPRESSION "${pattern}"
                         FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
endfunction()
tslang_add_npu_llvm_test(launch-index-value
    "call void @__tslang_npu_run_values\\(i32 3\\).*call void @__tslang_npu_run_value\\(i32")
tslang_add_npu_llvm_test(launch-index-local-value
    "call void @__tslang_npu_run_gather_int\\(.*call void @__tslang_npu_run_values\\(i32 3\\).*call void @__tslang_npu_run_value\\(i32")
tslang_add_npu_llvm_test(launch-rows-number
    "call void @__tslang_npu_run_elements\\(ptr [^,]+, i32 3\\).*call void @__tslang_npu_run_element\\(i32")
tslang_add_npu_llvm_test(launch-rows-half
    "call void @__tslang_npu_run_elements\\(ptr [^,]+, i32 3\\).*call void @__tslang_npu_run_element\\(i32")
tslang_add_npu_llvm_test(launch-rows-typed
    "call void @__tslang_npu_run_elements\\(ptr [^,]+, i32 3\\).*call void @__tslang_npu_run_element\\(i32")
tslang_add_npu_llvm_test(launch-rows-mask
    "call void @__tslang_npu_run_values\\(i32 3\\).*call void @__tslang_npu_run_value\\(i32.*call void @__tslang_npu_run_gather_int\\(")
# a bound known when the program runs, 2 passes at most: their count is a number the graph is given
tslang_add_npu_llvm_test(launch-loop-most "call void @__tslang_npu_run_number\\(double")
# an int[] at another element than i (start[i + 1]), as a value and in an index
tslang_add_npu_llvm_test(launch-index-offset
    "call void @__tslang_npu_run_elements\\(ptr [^,]+, i32 3\\).*call void @__tslang_npu_run_values\\(i32 3\\)")
# ints made exactly, not in the graph's f16 steps: of a parameter (one number), in a loop bounded at run time (3 and
# 9), and of a parameter and a loop's variable (a number for each pass)
add_test(NAME test-npu-compile-launch-int-parameter
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_parameter.ts")
set_tests_properties(test-npu-compile-launch-int-parameter PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 add s0\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-launch-int-loop
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_loop.ts")
set_tests_properties(test-npu-compile-launch-int-loop PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 c1 gt s2 c9 p1 c0 gt s0 c3 c1 sel s1 sel s3 add s4\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-launch-int-inputs
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_inputs.ts")
set_tests_properties(test-npu-compile-launch-int-inputs PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"c0 p0 p1 mul add s0 p0 p2 mul add s1 p0 p3 mul add s2 p0 p4 mul add s3 p0 p5 mul add s4\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# an int an if or ?: gives one of two values, then multiplied: each made exactly, the graph choosing by an array's
# value; one number where the CPU knows which
add_test(NAME test-npu-compile-launch-int-if
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_if.ts")
set_tests_properties(test-npu-compile-launch-int-if PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p0 c1 gt s0 p1 c35 sel s2 add s3\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-launch-int-if-number
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_if_number.ts")
set_tests_properties(test-npu-compile-launch-int-if-number PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 add s1\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-launch-int-conditional
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_conditional.ts")
set_tests_properties(test-npu-compile-launch-int-conditional PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p0 c1 gt s0 c3004 c10 sel s2 add s3\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-launch-int-if-index
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_if_index.ts")
set_tests_properties(test-npu-compile-launch-int-if-index PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 c2 gt s0 p1 p2 sel s2\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-launch-int-count
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/launch_int_count.ts")
set_tests_properties(test-npu-compile-launch-int-count PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 c2 gt .* c3 mul .* sel s[0-9]+\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-int-long launch_int_long.ts
    "npuLaunch: 'k' runs on the NPU element-wise, so an int is made on the CPU, in a text this one's is too long for")
tslang_add_npu_error_test(launch-index-f16 launch_index_f16.ts
    "npuLaunch: 'idx' of 'chase' is an f16\\[\\], Float16Array or NpuArray .* is read only, as idx\\[i\\] or at an index made of i and numbers")
tslang_add_npu_error_test(launch-loop-inputs launch_loop_inputs.ts
    "npuLaunch: 'blur7' reads 49 arrays, numbers, shifted arrays and index comparisons; a graph takes 32 inputs at most")
tslang_add_npu_error_test(launch-loop-passes launch_loop_passes.ts
    "npuLaunch: 'many' runs on the NPU element-wise, so it unrolls a loop of 64 passes at most, 1024 in all")
tslang_add_npu_error_test(launch-loop-size launch_loop_size.ts
    "npuLaunch: 'long' makes a graph of 769 constants and operations; the NPU's takes 490 at most")
tslang_add_npu_error_test(launch-loop-fraction launch_loop_fraction.ts
    "npuLaunch: 'halves' runs on the NPU element-wise, so a loop's start and step are whole numbers")
tslang_add_npu_error_test(launch-loop-shadow launch_loop_shadow.ts
    "npuLaunch: 'hidden' runs on the NPU element-wise, so a local of a loop or of an if's branch is a name of its own, not one of a local before it \\('v'\\)")
tslang_add_npu_error_test(launch-branch-shadow launch_branch_shadow.ts
    "npuLaunch: 'hidden' runs on the NPU element-wise, so a local of a loop or of an if's branch is a name of its own, not one of a local before it \\('v'\\)")
tslang_add_npu_error_test(launch-index-local-offset launch_index_local_offset.ts
    "npuLaunch: 'next' runs on the NPU element-wise, so it reads x\\[i\\], x\\[i \\+ k\\], x\\[a \\* i \\+ b\\] or x\\[idx\\[i\\]\\] of its arrays")
# a loop unrolled: three squarings, then x[i + k] for k = 1 and 2 (windows)
add_test(NAME test-npu-compile-launch-unrolled
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/launch_unrolled.ts" -o -)
set_tests_properties(test-npu-compile-launch-unrolled PROPERTIES
                     PASS_REGULAR_EXPRESSION "p0 p0 mul s0 g0 mul s1 g1 mul s2 p1 add s3 p2 add s4.*call void @__tslang_npu_run_window\\(ptr [^,]+, i32 1, i32 3\\).*call void @__tslang_npu_run_window\\(ptr [^,]+, i32 2, i32 3\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(launch-numbers launch_numbers.ts
    "npuLaunch: 'x' of 'twice' is an f16\\[\\], Float16Array or NpuArray \\(the NPU computes in f16\\) or a number, not 'number\\[\\]'")
tslang_add_npu_error_test(launch-not-kernel launch_not_kernel.ts "npuLaunch: 'twice' is not a @kernel function")

# a call of an @npu function is npuLaunch's: the same program and inputs, before the function is defined too; calls one
# after another a group, with npuLaunch's; a call from a kernel a plain one, in no group; under -mm=rc and -mm=own too
foreach(mm gc rc own)
    add_test(NAME test-npu-compile-call-${mm}
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=${mm} "${npu_compile_dir}/call.ts" -o -)
    set_tests_properties(test-npu-compile-call-${mm} PROPERTIES
                         PASS_REGULAR_EXPRESSION "p0 p1 mul s0.*define[^\n]*main.*call void @__tslang_npu_group_begin.*call void @__tslang_npu_run_number\\(double 1.5.*call void @__tslang_npu_run_end.*call void @__tslang_npu_run_end.*call void @__tslang_npu_run_end.*call void @__tslang_npu_group_end"
                         FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}|call void @__tslang_gpu_launch" TIMEOUT 120)
endforeach()
add_test(NAME test-npu-compile-call-in-kernel
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/call_in_kernel.ts")
set_tests_properties(test-npu-compile-call-in-kernel PROPERTIES
                     PASS_REGULAR_EXPRESSION "@twiceBoth"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}|__tslang_npu_" TIMEOUT 120)
tslang_add_npu_error_test(call-neighbour call_neighbour.ts
    "npuLaunch: 'squares' runs on the NPU element-wise, so it reads x\\[i\\]")
tslang_add_npu_error_test(call-both call_both.ts
    "'twice' is marked @gpu and @npu, so a call does not say which runs it")

# convolutions, pooling, batch normalization, reductions, reshapes, transposes, concatenations, slices, gathers, scatters, pads, resizes, top-k, layer and group norm, attention and GELU: conv<strides>,<pads>,<dilations> and r<name><axis>k<keepDims>
add_test(NAME test-npu-compile-conv-reduce
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-conv-reduce PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 conv2,2,1,0,1,1 p2 add relu\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-reduce
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-reduce PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p0 rmean-1k1 sub p0 rsum0k0 p0 rmax-1k0 mul p0 rmin1k0 div add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(conv-option conv_option.ts "npuConv2d's options are strides, pads, dilations and groups, not 'padding'")
tslang_add_npu_error_test(reduce-axis reduce_axis.ts
    "npuSum takes the array, and the axis \\(an integer, -1 the last, or the axes \\[a, b, ...\\]\\) and keepDims \\(true or false\\) written in the call")
add_test(NAME test-npu-compile-pool
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-pool PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 mpool2,2,2,2,0,0 apool3,2,1,1,1,0\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(pool-kernel pool_kernel.ts "npuMaxPool's options are written in the call: \\{ kernel: k")
add_test(NAME test-npu-compile-batch-norm
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-batch-norm PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 p2 p3 p4 bn1.0000000000000001e-05 p0 p1 p2 p3 p4 bn0.5 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-reshape-transpose
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-reshape-transpose PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 reshape2,-1,5 transpose2,0,1 p0 reshape5,6 transpose add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(reshape-sizes reshape_sizes.ts "npuReshape\\(x, \\[sizes\\]\\) takes the sizes written in the call")
add_test(NAME test-npu-compile-concat-slice
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-concat-slice PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 slice-1,1,-1,2 p0 c2 mul cat-1n3 p0 cat0n1 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(slice-axis slice_axis.ts "npuSlice\\(x, axis, start, end\\?, step\\?\\) takes integers written in the call")
add_test(NAME test-npu-compile-gather-pad
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-gather-pad PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 gather-1 padc-1.5:1,0,2,3 p0 c2 gather0 pads0:1 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(pad-mode pad_mode.ts "npuPad's mode is \"constant\", \"edge\", \"reflect\" or \"symmetric\", not \"wrap\"")
add_test(NAME test-npu-compile-resize
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-resize PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 resizen0x0.5 p0 resizec0:4,4 resizel1:8,8 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(resize-mode resize_mode.ts "npuResize's mode is \"nearest\", \"linear\" or \"cubic\", not \"area\"")
add_test(NAME test-npu-compile-scatter-topk
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-scatter-topk PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 p2 scatter-1 p0 topk5,-1,1,0 p0 topk5,1,0,1 mul add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(topk-k topk_k.ts "npuRun's arrow: npuTopK\\(x, k, \\{ axis\\?, largest\\? \\}\\?\\) takes k")
add_test(NAME test-npu-compile-layer-norm-attention
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-layer-norm-attention PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 p2 attn1,0.25 mvn0.001 p3 mul p3 add p0 p1 p2 attn0,0 mvn1.0000000000000001e-05 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(attention-option attention_option.ts "npuAttention's options are causal \\(true or false\\) and scale")
add_test(NAME test-npu-compile-group-norm-gelu
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-group-norm-gelu PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 p2 gn2,1.0000000000000001e-05,1 gelu p0 gn4,0.01,0 gelutanh add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(gelu-approximate gelu_approximate.ts "npuGelu\\(x, \\{ approximate\\? \\}\\?\\) takes approximate")
add_test(NAME test-npu-compile-grouped-conv
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-grouped-conv PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 conv1,1,1,1,1,1,0 p0 p2 conv2,2,0,0,1,1,2 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-conv3d
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-conv3d PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 conv3d1,2,2,1,1,1,1,1,1 p0 p2 conv3d1,1,1,0,0,0,2,2,2,2 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(conv3d-strides conv3d_strides.ts "npuConv3d's options are written in the call: \\{ strides: s \\| \\[sd, sh, sw\\]")
add_test(NAME test-npu-compile-pool3d
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-pool3d PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 mpool3d1,2,2,1,2,2,0,0,0 p0 apool3d3,3,3,1,1,1,1,1,1 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(pool3d-kernel pool3d_kernel.ts "npuAvgPool3d's options are written in the call: \\{ kernel: k \\| \\[kd, kh, kw\\]")
add_test(NAME test-npu-compile-conv1d
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-conv1d PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 p1 conv1d2,1,1 p0 p2 conv1d1,0,2,2 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(conv1d-strides conv1d_strides.ts "npuConv1d's options are written in the call: \\{ strides: s, pads: p, dilations: d")
add_test(NAME test-npu-compile-pool1d
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-pool1d PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 mpool1d2,2,0 p0 apool1d3,2,1 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(pool1d-kernel pool1d_kernel.ts "npuMaxPool1d's options are written in the call: \\{ kernel: k, strides: s, pads: p \\}")
add_test(NAME test-npu-compile-global-pool
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-global-pool PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 gmax p0 gavg add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(global-pool-arguments global_pool_arguments.ts "npuGlobalAvgPool\\(x\\) takes the input \\[N, C, ...\\]")
add_test(NAME test-npu-compile-reduce-axes
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${npu_compile_dir}/conv_reduce.ts")
set_tests_properties(test-npu-compile-reduce-axes PROPERTIES
                     PASS_REGULAR_EXPRESSION "\"p0 rsum0,-1k0 p0 rmax1,2k1 add\""
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
# several results: the expressions' programs one after the other, the results after the first passed by npuRunOutput
add_test(NAME test-npu-compile-run-results
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/run.ts" -o -)
set_tests_properties(test-npu-compile-run-results PROPERTIES
                     PASS_REGULAR_EXPRESSION "p0 rsum-1k0 p0 rmax0k0.*call void @__tslang_npu_run_output\\(ptr [^)]+\\).*call void @__tslang_npu_run_end"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
tslang_add_npu_error_test(run-results run_results.ts
    "npuRun's results: a list of 1 to 8 arrays, \\[r0, r1, ...\\], and the arrow a list of as many expressions")
# Float16Arrays: each passed as its view, an f16[] of its own elements (the view's stub lowered)
add_test(NAME test-npu-compile-float16array
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${npu_compile_dir}/float16array.ts" -o -)
set_tests_properties(test-npu-compile-float16array PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_input\\(ptr %\\.gpu\\.view[^,]*, i32 2.*call void @__tslang_npu_run_end\\(ptr %\\.gpu\\.view.*call void @__tslang_npu_matmul\\(ptr %\\.gpu\\.view"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}|@\"__tslang_gpu_view" TIMEOUT 120)
# NpuArray: made, read, written and freed by the runtime's calls, and given to every kind of NPU call as its view; the
# collector's functions passed under gc, the counted handle under rc and own; and its errors
foreach(npu_array_mm gc rc own)
    set(npu_array_handle "GC_malloc_atomic")
    if (NOT npu_array_mm STREQUAL "gc")
        set(npu_array_handle "__tslang_npu_array_counted_alloc")
    endif()
    add_test(NAME test-npu-compile-array-${npu_array_mm}
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=${npu_array_mm} "${npu_compile_dir}/array.ts" -o -)
    set_tests_properties(test-npu-compile-array-${npu_array_mm} PROPERTIES
                         PASS_REGULAR_EXPRESSION "@\\.npu\\.collector = [^\n]*@${npu_array_handle}.*call ptr @__tslang_npu_array_new\\(ptr [^\n]*, i64 0, ptr @\\.npu\\.collector\\).*call ptr @__tslang_npu_array_new\\(ptr null, i64 4, ptr @\\.npu\\.collector\\).*call ptr @__tslang_npu_array_view.*call void @__tslang_npu_run_end.*call ptr @__tslang_npu_array_view.*call void @__tslang_npu_matmul.*call void @__tslang_npu_array_write.*call void @__tslang_npu_array_read.*call void @__tslang_npu_array_free"
                         FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}|@__tslang_npu_array_from|@__tslang_npu_array_zeros" TIMEOUT 120)
endforeach()
foreach(npu_array_mm gc rc own)
    add_test(NAME test-npu-compile-array-part-${npu_array_mm}
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=${npu_array_mm} "${npu_compile_dir}/array_part.ts" -o -)
    set_tests_properties(test-npu-compile-array-part-${npu_array_mm} PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_npu_array_write_part\\(ptr [^\n]*, i64 0, i64 9223372036854775807\\).*call void @__tslang_npu_array_write_part\\(ptr [^\n]*, i64 8, i64 2, i64 9223372036854775807\\).*call void @__tslang_npu_array_write_part\\(ptr [^\n]*, i64 4\\)"
                         FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
endforeach()
tslang_add_npu_error_test(array-part-place array_part_place.ts "'at' is a number, not a ")
tslang_add_npu_error_test(array-part-count array_part_count.ts "npuWrite\\(npuArray, array\\[, at\\[, from\\[, count\\]\\]\\]\\) takes an NpuArray")
tslang_add_npu_error_test(array-index array_index.ts "access expression is not applicable to NpuArray")
tslang_add_npu_error_test(array-cpu array_cpu.ts
    "an 'NpuArray' lives on the NPU and can't be given for 'f16\\[\\]': npuRun, npuMatMul and npuLaunch take it")
tslang_add_npu_error_test(array-given array_given.ts "a 'f16\\[\\]' can't be given for 'NpuArray': npuArray\\(...\\) makes one")
tslang_add_npu_error_test(array-floats array_floats.ts
    "npuArray\\(array\\) copies an f16\\[\\] or Float16Array to the NPU .*; not 'f32\\[\\]'")
tslang_add_npu_error_test(array-in-kernel array_in_kernel.ts "npuArray is for the CPU's code")
# -mm=rc: the same calls as under gc
add_test(NAME test-npu-compile-matmul-rc
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc "${npu_compile_dir}/matmul.ts" -o -)
set_tests_properties(test-npu-compile-matmul-rc PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_matmul\\([^)]*i32 0\\).*call void @__tslang_npu_matmul\\([^)]*i32 2\\)"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}" TIMEOUT 120)
add_test(NAME test-npu-compile-float16array-rc
         COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc "${npu_compile_dir}/float16array.ts" -o -)
set_tests_properties(test-npu-compile-float16array-rc PROPERTIES
                     PASS_REGULAR_EXPRESSION "call void @__tslang_npu_run_end\\(ptr %\\.gpu\\.view.*call void @__tslang_npu_matmul\\(ptr %\\.gpu\\.view"
                     FAIL_REGULAR_EXPRESSION "${npu_fail_pattern}|@\"__tslang_gpu_view" TIMEOUT 120)
