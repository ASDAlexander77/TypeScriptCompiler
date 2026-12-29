# gpuLaunch (docs/gpu.md), tested without a GPU: the kernels are compiled for each GPU this tslang has an LLVM
# backend for (--emit=llvm, which runs tslang/gpu.cpp), and the errors for what cannot run on one are checked.
# Running them needs a GPU and its driver: gpu_add_arrays.ts, gpu_saxpy_table.ts, gpu_add_ints.ts by hand.

set(gpu_compile_dir "${CMAKE_CURRENT_SOURCE_DIR}/compile")
# a compile that reports an error has failed whatever else it prints
set(gpu_fail_pattern "error:|Stack dump|Assertion failed")
# a kernel not compiled for a GPU, other than for want of lld (AMD's, which a machine without the HIP SDK lacks)
set(gpu_not_compiled "are not compiled for [^:]*: ([^g]|gpuLaunch: [^A])")

# one object of an object type given to a kernel: an error naming the named tuple to give (an array of an object type
# is taken: test-gpu-compile-object-type-kernel); found when the launch is generated, so with or without a GPU backend
add_test(NAME test-gpu-error-object-type-kernel-single
         COMMAND $<TARGET_FILE:tslang> --emit=mlir --no-default-lib "${gpu_compile_dir}/object_type_kernel_single.ts")
set_tests_properties(test-gpu-error-object-type-kernel-single PROPERTIES
                     PASS_REGULAR_EXPRESSION "a @kernel takes an object type as an array's elements \\('{x:number, y:number}\\[\\]', each object's fields copied in and back\\), not one object; give a named tuple, '\\[x:number, y:number\\]'"
                     FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

function(tslang_add_gpu_compile_test name arch pattern)
    add_test(NAME test-gpu-compile-${name}
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=${arch}
                     "${gpu_compile_dir}/kernel.ts" -o -)
    set_tests_properties(test-gpu-compile-${name} PROPERTIES PASS_REGULAR_EXPRESSION "${pattern}"
                                                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                             TIMEOUT 120)
endfunction()

set(gpu_any_backend FALSE)

# NVIDIA: the PTX, as text in the program, has the kernel's entry
if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
    set(gpu_any_backend TRUE)
    tslang_add_gpu_compile_test(nvidia sm_75 "\\.entry __gpu_add")
    # a float[] kernel and a float argument stay 32-bit
    add_test(NAME test-gpu-compile-float
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/float.ts" -o -)
    set_tests_properties(test-gpu-compile-float PROPERTIES PASS_REGULAR_EXPRESSION "\\.param \\.f32 __gpu_k_param_2"
                                                           FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|\\.f64"
                                                           TIMEOUT 120)
    # a kernel on its block's shared memory: a .shared array, and the barrier
    add_test(NAME test-gpu-compile-shared-nvidia
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/shared.ts" -o -)
    set_tests_properties(test-gpu-compile-shared-nvidia PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.shared \\.align 16 \\.b8 __gpu_shared_[0-9A-F]+\\[2048\\].*barrier\\.sync"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    # a field that a test narrowed, read after a call: the check throws on the CPU and is a trap here (#2678)
    foreach(gpu_narrowed_mm gc rc own)
        add_test(NAME test-gpu-compile-narrowed-after-call-${gpu_narrowed_mm}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 -mm=${gpu_narrowed_mm}
                         "${gpu_compile_dir}/narrowed_after_call.ts" -o -)
        set_tests_properties(test-gpu-compile-narrowed-after-call-${gpu_narrowed_mm} PROPERTIES
                             PASS_REGULAR_EXPRESSION "\\.entry __gpu_k.*trap;"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    endforeach()
    # its read in a loop has the array's data pointer in a register: not read again right before the element (#2539)
    add_test(NAME test-gpu-compile-barrier-reads
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75
                     "${gpu_compile_dir}/barrier_reads.ts" -o -)
    set_tests_properties(test-gpu-compile-barrier-reads PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.entry __gpu_sums"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|ld\\.global\\.b64[^al]*add\\.s64[^al]*ld\\.b32"
                         TIMEOUT 120)
    # kernels on 2D and 3D grids: an entry each, the extents passed first, and an array only read still not
    # copied back (b, 0x10000 over 4), and one written at y * w + x not copied in when w is the grid's width (a:
    # 0x400000 | 0x800000, w's argv slot 4 + 1 in bits 24-30)
    add_test(NAME test-gpu-compile-grid-nvidia
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/grid.ts" -o -)
    set_tests_properties(test-gpu-compile-grid-nvidia PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.entry __gpu_place_3d\\(.*\\.entry __gpu_scale_2d\\(.*\\[5 x i32\\] \\[i32 0, i32 0, i32 96468996, i32 65540, i32 0\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    # -mm=own under the JIT takes a program importing no .ts module as the whole program, as --emit=exe does (#1477):
    # its kernels' virtual calls reach only its own methods (no launch is run: no GPU needed). The JIT with its cache
    # (the default) and without
    add_test(NAME test-gpu-own-jit-whole-program
             COMMAND $<TARGET_FILE:tslang> --emit=jit --no-default-lib -mm=own --jit-cache=false
                     "${gpu_compile_dir}/own_jit_virtual.ts")
    add_test(NAME test-gpu-own-jit-whole-program-cached
             COMMAND $<TARGET_FILE:tslang> --emit=jit --no-default-lib -mm=own
                     "--jit-cache-dir=${CMAKE_CURRENT_BINARY_DIR}/own-jit-cache" "${gpu_compile_dir}/own_jit_virtual.ts")
    set_tests_properties(test-gpu-own-jit-whole-program test-gpu-own-jit-whole-program-cached
                         PROPERTIES PASS_REGULAR_EXPRESSION "own jit virtual: ok"
                                    FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                    TIMEOUT 120)
    # -mm=own for Linux: Itanium's marks of own's cleanup tries (ts.internal.eh_try) are no calls in a kernel
    add_test(NAME test-gpu-compile-own-linux
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own --gpu-arch=sm_75
                     -mtriple=x86_64-unknown-linux-gnu "${gpu_compile_dir}/own_linux.ts" -o -)
    set_tests_properties(test-gpu-compile-own-linux PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry __gpu_blockScan"
                                                               FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                               TIMEOUT 120)
    # a call of a @gpu function is a launch, a grid's too, before the function is defined as well
    add_test(NAME test-gpu-compile-call
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/call.ts" -o -)
    set_tests_properties(test-gpu-compile-call PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.entry __gpu_fill\\(.*\\.entry __gpu_place_2d\\(|\\.entry __gpu_place_2d\\(.*\\.entry __gpu_fill\\("
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    # Math.min/max of floats are compared as floats: no 64-bit floats
    add_test(NAME test-gpu-compile-min-max-float
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/min_max_float.ts" -o -)
    set_tests_properties(test-gpu-compile-min-max-float PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry __gpu_k\\("
                                                                   FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|\\.f64"
                                                                   TIMEOUT 120)
    # the Math library's float functions in a float kernel: no 64-bit floats
    add_test(NAME test-gpu-compile-math-float
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/math_float.ts" -o -)
    set_tests_properties(test-gpu-compile-math-float PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry __gpu_k\\("
                                                                FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|\\.f64"
                                                                TIMEOUT 120)
    # gpuReduce of a number and of an int, and a kernel gpuLaunch and gpuReduce both run: an entry for each
    add_test(NAME test-gpu-compile-reduce-both
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/reduce_both.ts" -o -)
    set_tests_properties(test-gpu-compile-reduce-both PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.entry __gpu_counts\\(.*\\.entry __gpu_reduce_counts\\(|\\.entry __gpu_reduce_counts\\(.*\\.entry __gpu_counts\\("
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
endif()

# Intel: the SPIR-V image is in the table; and, where spirv-val is found (the Vulkan SDK has it), it is valid
# under OpenCL's rules
if ("SPIRV" IN_LIST LLVM_TARGETS_TO_BUILD)
    set(gpu_any_backend TRUE)
    tslang_add_gpu_compile_test(intel intel "c\"intel\\\\00\"")
    find_program(TSLANG_SPIRV_VAL spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    if (TSLANG_SPIRV_VAL)
        set_tests_properties(test-gpu-compile-intel PROPERTIES
                             ENVIRONMENT "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/kernel"
                             FIXTURES_SETUP gpu-intel-spirv)
        add_test(NAME test-gpu-spirv-val
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/kernel.intel")
        set_tests_properties(test-gpu-spirv-val PROPERTIES FIXTURES_REQUIRED gpu-intel-spirv TIMEOUT 60)
    endif()
    # Math.min and Math.max: each fmin and fmax of the backend's, which give the other number for a NaN, with the NaN
    # chosen for it (#2543), in the kernel as the backend gets it
    add_test(NAME test-gpu-compile-min-max-nan-intel
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=intel "${gpu_compile_dir}/min_max.ts" -o -)
    set_tests_properties(test-gpu-compile-min-max-nan-intel PROPERTIES
                         ENVIRONMENT "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/min_max_nan"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" FIXTURES_SETUP gpu-intel-min-max-nan TIMEOUT 120)
    add_test(NAME test-gpu-min-max-nan-intel
             COMMAND ${CMAKE_COMMAND} -E cat "${CMAKE_CURRENT_BINARY_DIR}/min_max_nan.intel.ll")
    set_tests_properties(test-gpu-min-max-nan-intel PROPERTIES
                         PASS_REGULAR_EXPRESSION "@llvm\\.minimum\\.f64[^\n]*\n[^\n]*fcmp uno[^\n]*\n[^\n]*fadd double[^\n]*\n[^\n]*select i1.*@llvm\\.maximum\\.f64[^\n]*\n[^\n]*fcmp uno[^\n]*\n[^\n]*fadd double[^\n]*\n[^\n]*select i1"
                         FIXTURES_REQUIRED gpu-intel-min-max-nan TIMEOUT 60)
    # an atomic on 16-bit integers has no SPIR-V form every Intel GPU takes (LLVM's backend would stop the
    # compiler): refused for intel, by name
    add_test(NAME test-gpu-error-atomics16-intel
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=intel "${gpu_compile_dir}/atomics16.ts" -o -)
    set_tests_properties(test-gpu-error-atomics16-intel PROPERTIES
                         PASS_REGULAR_EXPRESSION "'k' has an atomic on 16-bit integers, which Intel's GPUs do not all have"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)
endif()

# AMD: needs an ld.lld that runs (the Linux package's needs libxml2.so.2, which not every system has), for a GPU's
# own code object and for a family's
if ("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
    set(gpu_any_backend TRUE)
    # what only the backend can tell, a kernel's two shared arrays being over AMD's 64 KB together: an error for a GPU
    # named in --gpu-arch, and one of the defaults left out with a warning (no lld needed: it fails before the link)
    set(shared_over_amd -DTSLANG=$<TARGET_FILE:tslang> "-DSOURCE=${gpu_compile_dir}/shared_over_amd.ts")
    add_test(NAME test-gpu-error-shared-over-amd
             COMMAND ${CMAKE_COMMAND} ${shared_over_amd} -DARCH=gfx11-generic
                     "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/shared-over-amd"
                     -P "${CMAKE_CURRENT_SOURCE_DIR}/shared-over-amd.cmake")
    set_tests_properties(test-gpu-error-shared-over-amd PROPERTIES TIMEOUT 120)
    # (the object needs a GPU left to compile for)
    if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD OR "SPIRV" IN_LIST LLVM_TARGETS_TO_BUILD)
        add_test(NAME test-gpu-compile-shared-over-amd-default
                 COMMAND ${CMAKE_COMMAND} ${shared_over_amd}
                         "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/shared-over-amd-default"
                         -P "${CMAKE_CURRENT_SOURCE_DIR}/shared-over-amd.cmake")
        set_tests_properties(test-gpu-compile-shared-over-amd-default PROPERTIES TIMEOUT 120)
    endif()
    find_program(TSLANG_GPU_LLD NAMES ld.lld HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH)
    if (TSLANG_GPU_LLD)
        execute_process(COMMAND "${TSLANG_GPU_LLD}" --version RESULT_VARIABLE gpu_lld_result OUTPUT_QUIET ERROR_QUIET)
        if (gpu_lld_result EQUAL 0)
            tslang_add_gpu_compile_test(amd "gfx1100,gfx11-generic" "c\"gfx11-generic\\\\00\"")
            # an object of a program: its COFF linker options stay out of the AMD (ELF) object (TSLANG_ISSUES 271)
            add_test(NAME test-gpu-compile-amd-obj
                     COMMAND $<TARGET_FILE:tslang> --emit=obj --no-default-lib --gpu-arch=gfx1100
                             "${gpu_compile_dir}/kernel.ts" -o "${CMAKE_CURRENT_BINARY_DIR}/gpu_amd_kernel.obj")
            set_tests_properties(test-gpu-compile-amd-obj PROPERTIES
                                 FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|Exception Code" TIMEOUT 120)
            set_tests_properties(test-gpu-compile-amd test-gpu-compile-amd-obj PROPERTIES
                                 ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}")
        else()
            message(STATUS "gpuLaunch AMD test skipped: ${TSLANG_GPU_LLD} does not run")
        endif()
    endif()
endif()

if (gpu_any_backend)
    # no --gpu-arch: every GPU there is a backend for (an AMD one without lld is left out with a warning)
    add_test(NAME test-gpu-compile-default
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/kernel.ts" -o -)
    set_tests_properties(test-gpu-compile-default PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                                                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                             TIMEOUT 120)
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        set_tests_properties(test-gpu-compile-default PROPERTIES ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()

    # what cannot run on a GPU is refused, with the reason
    set(gpu_error_names calls-cpu not-kernel reads-variable print-string)
    set(gpu_error_files calls_cpu not_kernel reads_variable print_string)
    set(gpu_error_patterns
        "a kernel calls '[^']+' \\(from 'k'\\), which does not run on the GPU"
        "'k' is not a @kernel function"
        "a kernel reads the program's variable 'scale', which the GPU does not share"
        "print in a kernel prints numbers, booleans and literal text")
    foreach(gpu_error_name gpu_error_file gpu_error_pattern IN ZIP_LISTS gpu_error_names gpu_error_files gpu_error_patterns)
        add_test(NAME test-gpu-error-${gpu_error_name}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/${gpu_error_file}.ts" -o -)
        set_tests_properties(test-gpu-error-${gpu_error_name} PROPERTIES PASS_REGULAR_EXPRESSION "${gpu_error_pattern}"
                                                                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed"
                                                                         TIMEOUT 120)
    endforeach()

    # an array the kernel only reads is marked so (0x10000 over its element size): it is not copied back
    add_test(NAME test-gpu-read-only-arrays
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/kernel.ts" -o -)
    set_tests_properties(test-gpu-read-only-arrays PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.gpu\\.kinds = private constant \\[3 x i32\\] \\[i32 65540, i32 65540, i32 4194308\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        set_tests_properties(test-gpu-read-only-arrays PROPERTIES ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()

    # the Math functions a kernel can use compile for every GPU, and one it cannot is refused by name. The files
    # declare Math as the default library does, so that they need none (CI's test runs may have none)
    add_test(NAME test-gpu-compile-math
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/math.ts" -o -)
    set_tests_properties(test-gpu-compile-math PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                                                          FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                          TIMEOUT 120)
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        set_tests_properties(test-gpu-compile-math PROPERTIES ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    # Math.random in a kernel: the launch's seed slot (kind -3) after the arguments, for a launch and a gpuReduce of
    # a kernel of no arguments; gpuSeed; Intel's SPIR-V valid; through a function that calls itself refused
    add_test(NAME test-gpu-compile-math-random
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/math_random.ts" -o -)
    set_tests_properties(test-gpu-compile-math-random PROPERTIES
                         PASS_REGULAR_EXPRESSION "@\\.gpu\\.kinds = private constant \\[3 x i32\\] \\[i32 65544, i32 4194312, i32 -3\\].*@\\.gpu\\.kinds\\.[0-9]+ = private constant \\[3 x i32\\] \\[i32 131076, i32 0, i32 -3\\].*call void @__tslang_gpu_seed\\(i64 42\\)"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_random_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_random_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_random_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/math_random")
        set_tests_properties(test-gpu-compile-math-random PROPERTIES FIXTURES_SETUP gpu-intel-math-random)
        add_test(NAME test-gpu-spirv-val-math-random
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/math_random.intel")
        set_tests_properties(test-gpu-spirv-val-math-random PROPERTIES FIXTURES_REQUIRED gpu-intel-math-random TIMEOUT 60)
    endif()
    if (gpu_random_environment)
        set_tests_properties(test-gpu-compile-math-random PROPERTIES ENVIRONMENT "${gpu_random_environment}")
    endif()
    # the program's variables a kernel reads: each launch's values after the arguments, by name, before the seed;
    # Intel's SPIR-V valid; a write and a read through a function that calls itself refused
    add_test(NAME test-gpu-compile-variables
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/variables.ts" -o -)
    set_tests_properties(test-gpu-compile-variables PROPERTIES
                         PASS_REGULAR_EXPRESSION "@\\.gpu\\.kinds = private constant \\[7 x i32\\] \\[i32 4194312, i32 -2, i32 0, i32 0, i32 0, i32 -1, i32 -3\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_variables_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_variables_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_variables_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/variables")
        set_tests_properties(test-gpu-compile-variables PROPERTIES FIXTURES_SETUP gpu-intel-variables)
        add_test(NAME test-gpu-spirv-val-variables
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/variables.intel")
        set_tests_properties(test-gpu-spirv-val-variables PROPERTIES FIXTURES_REQUIRED gpu-intel-variables TIMEOUT 60)
    endif()
    if (gpu_variables_environment)
        set_tests_properties(test-gpu-compile-variables PROPERTIES ENVIRONMENT "${gpu_variables_environment}")
    endif()
    add_test(NAME test-gpu-error-variables-write
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/variables_write.ts" -o -)
    set_tests_properties(test-gpu-error-variables-write PROPERTIES
                         PASS_REGULAR_EXPRESSION "a kernel writes the program's variable 'total', which the GPU does not share"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    # the program's variable read through a function that calls itself: its copies inlined (unrollKernelRecursion)
    add_test(NAME test-gpu-compile-variables-recursive
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/variables_recursive.ts" -o -)
    set_tests_properties(test-gpu-compile-variables-recursive PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}" TIMEOUT 120)

    # gpuScan and gpuSort: their kernels for numbers, floats and ints; Math.min/max/hypot of five and of a spread in a
    # kernel; Intel's SPIR-V valid; strings refused
    add_test(NAME test-gpu-compile-scan-sort
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/scan_sort.ts" -o -)
    set_tests_properties(test-gpu-compile-scan-sort PROPERTIES
                         PASS_REGULAR_EXPRESSION "c\"__gpu__gpu_scan_blocks_number\\\\00\".*c\"__gpu__gpu_sort_step_number\\\\00\".*c\"__gpu__gpu_scan_blocks_float\\\\00\".*c\"__gpu__gpu_sort_step_float\\\\00\".*c\"__gpu__gpu_scan_blocks_s32\\\\00\".*c\"__gpu__gpu_sort_step_s32\\\\00\""
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_scan_sort_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_scan_sort_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_scan_sort_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/scan_sort")
        set_tests_properties(test-gpu-compile-scan-sort PROPERTIES FIXTURES_SETUP gpu-intel-scan-sort)
        add_test(NAME test-gpu-spirv-val-scan-sort
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/scan_sort.intel")
        set_tests_properties(test-gpu-spirv-val-scan-sort PROPERTIES FIXTURES_REQUIRED gpu-intel-scan-sort TIMEOUT 60)
    endif()
    if (gpu_scan_sort_environment)
        set_tests_properties(test-gpu-compile-scan-sort PROPERTIES ENVIRONMENT "${gpu_scan_sort_environment}")
    endif()
    add_test(NAME test-gpu-error-scan-sort-strings
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/scan_sort_strings.ts" -o -)
    set_tests_properties(test-gpu-error-scan-sort-strings PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuSort\\(a\\) takes an array of numbers, floats or 32-bit integers"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # arrow functions as kernels: their captures, a grid's, gpuReduce's and gpuMin's; Intel's SPIR-V valid; writes to a
    # capture, local functions and untyped arguments refused
    add_test(NAME test-gpu-compile-arrows
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/arrows.ts" -o -)
    set_tests_properties(test-gpu-compile-arrows PROPERTIES
                         PASS_REGULAR_EXPRESSION "c\"__gpu__gpu_arrow_[0-9_]+_2d\\\\00\".*c\"__gpu_reduce__gpu_arrow_[0-9_]+\\\\00\".*c\"__gpu_reduce_min__gpu_arrow_[0-9_]+\\\\00\""
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_arrows_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_arrows_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_arrows_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/arrows")
        set_tests_properties(test-gpu-compile-arrows PROPERTIES FIXTURES_SETUP gpu-intel-arrows)
        add_test(NAME test-gpu-spirv-val-arrows
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/arrows.intel")
        set_tests_properties(test-gpu-spirv-val-arrows PROPERTIES FIXTURES_REQUIRED gpu-intel-arrows TIMEOUT 60)
    endif()
    if (gpu_arrows_environment)
        set_tests_properties(test-gpu-compile-arrows PROPERTIES ENVIRONMENT "${gpu_arrows_environment}")
    endif()
    add_test(NAME test-gpu-error-arrows-write
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/arrows_write.ts" -o -)
    set_tests_properties(test-gpu-error-arrows-write PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuLaunch's kernel writes 'total', a variable of the function it is written in"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-arrows-function
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/arrows_function.ts" -o -)
    set_tests_properties(test-gpu-error-arrows-function PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuLaunch's kernel calls 'twice', a function of the function it is written in"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-arrows-untyped
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/arrows_untyped.ts" -o -)
    set_tests_properties(test-gpu-error-arrows-untyped PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuLaunch's kernel takes 'b' with no type"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # objects a kernel makes: on its threads' stacks; Intel's SPIR-V valid; one stored where the thread does not keep
    # it, a loop's chain of them, and ones made in a function that calls itself refused
    add_test(NAME test-gpu-compile-objects
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/objects.ts" -o -)
    set_tests_properties(test-gpu-compile-objects PROPERTIES
                         PASS_REGULAR_EXPRESSION "c\"__gpu_k\\\\00\""
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_objects_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_objects_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_objects_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/objects")
        set_tests_properties(test-gpu-compile-objects PROPERTIES FIXTURES_SETUP gpu-intel-objects)
        add_test(NAME test-gpu-spirv-val-objects
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/objects.intel")
        set_tests_properties(test-gpu-spirv-val-objects PROPERTIES FIXTURES_REQUIRED gpu-intel-objects TIMEOUT 60)
    endif()
    if (gpu_objects_environment)
        set_tests_properties(test-gpu-compile-objects PROPERTIES ENVIRONMENT "${gpu_objects_environment}")
    endif()
    add_test(NAME test-gpu-compile-small-gaps
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/small_gaps.ts" -o -)
    set_tests_properties(test-gpu-compile-small-gaps PROPERTIES
                         PASS_REGULAR_EXPRESSION "c\"__gpu_k\\\\00\""
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_small_gaps_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_small_gaps_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_small_gaps_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/small_gaps")
        set_tests_properties(test-gpu-compile-small-gaps PROPERTIES FIXTURES_SETUP gpu-intel-small-gaps)
        add_test(NAME test-gpu-spirv-val-small-gaps
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/small_gaps.intel")
        set_tests_properties(test-gpu-spirv-val-small-gaps PROPERTIES FIXTURES_REQUIRED gpu-intel-small-gaps TIMEOUT 60)
    endif()
    if (gpu_small_gaps_environment)
        set_tests_properties(test-gpu-compile-small-gaps PROPERTIES ENVIRONMENT "${gpu_small_gaps_environment}")
    endif()
    add_test(NAME test-gpu-compile-callbacks
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/callbacks.ts" -o -)
    set_tests_properties(test-gpu-compile-callbacks PROPERTIES
                         PASS_REGULAR_EXPRESSION "c\"__gpu__gpu_arrow_[0-9_]+\\\\00\""
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_callbacks_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_callbacks_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_callbacks_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/callbacks")
        set_tests_properties(test-gpu-compile-callbacks PROPERTIES FIXTURES_SETUP gpu-intel-callbacks)
        add_test(NAME test-gpu-spirv-val-callbacks
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/callbacks.intel")
        set_tests_properties(test-gpu-spirv-val-callbacks PROPERTIES FIXTURES_REQUIRED gpu-intel-callbacks TIMEOUT 60)
    endif()
    if (gpu_callbacks_environment)
        set_tests_properties(test-gpu-compile-callbacks PROPERTIES ENVIRONMENT "${gpu_callbacks_environment}")
    endif()
    add_test(NAME test-gpu-compile-write-only
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/write_only.ts" -o -)
    set_tests_properties(test-gpu-compile-write-only PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\[i32 65544, i32 4194312\\].*\\[i32 131080, i32 0, i32 65544, i32 37748744\\].*\\[i32 0, i32 0, i32 0, i32 62914568\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    add_test(NAME test-gpu-compile-write-only-not
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/write_only_not.ts" -o -)
    set_tests_properties(test-gpu-compile-write-only-not PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\[i32 65544, i32 8\\].*\\[4 x i32\\] \\[i32 0, i32 0, i32 0, i32 8\\].*\\[3 x i32\\] \\[i32 0, i32 0, i32 8\\]"
                         FAIL_REGULAR_EXPRESSION "4194312|37748744|62914568|${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    # launches with nothing between them that reads or writes the program's memory keep their arrays on the GPU
    # (a loop of them, and ones one after another); a read, write, call or print between them ends the row
    add_test(NAME test-gpu-compile-rows
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/rows.ts" -o -)
    set_tests_properties(test-gpu-compile-rows PROPERTIES
                         PASS_REGULAR_EXPRESSION "define void @swapping.*call void @__tslang_gpu_launches_begin\\(ptr @GC_malloc_uncollectable, ptr @GC_free\\).*call void @__tslang_gpu_run.*call void @__tslang_gpu_launches_end\\(\\).*define void @inRow.*call void @__tslang_gpu_launches_begin.*call void @__tslang_gpu_run.*call void @__tslang_gpu_run.*call void @__tslang_gpu_run.*call void @__tslang_gpu_launches_end\\(\\).*define double @thenRead.*call void @__tslang_gpu_launches_begin.*call void @__tslang_gpu_run.*call void @__tslang_gpu_launches_end\\(\\)"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    add_test(NAME test-gpu-compile-rows-not
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/rows_not.ts" -o -)
    set_tests_properties(test-gpu-compile-rows-not PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "call void @__tslang_gpu_launches_begin|${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    # a chain of gpuMap and gpuFilter written as one expression: its maps one kernel, or with a filter the
    # filter's two (the maps before it in the first, those after it in the second), and no arrays between
    add_test(NAME test-gpu-compile-fused
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/fused.ts" -o -)
    set_tests_properties(test-gpu-compile-fused PROPERTIES
                         PASS_REGULAR_EXPRESSION "define void @[A-Za-z0-9_.]*gpu_arrow_.*call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "define void @[A-Za-z0-9_.]*gpu_arrow_.*define void @[A-Za-z0-9_.]*gpu_arrow_|${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}"
                         TIMEOUT 120)
    add_test(NAME test-gpu-compile-fused-filter
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/fused_filter.ts" -o -)
    set_tests_properties(test-gpu-compile-fused-filter PROPERTIES
                         PASS_REGULAR_EXPRESSION "define void @[A-Za-z0-9_.]*gpu_arrow_.*define void @[A-Za-z0-9_.]*gpu_arrow_.*call void @[A-Za-z0-9_.]*gpu_scan_s32"
                         FAIL_REGULAR_EXPRESSION "define void @[A-Za-z0-9_.]*gpu_arrow_.*define void @[A-Za-z0-9_.]*gpu_arrow_.*define void @[A-Za-z0-9_.]*gpu_arrow_|${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}"
                         TIMEOUT 120)
    # gpuFilter inside gpuBatch: its arrays come back from the batch before the CPU sizes the result
    add_test(NAME test-gpu-compile-batch-filter
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/batch_filter.ts" -o -)
    set_tests_properties(test-gpu-compile-batch-filter PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_batch_begin.*call void @__tslang_gpu_array_back\\(.*call void @__tslang_gpu_array_back\\("
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}"
                         TIMEOUT 120)
    # a function a kernel calls makes an array of a constant length; one that makes a string is refused, saying why
    add_test(NAME test-gpu-compile-helper-array
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/helper_array.ts" -o -)
    set_tests_properties(test-gpu-compile-helper-array PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}" TIMEOUT 120)
    add_test(NAME test-gpu-compile-helper-array-arrow
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/helper_array_arrow.ts" -o -)
    set_tests_properties(test-gpu-compile-helper-array-arrow PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}" TIMEOUT 120)
    add_test(NAME test-gpu-error-calls-heap
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/calls_heap.ts" -o -)
    set_tests_properties(test-gpu-error-calls-heap PROPERTIES
                         PASS_REGULAR_EXPRESSION "a kernel calls 'GC_malloc[a-z_]*' \\(from 'k'\\), which does not run on the GPU; it makes something on the CPU's heap"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-callbacks-filter
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/callbacks_filter.ts" -o -)
    set_tests_properties(test-gpu-error-callbacks-filter PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuFilter's function says which elements to keep: it returns a boolean"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-callbacks-fold
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/callbacks_fold.ts" -o -)
    set_tests_properties(test-gpu-error-callbacks-fold PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuFold's kernel returns a number, an integer, a float, a boolean"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-callbacks-sort-keys
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/callbacks_sort_keys.ts" -o -)
    set_tests_properties(test-gpu-error-callbacks-sort-keys PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuSort\\(keys, values\\) sorts keys of numbers, floats or integers by their order"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    # gpuMap and gpuFold to class objects (#1448): made on the CPU, their fields copied by the kernels (run by hand:
    # gpu_class_results.ts); the classes
    # whose objects cannot be made so refused
    add_test(NAME test-gpu-compile-callbacks-classes
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/callbacks_classes.ts" -o -)
    set_tests_properties(test-gpu-compile-callbacks-classes PROPERTIES
                         PASS_REGULAR_EXPRESSION "c\"__gpu__gpu_arrow_[0-9_]+\\\\00\""
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        set_tests_properties(test-gpu-compile-callbacks-classes PROPERTIES ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    set(gpu_class_result_errors abstract subclass field)
    set(gpu_class_result_patterns
        "gpuMap's function returns an object of the abstract class 'Shape'"
        "gpuMap's function returns an object of 'P', which 'Q' extends"
        "gpuFold's kernel returns an object of 'Named', whose field 'name' is not a number")
    foreach(gpu_class_result_error gpu_class_result_pattern IN ZIP_LISTS gpu_class_result_errors gpu_class_result_patterns)
        add_test(NAME test-gpu-error-callbacks-class-${gpu_class_result_error}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib
                         "${gpu_compile_dir}/callbacks_class_${gpu_class_result_error}.ts" -o -)
        set_tests_properties(test-gpu-error-callbacks-class-${gpu_class_result_error} PROPERTIES
                             PASS_REGULAR_EXPRESSION "${gpu_class_result_pattern}"
                             FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    endforeach()
    add_test(NAME test-gpu-error-typed-array
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/small_gaps_typed_array.ts" -o -)
    set_tests_properties(test-gpu-error-typed-array PROPERTIES
                         PASS_REGULAR_EXPRESSION "a kernel cannot make a typed array"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-array-length
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/small_gaps_array_length.ts" -o -)
    set_tests_properties(test-gpu-error-array-length PROPERTIES
                         PASS_REGULAR_EXPRESSION "a kernel makes an array of a constant length"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-objects-escape
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/objects_escape.ts" -o -)
    set_tests_properties(test-gpu-error-objects-escape PROPERTIES
                         PASS_REGULAR_EXPRESSION "the kernel 'k' stores an object it made where the thread does not keep it"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-objects-escape-holder
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/objects_escape_holder.ts" -o -)
    set_tests_properties(test-gpu-error-objects-escape-holder PROPERTIES
                         PASS_REGULAR_EXPRESSION "the kernel 'k' stores an object it made where the thread does not keep it"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-objects-chain
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/objects_chain.ts" -o -)
    set_tests_properties(test-gpu-error-objects-chain PROPERTIES
                         PASS_REGULAR_EXPRESSION "the kernel 'k' keeps objects it made in a loop, one holding another"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    # objects made, and Math.random called, in a function that calls itself: its copies inlined, 16 calls deep
    # (unrollKernelRecursion); one that calls itself twice at each depth is too many copies
    add_test(NAME test-gpu-compile-objects-recursive
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/objects_recursive.ts" -o -)
    set_tests_properties(test-gpu-compile-objects-recursive PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}" TIMEOUT 120)
    add_test(NAME test-gpu-compile-math-random-recursive
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/math_random_recursive.ts" -o -)
    set_tests_properties(test-gpu-compile-math-random-recursive PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}" TIMEOUT 120)
    # functions of numbers that call themselves, made loops over stacks of their own on every GPU
    add_test(NAME test-gpu-compile-recursive-stack
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/recursive_stack.ts" -o -)
    set_tests_properties(test-gpu-compile-recursive-stack PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|${gpu_not_compiled}|not valid" TIMEOUT 120)
    add_test(NAME test-gpu-error-recursive-budget
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/recursive_budget.ts" -o -)
    set_tests_properties(test-gpu-error-recursive-budget PROPERTIES
                         PASS_REGULAR_EXPRESSION "the kernel 'k' calls a function that calls itself .*, whose copies, inlined up to 16 calls deep, are more than 200000 instructions"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # the GPU's Math library (tslang/gpumath): every function of it, linked into a kernel, compiles for every GPU;
    # and Intel's SPIR-V of it is valid
    add_test(NAME test-gpu-compile-math-library
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/math_library.ts" -o -)
    set_tests_properties(test-gpu-compile-math-library PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                                                                  FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                                                                  TIMEOUT 300)
    set(gpu_math_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_math_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_math_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/math_library")
        set_tests_properties(test-gpu-compile-math-library PROPERTIES FIXTURES_SETUP gpu-intel-math)
        add_test(NAME test-gpu-spirv-val-math-library
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/math_library.intel")
        set_tests_properties(test-gpu-spirv-val-math-library PROPERTIES FIXTURES_REQUIRED gpu-intel-math TIMEOUT 60)
    endif()
    if (gpu_math_environment)
        set_tests_properties(test-gpu-compile-math-library PROPERTIES ENVIRONMENT "${gpu_math_environment}")
    endif()

    # gpuBatch brackets its function with the runtime's begin, given the collector's allocator (the table of the
    # arrays the GPU holds is the collector's to scan), and end: two ends, the way out and the unwind edge
    add_test(NAME test-gpu-compile-batch
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/batch.ts" -o -)
    set_tests_properties(test-gpu-compile-batch PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_batch_begin\\(ptr @GC_malloc_uncollectable, ptr @GC_free\\).*void @__tslang_gpu_batch_end\\(\\).*void @__tslang_gpu_batch_end\\(\\)"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        set_tests_properties(test-gpu-compile-batch PROPERTIES ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()

    # Atomics on arrays compile for every GPU (on Intel's, a float add is a cmpxchg loop); an array written by
    # them goes back to the CPU (not 0x10000), the one only read does not
    add_test(NAME test-gpu-compile-atomics
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/atomics.ts" -o -)
    set_tests_properties(test-gpu-compile-atomics PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.gpu\\.kinds = private constant \\[4 x i32\\] \\[i32 65544, i32 4, i32 4, i32 4\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    set(gpu_atomics_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_atomics_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        # and Intel's is valid SPIR-V, 32-bit atomics needing no extension
        list(APPEND gpu_atomics_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/atomics")
        set_tests_properties(test-gpu-compile-atomics PROPERTIES FIXTURES_SETUP gpu-intel-atomics)
        add_test(NAME test-gpu-spirv-val-atomics
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/atomics.intel")
        set_tests_properties(test-gpu-spirv-val-atomics PROPERTIES FIXTURES_REQUIRED gpu-intel-atomics TIMEOUT 60)
    endif()
    if (gpu_atomics_environment)
        set_tests_properties(test-gpu-compile-atomics PROPERTIES ENVIRONMENT "${gpu_atomics_environment}")
    endif()

    add_test(NAME test-gpu-error-atomics-float-and
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/atomics_float_and.ts" -o -)
    set_tests_properties(test-gpu-error-atomics-float-and PROPERTIES
                         PASS_REGULAR_EXPRESSION "Atomics\\.and takes an array of integers, not of 'number'"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # gpuReduce: its own entry, the sums first (never kept by gpuBatch: 0x20000), then n, then the kernel's arrays
    add_test(NAME test-gpu-compile-reduce
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/reduce.ts" -o -)
    set_tests_properties(test-gpu-compile-reduce PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.gpu\\.kinds = private constant \\[3 x i32\\] \\[i32 131076, i32 0, i32 65540\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    set(gpu_reduce_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_reduce_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_reduce_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/reduce")
        set_tests_properties(test-gpu-compile-reduce PROPERTIES FIXTURES_SETUP gpu-intel-reduce)
        add_test(NAME test-gpu-spirv-val-reduce
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/reduce.intel")
        set_tests_properties(test-gpu-spirv-val-reduce PROPERTIES FIXTURES_REQUIRED gpu-intel-reduce TIMEOUT 60)
    endif()
    if (gpu_reduce_environment)
        set_tests_properties(test-gpu-compile-reduce PROPERTIES ENVIRONMENT "${gpu_reduce_environment}")
    endif()

    add_test(NAME test-gpu-error-reduce-void
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/reduce_void.ts" -o -)
    set_tests_properties(test-gpu-error-reduce-void PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuReduce adds up what its kernel returns: 'k' has to return a number"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # gpuMin and gpuMax: an entry each, for a number, a float and an int; Intel's SPIR-V valid; bytes refused
    add_test(NAME test-gpu-compile-extremes
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/extremes.ts" -o -)
    set_tests_properties(test-gpu-compile-extremes PROPERTIES
                         PASS_REGULAR_EXPRESSION "c\"__gpu_reduce_min_k\\\\00\".*c\"__gpu_reduce_max_k\\\\00\".*c\"__gpu_reduce_min_f\\\\00\".*c\"__gpu_reduce_max_n\\\\00\""
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    set(gpu_extremes_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_extremes_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_extremes_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/extremes")
        set_tests_properties(test-gpu-compile-extremes PROPERTIES FIXTURES_SETUP gpu-intel-extremes)
        add_test(NAME test-gpu-spirv-val-extremes
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/extremes.intel")
        set_tests_properties(test-gpu-spirv-val-extremes PROPERTIES FIXTURES_REQUIRED gpu-intel-extremes TIMEOUT 60)
    endif()
    if (gpu_extremes_environment)
        set_tests_properties(test-gpu-compile-extremes PROPERTIES ENVIRONMENT "${gpu_extremes_environment}")
    endif()
    add_test(NAME test-gpu-error-extremes-u8
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/extremes_u8.ts" -o -)
    set_tests_properties(test-gpu-error-extremes-u8 PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuMin takes 32- and 64-bit numbers: 'k' returns an integer of 8 bits"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    add_test(NAME test-gpu-error-reduce-u8
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/reduce_u8.ts" -o -)
    set_tests_properties(test-gpu-error-reduce-u8 PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuReduce adds up 32- and 64-bit numbers: 'k' returns an integer of 8 bits"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # shared memory and barriers compile for every GPU; Intel's SPIR-V of them is valid
    add_test(NAME test-gpu-compile-shared
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/shared.ts" -o -)
    set_tests_properties(test-gpu-compile-shared PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                                                            FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                                                            TIMEOUT 120)
    set(gpu_shared_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_shared_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_shared_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/shared")
        set_tests_properties(test-gpu-compile-shared PROPERTIES FIXTURES_SETUP gpu-intel-shared)
        add_test(NAME test-gpu-spirv-val-shared
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/shared.intel")
        set_tests_properties(test-gpu-spirv-val-shared PROPERTIES FIXTURES_REQUIRED gpu-intel-shared TIMEOUT 60)
    endif()
    if (gpu_shared_environment)
        set_tests_properties(test-gpu-compile-shared PROPERTIES ENVIRONMENT "${gpu_shared_environment}")
    endif()

    # grids compile for every GPU; Intel's SPIR-V of them is valid
    add_test(NAME test-gpu-compile-grid
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/grid.ts" -o -)
    set_tests_properties(test-gpu-compile-grid PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                                                          FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                                                          TIMEOUT 120)
    set(gpu_grid_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_grid_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_grid_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/grid")
        set_tests_properties(test-gpu-compile-grid PROPERTIES FIXTURES_SETUP gpu-intel-grid)
        add_test(NAME test-gpu-spirv-val-grid
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/grid.intel")
        set_tests_properties(test-gpu-spirv-val-grid PROPERTIES FIXTURES_REQUIRED gpu-intel-grid TIMEOUT 60)
    endif()
    if (gpu_grid_environment)
        set_tests_properties(test-gpu-compile-grid PROPERTIES ENVIRONMENT "${gpu_grid_environment}")
    endif()

    # Math.min/max/hypot of two or three numbers in a kernel compile for every GPU; Intel's SPIR-V is valid
    add_test(NAME test-gpu-compile-min-max
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/min_max.ts" -o -)
    set_tests_properties(test-gpu-compile-min-max PROPERTIES PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                                                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                                                             TIMEOUT 120)
    set(gpu_min_max_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_min_max_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_min_max_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/min_max")
        set_tests_properties(test-gpu-compile-min-max PROPERTIES FIXTURES_SETUP gpu-intel-min-max)
        add_test(NAME test-gpu-spirv-val-min-max
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/min_max.intel")
        set_tests_properties(test-gpu-spirv-val-min-max PROPERTIES FIXTURES_REQUIRED gpu-intel-min-max TIMEOUT 60)
    endif()
    if (gpu_min_max_environment)
        set_tests_properties(test-gpu-compile-min-max PROPERTIES ENVIRONMENT "${gpu_min_max_environment}")
    endif()

    add_test(NAME test-gpu-error-grid-extents
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/grid_extents.ts" -o -)
    set_tests_properties(test-gpu-error-grid-extents PROPERTIES
                         PASS_REGULAR_EXPRESSION "a grid has 2 or 3 extents"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-grid-index
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/grid_index.ts" -o -)
    set_tests_properties(test-gpu-error-grid-index PROPERTIES
                         PASS_REGULAR_EXPRESSION "a @kernel launched on a grid of 2 takes its x and y \\(ints\\) first"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # GpuArray: made, given to every kind of launch, read, written and freed, each a call of the runtime's; Intel's
    # SPIR-V of the kernels is valid; and its errors
    add_test(NAME test-gpu-compile-array
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/array.ts" -o -)
    set_tests_properties(test-gpu-compile-array PROPERTIES
                         PASS_REGULAR_EXPRESSION "call ptr @__tslang_gpu_array_new\\(ptr @\\.gpu\\.images[^\n]*@\\.gpu\\.collector\\).*call i64 @__tslang_gpu_array_length.*call void @__tslang_gpu_array_free"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|@\"__tslang_gpu_array_"
                         TIMEOUT 120)
    set(gpu_array_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_array_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_array_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/array")
        set_tests_properties(test-gpu-compile-array PROPERTIES FIXTURES_SETUP gpu-intel-array)
        add_test(NAME test-gpu-spirv-val-array
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/array.intel")
        set_tests_properties(test-gpu-spirv-val-array PROPERTIES FIXTURES_REQUIRED gpu-intel-array TIMEOUT 60)
    endif()
    if (gpu_array_environment)
        set_tests_properties(test-gpu-compile-array PROPERTIES ENVIRONMENT "${gpu_array_environment}")
    endif()
    # an optional one as a condition (#1658)
    add_test(NAME test-gpu-compile-array-condition
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/array_condition.ts" -o -)
    set_tests_properties(test-gpu-compile-array-condition PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_array_free"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR" TIMEOUT 120)
    # gpuWrite of a part: the runtime's call with the element's size, the rest of the array when no count is given
    foreach(gpu_array_mm gc rc own)
        add_test(NAME test-gpu-compile-array-write-part-${gpu_array_mm}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=${gpu_array_mm} "${gpu_compile_dir}/array_write_part.ts" -o -)
        set_tests_properties(test-gpu-compile-array-write-part-${gpu_array_mm} PROPERTIES
                             PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_array_write_part\\(ptr [^\n]*, i32 8, i64 [^\n]*, i64 0, i64 9223372036854775807\\).*call void @__tslang_gpu_array_write_part\\(ptr [^\n]*, i32 8, i64 8, i64 2, i64 9223372036854775807\\).*call void @__tslang_gpu_array_write_part\\(ptr [^\n]*, i64 4\\)"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|@\"__tslang_gpu_array_" TIMEOUT 120)
    endforeach()
    # A GpuArray made in a file that launches no kernel (#2535: the kernel is in an imported file, or there is none):
    # no table of kernels is given, and the runtime takes the GPU the program's kernels run on
    foreach(gpu_array_no_table array_no_launch array_imported)
        add_test(NAME test-gpu-compile-${gpu_array_no_table}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/${gpu_array_no_table}.ts" -o -)
        set_tests_properties(test-gpu-compile-${gpu_array_no_table} PROPERTIES
                             PASS_REGULAR_EXPRESSION "@__tslang_gpu_array_new\\(ptr null, i32 0, "
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|@\"__tslang_gpu_array_" TIMEOUT 120)
    endforeach()
    foreach(gpu_array_error
            "array_write_place|'from' is a number, not a "
            "array_write_count|gpuWrite\\(gpuArray, array\\[, at\\[, from\\[, count\\]\\]\\]\\) takes a GpuArray"
            "array_index|access expression is not applicable to GpuArray<number>"
            "array_element|'k' takes 'number\\[\\]' where a 'GpuArray<f32>' is given"
            "array_cpu_call|a 'GpuArray<number>' lives on the GPU and can't be given for 'number\\[\\]'"
            "array_in_kernel|gpuArray is for the CPU's code")
        string(FIND "${gpu_array_error}" "|" gpu_array_sep)
        string(SUBSTRING "${gpu_array_error}" 0 ${gpu_array_sep} gpu_array_name)
        math(EXPR gpu_array_sep "${gpu_array_sep} + 1")
        string(SUBSTRING "${gpu_array_error}" ${gpu_array_sep} -1 gpu_array_message)
        string(REPLACE "_" "-" gpu_array_test "${gpu_array_name}")
        add_test(NAME test-gpu-error-${gpu_array_test}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/${gpu_array_name}.ts" -o -)
        set_tests_properties(test-gpu-error-${gpu_array_test} PROPERTIES
                             PASS_REGULAR_EXPRESSION "${gpu_array_message}"
                             FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    endforeach()

    # a kernel's own block (@kernel({ block: ... })): a launch passes it to the runtime; Intel's SPIR-V of a tiled
    # kernel is valid; and its errors
    add_test(NAME test-gpu-compile-blocks
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/blocks.ts" -o -)
    set_tests_properties(test-gpu-compile-blocks PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run\\([^\n]*ptr %\\.gpu\\.shape\\).*call void @__tslang_gpu_run\\([^\n]*ptr %\\.gpu\\.shape.*call void @__tslang_gpu_run\\([^\n]*ptr %\\.gpu\\.shape"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_blocks_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_blocks_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_blocks_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/blocks")
        set_tests_properties(test-gpu-compile-blocks PROPERTIES FIXTURES_SETUP gpu-intel-blocks)
        add_test(NAME test-gpu-spirv-val-blocks
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/blocks.intel")
        set_tests_properties(test-gpu-spirv-val-blocks PROPERTIES FIXTURES_REQUIRED gpu-intel-blocks TIMEOUT 60)
    endif()
    if (gpu_blocks_environment)
        set_tests_properties(test-gpu-compile-blocks PROPERTIES ENVIRONMENT "${gpu_blocks_environment}")
    endif()
    foreach(gpu_block_error
            "block_rank|'k' has a block of 2 dimensions \\(\\[16,16\\]\\), which tiles a grid of 2"
            "block_reduce|gpuReduce runs 'k' in blocks of its own"
            "block_size|'k' has a block that is not one"
            "block_dimension|gpuThreadIndex\\(d\\) takes the block's dimension, a constant")
        string(FIND "${gpu_block_error}" "|" gpu_block_sep)
        string(SUBSTRING "${gpu_block_error}" 0 ${gpu_block_sep} gpu_block_name)
        math(EXPR gpu_block_sep "${gpu_block_sep} + 1")
        string(SUBSTRING "${gpu_block_error}" ${gpu_block_sep} -1 gpu_block_message)
        string(REPLACE "_" "-" gpu_block_test "${gpu_block_name}")
        add_test(NAME test-gpu-error-${gpu_block_test}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/${gpu_block_name}.ts" -o -)
        set_tests_properties(test-gpu-error-${gpu_block_test} PROPERTIES
                             PASS_REGULAR_EXPRESSION "${gpu_block_message}"
                             FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    endforeach()

    # a warp's builtins, for every GPU this tslang has a backend for: NVIDIA's shuffles and votes, Intel's SPIR-V
    # (SPV_INTEL_subgroups) valid, AMD's linked when an ld.lld is there
    set(gpu_warp_pass "call void @__tslang_gpu_run")
    if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
        set(gpu_warp_pass "shfl\\.sync\\.idx\\.b32.*vote\\.sync\\.ballot\\.b32")
    endif()
    add_test(NAME test-gpu-compile-warp
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/warp.ts" -o -)
    set_tests_properties(test-gpu-compile-warp PROPERTIES
                         PASS_REGULAR_EXPRESSION "${gpu_warp_pass}"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_warp_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_warp_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_warp_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/warp")
        set_tests_properties(test-gpu-compile-warp PROPERTIES FIXTURES_SETUP gpu-intel-warp)
        add_test(NAME test-gpu-spirv-val-warp
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/warp.intel")
        set_tests_properties(test-gpu-spirv-val-warp PROPERTIES FIXTURES_REQUIRED gpu-intel-warp TIMEOUT 60)
    endif()
    if (gpu_warp_environment)
        set_tests_properties(test-gpu-compile-warp PROPERTIES ENVIRONMENT "${gpu_warp_environment}")
    endif()
    foreach(gpu_warp_error
            "warp_block|'k' uses gpuShuffleDown\\(\\), so its block is of whole warps, a multiple of 32 threads: not 100"
            "warp_reduce|gpuReduce cannot add up 'k': it waits at gpuBarrier or uses a warp's builtins"
            "warp_cpu_call|'main' calls 'k' on the CPU, which uses gpuBallot\\(\\)"
            "warp_value|gpuShuffle's value is a number of 4 or 8 bytes")
        string(FIND "${gpu_warp_error}" "|" gpu_warp_sep)
        string(SUBSTRING "${gpu_warp_error}" 0 ${gpu_warp_sep} gpu_warp_name)
        math(EXPR gpu_warp_sep "${gpu_warp_sep} + 1")
        string(SUBSTRING "${gpu_warp_error}" ${gpu_warp_sep} -1 gpu_warp_message)
        string(REPLACE "_" "-" gpu_warp_test "${gpu_warp_name}")
        add_test(NAME test-gpu-error-${gpu_warp_test}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/${gpu_warp_name}.ts" -o -)
        set_tests_properties(test-gpu-error-${gpu_warp_test} PROPERTIES
                             PASS_REGULAR_EXPRESSION "${gpu_warp_message}"
                             FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    endforeach()
    # AMD's GPUs before gfx10 have wavefronts of 64, more lanes than gpuBallot's int has bits
    if ("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
        add_test(NAME test-gpu-error-warp-ballot-wave64
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=gfx906 "${gpu_compile_dir}/warp.ts" -o -)
        set_tests_properties(test-gpu-error-warp-ballot-wave64 PROPERTIES
                             PASS_REGULAR_EXPRESSION "gpuBallot\\(\\) is a mask of 32 lanes, and gfx906's wavefronts have 64"
                             FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    endif()

    # Uint8ClampedArray (1 | 0x80000, its writes clamped) and Float16Array (2 | 0x80000, an f16[]) as kernel
    # arguments, for every GPU; Intel's SPIR-V valid; Atomics on a Uint8ClampedArray is an error
    add_test(NAME test-gpu-compile-clamped-half
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/clamped_half.ts" -o -)
    set_tests_properties(test-gpu-compile-clamped-half PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\[2 x i32\\] \\[i32 524289, i32 -1\\].*\\[1 x i32\\] \\[i32 524290\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_clamped_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_clamped_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_clamped_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/clamped_half")
        set_tests_properties(test-gpu-compile-clamped-half PROPERTIES FIXTURES_SETUP gpu-intel-clamped-half)
        add_test(NAME test-gpu-spirv-val-clamped-half
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/clamped_half.intel")
        set_tests_properties(test-gpu-spirv-val-clamped-half PROPERTIES FIXTURES_REQUIRED gpu-intel-clamped-half TIMEOUT 60)
    endif()
    if (gpu_clamped_environment)
        set_tests_properties(test-gpu-compile-clamped-half PROPERTIES ENVIRONMENT "${gpu_clamped_environment}")
    endif()
    add_test(NAME test-gpu-error-clamped-atomics
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/clamped_atomics.ts" -o -)
    set_tests_properties(test-gpu-error-clamped-atomics PROPERTIES
                         PASS_REGULAR_EXPRESSION "Atomics\\.add does not take a Uint8ClampedArray"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # a kernel's writes past an array's end are recorded, not trapped: every way of writing an element is guarded
    # (6 calls of the record, no trap left), and the record is the module's own for the runtime to find; for every
    # GPU, Intel's SPIR-V valid
    set(gpu_faults_pass "call void @__tslang_gpu_run")
    if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
        # (CMake's expressions have no {6})
        set(gpu_faults_call ".*call\\.uni __tslang_gpu_fault_record")
        set(gpu_faults_pass "\\.visible \\.global \\.align 8 \\.b8 __tslang_gpu_fault\\[24\\]${gpu_faults_call}${gpu_faults_call}${gpu_faults_call}${gpu_faults_call}${gpu_faults_call}${gpu_faults_call}")
    endif()
    add_test(NAME test-gpu-compile-faults
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/faults.ts" -o -)
    set_tests_properties(test-gpu-compile-faults PROPERTIES
                         PASS_REGULAR_EXPRESSION "${gpu_faults_pass}"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|trap;"
                         TIMEOUT 120)
    set(gpu_faults_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_faults_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_faults_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/faults")
        set_tests_properties(test-gpu-compile-faults PROPERTIES FIXTURES_SETUP gpu-intel-faults)
        add_test(NAME test-gpu-spirv-val-faults
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/faults.intel")
        set_tests_properties(test-gpu-spirv-val-faults PROPERTIES FIXTURES_REQUIRED gpu-intel-faults TIMEOUT 60)
    endif()
    if (gpu_faults_environment)
        set_tests_properties(test-gpu-compile-faults PROPERTIES ENVIRONMENT "${gpu_faults_environment}")
    endif()

    # arrays of tuples and object types: each element's bytes as LLVM lays them out (Mixed 32 with its padding,
    # [number, int] 16 and only read, 0x10000), for every GPU; Intel's SPIR-V valid
    add_test(NAME test-gpu-compile-structs
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/structs.ts" -o -)
    set_tests_properties(test-gpu-compile-structs PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\[2 x i32\\] \\[i32 32, i32 65552\\].*\\[1 x i32\\] \\[i32 24\\]|\\[1 x i32\\] \\[i32 24\\].*\\[2 x i32\\] \\[i32 32, i32 65552\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_structs_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_structs_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_structs_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/structs")
        set_tests_properties(test-gpu-compile-structs PROPERTIES FIXTURES_SETUP gpu-intel-structs)
        add_test(NAME test-gpu-spirv-val-structs
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/structs.intel")
        set_tests_properties(test-gpu-spirv-val-structs PROPERTIES FIXTURES_REQUIRED gpu-intel-structs TIMEOUT 60)
    endif()
    if (gpu_structs_environment)
        set_tests_properties(test-gpu-compile-structs PROPERTIES ENVIRONMENT "${gpu_structs_environment}")
    endif()
    # arrays of an object type (object-literal references stage 5): copied into arrays of their fields' tuples for
    # the launch and back after it, per launch (16 | 0x20000, 24 | 0x20000)
    add_test(NAME test-gpu-compile-object-type-kernel
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/object_type_kernel.ts" -o -)
    set_tests_properties(test-gpu-compile-object-type-kernel PROPERTIES
                         PASS_REGULAR_EXPRESSION "call ptr @\\.gpu_pack_[0-9]+.*\\[i32 131088\\].*call void @\\.gpu_unpack_[0-9]+.*call ptr @\\.gpu_pack_[0-9]+.*\\[i32 131096\\].*call void @\\.gpu_unpack_|\\[i32 13108[0-9]\\].*\\[i32 13109[0-9]\\].*call ptr @\\.gpu_pack_[0-9]+.*call void @\\.gpu_unpack_[0-9]+.*call ptr @\\.gpu_pack_[0-9]+.*call void @\\.gpu_unpack_"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_object_type_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_object_type_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_object_type_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/object_type_kernel")
        set_tests_properties(test-gpu-compile-object-type-kernel PROPERTIES FIXTURES_SETUP gpu-intel-object-type-kernel)
        add_test(NAME test-gpu-spirv-val-object-type-kernel
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/object_type_kernel.intel")
        set_tests_properties(test-gpu-spirv-val-object-type-kernel PROPERTIES FIXTURES_REQUIRED gpu-intel-object-type-kernel TIMEOUT 60)
    endif()
    if (gpu_object_type_environment)
        set_tests_properties(test-gpu-compile-object-type-kernel PROPERTIES ENVIRONMENT "${gpu_object_type_environment}")
    endif()
    add_test(NAME test-gpu-error-struct-element
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/struct_element.ts" -o -)
    set_tests_properties(test-gpu-error-struct-element PROPERTIES
                         PASS_REGULAR_EXPRESSION "a @kernel parameter is a number, or an array of numbers or of tuples and object types of numbers"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # print in a kernel: the device's record buffer, and each launch gives the runtime the host's replay first (both
    # kernels print: the barrier kernel, and the one through its helper); Intel's SPIR-V valid
    add_test(NAME test-gpu-compile-print
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/print.ts" -o -)
    set_tests_properties(test-gpu-compile-print PROPERTIES
                         PASS_REGULAR_EXPRESSION "__tslang_gpu_print\\[2097160\\].*call void @__tslang_gpu_print_to\\(ptr @__tslang_gpu_print_replay\\).*call void @__tslang_gpu_run.*call void @__tslang_gpu_print_to\\(ptr @__tslang_gpu_print_replay\\).*call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_print_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_print_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_print_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/print")
        set_tests_properties(test-gpu-compile-print PROPERTIES FIXTURES_SETUP gpu-intel-print)
        add_test(NAME test-gpu-spirv-val-print
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/print.intel")
        set_tests_properties(test-gpu-spirv-val-print PROPERTIES FIXTURES_REQUIRED gpu-intel-print TIMEOUT 60)
    endif()
    if (gpu_print_environment)
        set_tests_properties(test-gpu-compile-print PROPERTIES ENVIRONMENT "${gpu_print_environment}")
    endif()

    # class objects: an array of them (48 | 0x100000) and one (16 | 0x200000), for every GPU, neither marked only
    # read; Intel's SPIR-V valid
    add_test(NAME test-gpu-compile-classes
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/classes.ts" -o -)
    set_tests_properties(test-gpu-compile-classes PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\[3 x i32\\] \\[i32 1048624, i32 -1, i32 2097168\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_classes_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_classes_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_classes_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/classes")
        set_tests_properties(test-gpu-compile-classes PROPERTIES FIXTURES_SETUP gpu-intel-classes)
        add_test(NAME test-gpu-spirv-val-classes
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/classes.intel")
        set_tests_properties(test-gpu-spirv-val-classes PROPERTIES FIXTURES_REQUIRED gpu-intel-classes TIMEOUT 60)
    endif()
    if (gpu_classes_environment)
        set_tests_properties(test-gpu-compile-classes PROPERTIES ENVIRONMENT "${gpu_classes_environment}")
    endif()
    # a method a subclass overrides: called as the object's class has it, the runtime given the classes' vtables and
    # sizes before the launch, and the GPU's table of them; Intel's SPIR-V valid
    add_test(NAME test-gpu-compile-class-virtual
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/class_virtual.ts" -o -)
    set_tests_properties(test-gpu-compile-class-virtual PROPERTIES
                         PASS_REGULAR_EXPRESSION "@\\.gpu\\.vtables = private constant \\[2 x \\{ ptr, i64, ptr, i64 \\}\\] \\[\\{ ptr, i64, ptr, i64 \\} \\{ ptr @Shape\\.\\.vtbl, i64 16, ptr null, i64 0 \\}, \\{ ptr, i64, ptr, i64 \\} \\{ ptr @Square\\.\\.vtbl, i64 16, ptr null, i64 0 \\}\\].*__tslang_gpu_vtables\\[16\\].*call void @__tslang_gpu_vtables_to\\(ptr @\\.gpu\\.vtables, i32 2\\)"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_virtual_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_virtual_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_virtual_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/class_virtual")
        set_tests_properties(test-gpu-compile-class-virtual PROPERTIES FIXTURES_SETUP gpu-intel-class-virtual)
        add_test(NAME test-gpu-spirv-val-class-virtual
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/class_virtual.intel")
        set_tests_properties(test-gpu-spirv-val-class-virtual PROPERTIES FIXTURES_REQUIRED gpu-intel-class-virtual
                             TIMEOUT 60)
    endif()
    if (gpu_virtual_environment)
        set_tests_properties(test-gpu-compile-class-virtual PROPERTIES ENVIRONMENT "${gpu_virtual_environment}")
    endif()

    # a field that holds another object: its offset in the class's table, for the runtime to follow; Intel's SPIR-V
    # valid
    add_test(NAME test-gpu-compile-class-links
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/class_links.ts" -o -)
    set_tests_properties(test-gpu-compile-class-links PROPERTIES
                         PASS_REGULAR_EXPRESSION "@\\.gpu\\.pointers = private constant \\[1 x i32\\] \\[i32 16\\].*\\{ ptr @Node\\.\\.vtbl, i64 24, ptr @\\.gpu\\.pointers, i64 1 \\}"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_links_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_links_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_links_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/class_links")
        set_tests_properties(test-gpu-compile-class-links PROPERTIES FIXTURES_SETUP gpu-intel-class-links)
        add_test(NAME test-gpu-spirv-val-class-links
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/class_links.intel")
        set_tests_properties(test-gpu-spirv-val-class-links PROPERTIES FIXTURES_REQUIRED gpu-intel-class-links
                             TIMEOUT 60)
    endif()
    if (gpu_links_environment)
        set_tests_properties(test-gpu-compile-class-links PROPERTIES ENVIRONMENT "${gpu_links_environment}")
    endif()

    # fields that are arrays: their offsets in the class's table with their elements' sizes in the top 16 bits (8 << 16
    # | 16, 4 << 16 | 24), a base class's as the subclass's too, an array of objects 0xffff (-65528 at 8); Intel's
    # SPIR-V valid
    add_test(NAME test-gpu-compile-class-arrays
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/class_arrays.ts" -o -)
    set_tests_properties(test-gpu-compile-class-arrays PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\[2 x i32\\] \\[i32 524304, i32 262168\\].*\\[1 x i32\\] \\[i32 524296\\].*\\[1 x i32\\] \\[i32 -65528\\].*\\{ ptr @Mesh\\.\\.vtbl, i64 32, ptr @\\.gpu\\.pointers, i64 2 \\}"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_arrays_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_arrays_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_arrays_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/class_arrays")
        set_tests_properties(test-gpu-compile-class-arrays PROPERTIES FIXTURES_SETUP gpu-intel-class-arrays)
        add_test(NAME test-gpu-spirv-val-class-arrays
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/class_arrays.intel")
        set_tests_properties(test-gpu-spirv-val-class-arrays PROPERTIES FIXTURES_REQUIRED gpu-intel-class-arrays
                             TIMEOUT 60)
    endif()
    if (gpu_arrays_environment)
        set_tests_properties(test-gpu-compile-class-arrays PROPERTIES ENVIRONMENT "${gpu_arrays_environment}")
    endif()

    # gpuLocal<T>(n): the thread's own array, allocas of the function (on the CPU too); a class object that may be
    # null as an argument (0x200000, an object of 16 bytes); Intel's SPIR-V valid; and its size limit
    add_test(NAME test-gpu-compile-local
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/local.ts" -o -)
    set_tests_properties(test-gpu-compile-local PROPERTIES
                         PASS_REGULAR_EXPRESSION "@\\.gpu\\.kinds = private constant \\[2 x i32\\] \\[i32 2097168, i32 8\\].*%\\.gpu\\.local = alloca \\[8 x i64\\]"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR"
                         TIMEOUT 120)
    set(gpu_local_environment "")
    if (TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        list(APPEND gpu_local_environment "TSLANG_LLD=${TSLANG_GPU_LLD}")
    endif()
    if (TSLANG_SPIRV_VAL)
        list(APPEND gpu_local_environment "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/local")
        set_tests_properties(test-gpu-compile-local PROPERTIES FIXTURES_SETUP gpu-intel-local)
        add_test(NAME test-gpu-spirv-val-local
                 COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/local.intel")
        set_tests_properties(test-gpu-spirv-val-local PROPERTIES FIXTURES_REQUIRED gpu-intel-local TIMEOUT 60)
    endif()
    if (gpu_local_environment)
        set_tests_properties(test-gpu-compile-local PROPERTIES ENVIRONMENT "${gpu_local_environment}")
    endif()
    add_test(NAME test-gpu-error-local-size
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/local_size.ts" -o -)
    set_tests_properties(test-gpu-error-local-size PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuLocal<T>\\(n\\) takes the element type and a constant count: gpuLocal<number>\\(16\\), of 16 KB at most"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # a store into the array would not come back; a string field is the CPU's pointer
    add_test(NAME test-gpu-error-class-store
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/class_store.ts" -o -)
    set_tests_properties(test-gpu-error-class-store PROPERTIES
                         PASS_REGULAR_EXPRESSION "'k' stores into an array of class objects"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)
    add_test(NAME test-gpu-error-class-field
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/class_field.ts" -o -)
    set_tests_properties(test-gpu-error-class-field PROPERTIES
                         PASS_REGULAR_EXPRESSION "a class object given to a @kernel has fields of numbers.*Named has another"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # typed arrays: a launch gives a kernel the typed array's view, a header of its own that gpuBatch keeps by its
    # elements (4 | 0x80000, a float's), and a call on the CPU gives it the view too; a typed array of other
    # elements is an error
    add_test(NAME test-gpu-compile-typed-arrays
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/typed_arrays.ts" -o -)
    set_tests_properties(test-gpu-compile-typed-arrays PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\[i32 524292,.*call void @__tslang_gpu_run.*call void @scale\\(i32 0, ptr %\\.gpu\\.view"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|LLVM ERROR|@\"__tslang_gpu_view"
                         TIMEOUT 120)
    # a kernel called on the CPU does not grow an array: past a typed array's view it stops the program (no GPU:
    # nothing is launched)
    add_test(NAME test-gpu-typed-array-past-end
             COMMAND $<TARGET_FILE:tslang> --emit=jit --no-default-lib "${gpu_compile_dir}/typed_array_past_end.ts")
    set_tests_properties(test-gpu-typed-array-past-end PROPERTIES
                         PASS_REGULAR_EXPRESSION "inside: data\\[2\\] = 99.*a kernel called on the CPU wrote past the end of an array"
                         FAIL_REGULAR_EXPRESSION "not reached|Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-typed-array-element
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/typed_array_element.ts" -o -)
    set_tests_properties(test-gpu-error-typed-array-element PROPERTIES
                         PASS_REGULAR_EXPRESSION "'k' takes 'number\\[\\]' where a 'TypedArray<f32>' is given"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    add_test(NAME test-gpu-error-shared-reduce
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/shared_reduce.ts" -o -)
    set_tests_properties(test-gpu-error-shared-reduce PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuReduce cannot add up 'blockSums': it waits at gpuBarrier"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-error-shared-count
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/shared_count.ts" -o -)
    set_tests_properties(test-gpu-error-shared-count PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuShared<T>\\(n\\) takes the element type and a constant count"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    # called on the CPU, where there is no block, such a kernel is an error; called through a function value, it
    # stops the program, saying why (no GPU needed: it is never launched)
    add_test(NAME test-gpu-error-shared-cpu-call
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/shared_cpu_call.ts" -o -)
    set_tests_properties(test-gpu-error-shared-cpu-call PROPERTIES
                         PASS_REGULAR_EXPRESSION "'main' calls 'k' on the CPU, which uses gpuShared\\(\\): that is a GPU block's"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-shared-on-cpu
             COMMAND $<TARGET_FILE:tslang> --emit=jit --no-default-lib "${gpu_compile_dir}/shared_on_cpu.ts")
    set_tests_properties(test-gpu-shared-on-cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpuShared\\(\\) is for a kernel gpuLaunch runs on the GPU, and was called on the CPU"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)

    # -mm=own: a batch counts nothing and keeps only what its launches say (__tslang_gpu_counted, no collector)
    add_test(NAME test-gpu-compile-batch-own
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${gpu_compile_dir}/batch_empty.ts" -o -)
    set_tests_properties(test-gpu-compile-batch-own PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_counted\\(\\).*call void @__tslang_gpu_batch_begin\\(ptr null, ptr null\\)"
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed" TIMEOUT 120)

    # -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md): a launch compiles as under gc and rc
    add_test(NAME test-gpu-compile-own
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${gpu_compile_dir}/kernel.ts" -o -)
    set_tests_properties(test-gpu-compile-own PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed" TIMEOUT 120)
    add_test(NAME test-gpu-compile-own-array
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${gpu_compile_dir}/array.ts" -o -)
    set_tests_properties(test-gpu-compile-own-array PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed" TIMEOUT 120)
    # #1403: a GpuArray captured by a batch's function and by a nested function
    add_test(NAME test-gpu-compile-own-array-captured
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${gpu_compile_dir}/gpuarray_const_capture.ts" -o -)
    set_tests_properties(test-gpu-compile-own-array-captured PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed" TIMEOUT 120)
    # gpuBatch under -mm=own (R2 as revised, USER RULING): each array a launch gives it is kept (three keeps: the
    # const and the let made outside its function, the array made inside), and own's free of a block asks the runtime
    # first (__tslang_free_block calls __tslang_gpu_freeing)
    add_test(NAME test-gpu-compile-own-batch-keep
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${gpu_compile_dir}/own_batch_keep.ts" -o -)
    set_tests_properties(test-gpu-compile-own-batch-keep PROPERTIES
                         PASS_REGULAR_EXPRESSION "define internal void @__tslang_free_block\\(ptr %0\\) {[\r\n]+  call void @__tslang_gpu_freeing\\(ptr %0\\).*(call|invoke) void @__tslang_gpu_keep\\(ptr.*(call|invoke) void @__tslang_gpu_keep\\(ptr.*(call|invoke) void @__tslang_gpu_keep\\(ptr"
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed" TIMEOUT 120)

    add_test(NAME test-gpu-error-arch
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=rtx5080 "${gpu_compile_dir}/kernel.ts" -o -)
    set_tests_properties(test-gpu-error-arch PROPERTIES PASS_REGULAR_EXPRESSION "'rtx5080' is not a GPU"
                                                        FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed"
                                                        TIMEOUT 120)

    # gpuMatMul (docs/gpu.md): its kernels call the generated ones (tslang/gpumatmul/gpumatmul.ll), with fused
    # multiply-adds; a and b only read (not copied back), c copied back; and its errors
    if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
        add_test(NAME test-gpu-compile-matmul-nvidia
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/matmul.ts" -o -)
        set_tests_properties(test-gpu-compile-matmul-nvidia PROPERTIES
                             PASS_REGULAR_EXPRESSION "[.]entry [^(]*gpu_matmul_float_nn_0[^(]*[(].*fma[.]rn[.]f32"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 300)
        add_test(NAME test-gpu-compile-matmul-f64-nvidia
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/matmul_f64.ts" -o -)
        set_tests_properties(test-gpu-compile-matmul-f64-nvidia PROPERTIES
                             PASS_REGULAR_EXPRESSION "[.]func [^(]*tslang_gpumm_f64_tn_acc[^(]*[(].*fma[.]rn[.]f64.*[.]entry [^(]*gpu_matmul_number_tn_1"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 300)
        add_test(NAME test-gpu-compile-matmul-closure
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/matmul_closure.ts" -o -)
        set_tests_properties(test-gpu-compile-matmul-closure PROPERTIES
                             PASS_REGULAR_EXPRESSION "[.]entry [^(]*gpu_matmul_float_nn_0[^(]*[(]"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 300)
        # a const of a GpuArray an arrow or nested function captures, launched on there
        add_test(NAME test-gpu-compile-gpuarray-const-capture
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/gpuarray_const_capture.ts" -o -)
        set_tests_properties(test-gpu-compile-gpuarray-const-capture PROPERTIES
                             PASS_REGULAR_EXPRESSION "[.]entry [^(]*twice"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|warning:" TIMEOUT 300)
        add_test(NAME test-gpu-compile-matmul-loop
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/matmul_loop.ts" -o -)
        set_tests_properties(test-gpu-compile-matmul-loop PROPERTIES
                             PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|warning:" TIMEOUT 300)
        add_test(NAME test-gpu-compile-matmul-kinds
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75 "${gpu_compile_dir}/matmul_kinds.ts" -o -)
        set_tests_properties(test-gpu-compile-matmul-kinds PROPERTIES
                             PASS_REGULAR_EXPRESSION "i32 4, i32 65540, i32 65540.*i32 8, i32 65544, i32 65544|i32 8, i32 65544, i32 65544.*i32 4, i32 65540, i32 65540"
                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 300)
    endif()
    if ("SPIRV" IN_LIST LLVM_TARGETS_TO_BUILD)
        add_test(NAME test-gpu-compile-matmul-intel
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=intel "${gpu_compile_dir}/matmul.ts" -o -)
        set_tests_properties(test-gpu-compile-matmul-intel PROPERTIES PASS_REGULAR_EXPRESSION "c\"intel\\\\00\""
                                                                      FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                                      TIMEOUT 300)
        if (TSLANG_SPIRV_VAL)
            set_tests_properties(test-gpu-compile-matmul-intel PROPERTIES
                                 ENVIRONMENT "TSLANG_GPU_DUMP=${CMAKE_CURRENT_BINARY_DIR}/matmul"
                                 FIXTURES_SETUP gpu-intel-matmul)
            add_test(NAME test-gpu-spirv-val-matmul
                     COMMAND "${TSLANG_SPIRV_VAL}" --target-env opencl2.2 "${CMAKE_CURRENT_BINARY_DIR}/matmul.intel")
            set_tests_properties(test-gpu-spirv-val-matmul PROPERTIES FIXTURES_REQUIRED gpu-intel-matmul TIMEOUT 60)
        endif()
    endif()
    if ("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD AND TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
        add_test(NAME test-gpu-compile-matmul-amd
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=gfx1100 "${gpu_compile_dir}/matmul.ts" -o -)
        set_tests_properties(test-gpu-compile-matmul-amd PROPERTIES PASS_REGULAR_EXPRESSION "c\"gfx1100\\\\00\""
                                                                    FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                                    ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}"
                                                                    TIMEOUT 300)
    endif()
    foreach(gpu_matmul_error
            "types|gpuMatMul's arrays are all float or all number: c is 'f32[[][]]', a is 'number[[][]]', b is 'f32[[][]]'"
            "both|gpuMatMul takes transposeA or transposeB, not both"
            "options|gpuMatMul's options are written in the call, with constant values"
            "option_value|gpuMatMul's options are written in the call, with constant values"
            "alias|gpuMatMul's c must not be a or b"
            "args|gpuMatMul[(]c, a, b, m, n, k, options[?][)] takes 6 or 7 arguments")
        string(FIND "${gpu_matmul_error}" "|" gpu_matmul_sep)
        string(SUBSTRING "${gpu_matmul_error}" 0 ${gpu_matmul_sep} gpu_matmul_name)
        math(EXPR gpu_matmul_sep "${gpu_matmul_sep} + 1")
        string(SUBSTRING "${gpu_matmul_error}" ${gpu_matmul_sep} -1 gpu_matmul_message)
        string(REPLACE "_" "-" gpu_matmul_test "${gpu_matmul_name}")
        add_test(NAME test-gpu-error-matmul-${gpu_matmul_test}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib "${gpu_compile_dir}/matmul_err_${gpu_matmul_name}.ts" -o -)
        set_tests_properties(test-gpu-error-matmul-${gpu_matmul_test} PROPERTIES
                             PASS_REGULAR_EXPRESSION "${gpu_matmul_message}"
                             FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed" TIMEOUT 120)
    endforeach()
    add_test(NAME test-gpu-compile-matmul-own
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own "${gpu_compile_dir}/matmul_f64.ts" -o -)
    set_tests_properties(test-gpu-compile-matmul-own PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_run"
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed" TIMEOUT 120)
endif()

# -mm=rc (docs/gpu.md, "Memory models"): the kernels compiled without its counts, which the GPU's copies have no word
# for; gpuScan and gpuSort (and gpuFilter, gpuFold, gpuSort's keys) launch without a batch of their own
if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
    set(gpu_rc_compiles batch batch_filter kernel classes class_links class_virtual callbacks fused local shared objects objects_recursive
        recursive_stack math_random scan_sort structs typed_arrays reduce small_gaps matmul_kinds helper_array warp print array
        class_relink class_relink_null class_relink_optional callbacks_classes)
    foreach(gpu_rc_compile IN LISTS gpu_rc_compiles)
        add_test(NAME test-gpu-compile-rc-${gpu_rc_compile}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc --gpu-arch=sm_75
                         "${gpu_compile_dir}/${gpu_rc_compile}.ts" -o -)
        set_tests_properties(test-gpu-compile-rc-${gpu_rc_compile} PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry "
                                                                             FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                                             TIMEOUT 120)
    endforeach()

    # gpuBatch under -mm=rc: the batch says so (__tslang_gpu_counted), its table's memory is the runtime's own (null
    # for the collector's), and each launch says what the batch is to hold of its arrays (__tslang_gpu_hold, the
    # array and its type's descriptor)
    add_test(NAME test-gpu-compile-rc-batch-holds
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc --gpu-arch=sm_75
                     "${gpu_compile_dir}/batch.ts" -o -)
    set_tests_properties(test-gpu-compile-rc-batch-holds PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_hold\\(ptr [^,]+, ptr [^,]+, ptr getelementptr [^\n]*@td_[0-9]+_array.*call void @__tslang_gpu_counted\\(\\)[^@]*call void @__tslang_gpu_batch_begin\\(ptr null, ptr null\\)"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|GC_malloc|GC_free" TIMEOUT 120)

    # gpuScan's and gpuSort's own batches: batches under -mm=rc too, holding their arrays
    add_test(NAME test-gpu-compile-rc-scan-sort-batched
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc --gpu-arch=sm_75
                     "${gpu_compile_dir}/scan_sort.ts" -o -)
    set_tests_properties(test-gpu-compile-rc-scan-sort-batched PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_batch_begin\\(ptr null, ptr null\\).*call void @__tslang_gpu_hold\\("
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)

    # a GpuArray under -mm=rc: its handle a counted block of the runtime's (no collector), whose last release gives
    # the GPU memory back
    add_test(NAME test-gpu-compile-rc-array-counted
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc --gpu-arch=sm_75
                     "${gpu_compile_dir}/array.ts" -o -)
    set_tests_properties(test-gpu-compile-rc-array-counted PROPERTIES
                         PASS_REGULAR_EXPRESSION "@\\.gpu\\.collector = private constant \\[3 x ptr\\] \\[ptr @__tslang_gpu_array_counted_alloc, ptr null, ptr null\\].*call void @__tslang_gpu_array_release\\(ptr"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|GC_malloc|GC_gcollect" TIMEOUT 120)
    # gpuRead(d)'s new array is the caller's from the start (a reference before the read's call)
    add_test(NAME test-gpu-compile-rc-read-owned
             COMMAND $<TARGET_FILE:tslang> --emit=mlir-affine --no-default-lib -mm=rc
                     "${CMAKE_CURRENT_SOURCE_DIR}/gpu_read_temporary_rc.ts" -o -)
    set_tests_properties(test-gpu-compile-rc-read-owned PROPERTIES
                         PASS_REGULAR_EXPRESSION "ts.NewArray[^\n]*__owned_result[^\n]*\n[^\n]*ts.Retain"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)

    # a kernel that changes which object a field holds: under -mm=rc the launch gives the runtime each class's vtable
    # and type tag (__tslang_gpu_class), and the copy back counts the change; -mm=gc has no counts to give
    add_test(NAME test-gpu-compile-rc-class-relink-counted
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc --gpu-arch=sm_75
                     "${gpu_compile_dir}/class_relink.ts" -o -)
    set_tests_properties(test-gpu-compile-rc-class-relink-counted PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_class\\(ptr @Node\\.\\.vtbl, ptr getelementptr [^)]*@td_[0-9]+_class"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    add_test(NAME test-gpu-compile-rc-class-array-field-counted
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc --gpu-arch=sm_75
                     "${gpu_compile_dir}/class_array_field_swap.ts" -o -)
    set_tests_properties(test-gpu-compile-rc-class-array-field-counted PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_field\\(ptr @Box\\.\\.vtbl, i64 8, ptr getelementptr [^)]*@td_[0-9]+_array"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
    add_test(NAME test-gpu-compile-gc-class-relink-uncounted
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=gc --gpu-arch=sm_75
                     "${gpu_compile_dir}/class_relink.ts" -o -)
    set_tests_properties(test-gpu-compile-gc-class-relink-uncounted PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry "
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}|__tslang_gpu_class" TIMEOUT 120)

    # -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md, stage 1): the kernels compiled as under rc; the
    # library's scans and sorts without their batches (gpuBatch is stage 2)
    set(gpu_own_compiles batch batch_filter kernel classes class_links class_virtual callbacks fused local shared objects objects_recursive
        recursive_stack math_random scan_sort structs reduce small_gaps matmul_kinds helper_array warp print own_fields array_null)
    foreach(gpu_own_compile IN LISTS gpu_own_compiles)
        add_test(NAME test-gpu-compile-own-${gpu_own_compile}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own --gpu-arch=sm_75
                         "${gpu_compile_dir}/${gpu_own_compile}.ts" -o -)
        set_tests_properties(test-gpu-compile-own-${gpu_own_compile} PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry "
                                                                               FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}"
                                                                               TIMEOUT 120)
    endforeach()

    # -mm=own (R1 as revised, USER RULING): a kernel may change which object a field holds; the launch tells the
    # runtime it is own's (__tslang_gpu_own) and its classes (__tslang_gpu_class), and the copy back checks each object
    # has one owner and frees what no field holds (GpuRuntime.c's gpuRelinksOwn)
    add_test(NAME test-gpu-compile-own-relink
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own --gpu-arch=sm_75
                     "${gpu_compile_dir}/own_relink.ts" -o -)
    set_tests_properties(test-gpu-compile-own-relink PROPERTIES
                         PASS_REGULAR_EXPRESSION "call void @__tslang_gpu_own\\(\\).*call void @__tslang_gpu_class\\("
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)
    # ...so a borrow of a field such a launch may free is not used after it: the launch is a call of its kernel
    # (OwnershipSignatureResolve.cpp's addDefined), one that drops the field's old value
    add_test(NAME test-gpu-error-own-relink-borrow
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own --gpu-arch=sm_75
                     "${gpu_compile_dir}/own_relink_borrow.ts" -o -)
    set_tests_properties(test-gpu-error-own-relink-borrow PROPERTIES
                         PASS_REGULAR_EXPRESSION "'held' borrows 'slots\\[\\]\\.item' but is used here after it may be released or overwritten"
                         FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)
    # a borrow of an element of an object type's array stays good across a launch: its copy back frees nothing
    add_test(NAME test-gpu-compile-own-object-type-borrow
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own --gpu-arch=sm_75
                     "${gpu_compile_dir}/own_object_type_borrow.ts" -o -)
    set_tests_properties(test-gpu-compile-own-object-type-borrow PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry "
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)
    # gpuMap to objects of an object type: the copy back makes each object, which the new array owns
    add_test(NAME test-gpu-compile-own-map-objects
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own --gpu-arch=sm_75
                     "${gpu_compile_dir}/own_map_objects.ts" -o -)
    set_tests_properties(test-gpu-compile-own-map-objects PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.entry "
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)

    # gpuMap to class objects under -mm=own (#1448): the new array owns the objects the CPU makes, into which the
    # kernel copies each value's fields (gpuFold of a class is in gpu_class_results.ts: it needs the default library)
    add_test(NAME test-gpu-compile-own-callbacks-classes
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=own --gpu-arch=sm_75
                     "${gpu_compile_dir}/callbacks_classes.ts" -o -)
    set_tests_properties(test-gpu-compile-own-callbacks-classes PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\.entry "
                         FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)

    # what -mm=rc refuses, with the reason
    set(gpu_rc_error_names class-store calls-heap)
    set(gpu_rc_error_files class_store calls_heap)
    set(gpu_rc_error_patterns
        "'k' stores into an array of class objects"
        "it makes something on the CPU's heap")
    foreach(gpu_rc_error_name gpu_rc_error_file gpu_rc_error_pattern IN ZIP_LISTS gpu_rc_error_names gpu_rc_error_files gpu_rc_error_patterns)
        add_test(NAME test-gpu-error-rc-${gpu_rc_error_name}
                 COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib -mm=rc --gpu-arch=sm_75
                         "${gpu_compile_dir}/${gpu_rc_error_file}.ts" -o -)
        set_tests_properties(test-gpu-error-rc-${gpu_rc_error_name} PROPERTIES
                             PASS_REGULAR_EXPRESSION "${gpu_rc_error_pattern}"
                             FAIL_REGULAR_EXPRESSION "Stack dump|Assertion failed|LLVM ERROR" TIMEOUT 120)
    endforeach()

    # under gc the same kernel links the objects (the collector sees the fields)
    add_test(NAME test-gpu-compile-class-relink
             COMMAND $<TARGET_FILE:tslang> --emit=llvm --no-default-lib --gpu-arch=sm_75
                     "${gpu_compile_dir}/class_relink.ts" -o -)
    set_tests_properties(test-gpu-compile-class-relink PROPERTIES PASS_REGULAR_EXPRESSION "\\.entry "
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
endif()

# A new GpuArray's and NpuArray's handle has one reference, the caller's, where the compiler keeps it (#2457)
foreach(gpu_handle_model rc own)
    add_test(NAME test-gpu-counted-handle-${gpu_handle_model}
             COMMAND $<TARGET_FILE:tslang> --emit=jit --jit-cache=false --no-default-lib -mm=${gpu_handle_model}
                     "${gpu_compile_dir}/counted_handle.ts")
    set_tests_properties(test-gpu-counted-handle-${gpu_handle_model} PROPERTIES
                         PASS_REGULAR_EXPRESSION "gpu 1 0 0.*npu 1 0 0"
                         FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
endforeach()

# The programs of this directory (gpu_*.ts), which a GPU runs: compiled here, so that one the compiler no longer takes
# is found without a GPU (gpu_print.ts was refused for two releases, #2456). A new program is taken by itself; those
# listed need the default library, or print an error by design
if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
    set(gpu_programs_not_here gpu_array gpu_array_own gpu_arrows gpu_async gpu_batch_callbacks gpu_batch_objects
        gpu_batch_shared_own gpu_batch_views gpu_batch_views_rc gpu_blocks gpu_callbacks gpu_clamped_half
        gpu_class_results gpu_extremes gpu_float gpu_helper_arrays gpu_links gpu_math gpu_math_library gpu_matmul
        gpu_matmul_bench gpu_matmul_short gpu_objects gpu_own gpu_random gpu_recursion gpu_recursion_deep
        gpu_reduce_repeatable gpu_scan gpu_seed gpu_small_gaps gpu_typed_arrays gpu_variables gpu_write_only)
    # (the first calls the collector; what the others do, -mm=own refuses)
    set(gpu_programs_gc_only gpu_batch_temporaries)
    set(gpu_programs_not_own gpu_array_fields_rc gpu_classes gpu_fields gpu_object_fields gpu_relink_batch_rc
        gpu_relink_rc)
    file(GLOB gpu_programs CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu_*.ts")
    foreach(gpu_program_file IN LISTS gpu_programs)
        get_filename_component(gpu_program "${gpu_program_file}" NAME_WE)
        if (gpu_program IN_LIST gpu_programs_not_here)
            continue()
        endif()

        foreach(gpu_program_model gc rc own)
            if ((gpu_program IN_LIST gpu_programs_gc_only AND NOT gpu_program_model STREQUAL "gc") OR
                (gpu_program IN_LIST gpu_programs_not_own AND gpu_program_model STREQUAL "own"))
                continue()
            endif()

            add_test(NAME test-gpu-program-${gpu_program}-${gpu_program_model}
                     COMMAND $<TARGET_FILE:tslang> --emit=llvm --opt --nowarn --no-default-lib -mm=${gpu_program_model}
                             --gpu-arch=sm_75 "${gpu_program_file}" -o -)
            set_tests_properties(test-gpu-program-${gpu_program}-${gpu_program_model} PROPERTIES
                                 PASS_REGULAR_EXPRESSION "\\.entry "
                                 FAIL_REGULAR_EXPRESSION "${gpu_fail_pattern}" TIMEOUT 120)
        endforeach()
    endforeach()
endif()

# kernels in two modules, which --emit=exe compiles at the same time: each object is that of --jobs=1 (exe-jobs.cmake)
get_filename_component(gpu_gc_libdir "${BDWgc_DIR}/../.." ABSOLUTE)
if ("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    set(gpu_exe_opt "--opt;--opt_level=3")
else()
    set(gpu_exe_opt "--di;--opt_level=0")
endif()

function(tslang_add_gpu_exe_jobs_test name arch)
    add_test(NAME test-gpu-exe-jobs-${name}
             COMMAND ${CMAKE_COMMAND}
                     "-DTSLANG=$<TARGET_FILE:tslang>"
                     "-DARCH=${arch}"
                     "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/exe-jobs"
                     "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/exe-jobs-${name}"
                     "-DGC_LIB=${gpu_gc_libdir}"
                     "-DLLVM_LIB=${LLVM_LIBRARY_DIR}"
                     "-DTSLANG_LIB=${CMAKE_BINARY_DIR}/lib"
                     "-DOPT=${gpu_exe_opt}"
                     -P "${CMAKE_CURRENT_SOURCE_DIR}/exe-jobs.cmake")
    set_tests_properties(test-gpu-exe-jobs-${name} PROPERTIES TIMEOUT 300)
endfunction()

if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
    tslang_add_gpu_exe_jobs_test(nvidia sm_75)
endif()
if ("SPIRV" IN_LIST LLVM_TARGETS_TO_BUILD)
    tslang_add_gpu_exe_jobs_test(intel intel)
endif()
if ("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD AND TSLANG_GPU_LLD AND gpu_lld_result EQUAL 0)
    tslang_add_gpu_exe_jobs_test(amd gfx1100)
    set_tests_properties(test-gpu-exe-jobs-amd PROPERTIES ENVIRONMENT "TSLANG_LLD=${TSLANG_GPU_LLD}")
endif()
