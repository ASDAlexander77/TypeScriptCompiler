# Runs the ownership verifier over one shard of the corpus.
#
# `--verify-ownership` is an affine-level pass, so this is a compile and not a run: about 80ms a
# file, no linker, no JIT. It asks one question of every function - does a slot that takes a
# reference give it back on every path out, unwind paths included - and it has answered "no"
# twice for real: the break/continue scope-exit bug of section 9.18, and the two nested `using`
# scopes of section 9.62. Both times it was run by hand, and nothing repeated the run, which is
# why the second pair sat open for as long as it did. This is that sweep, repeated.
#
# One memory model is enough. The ownership operations survive to this level whatever the model
# is - they are only erased on the way to LLVM - so `-mm=gc` and `-mm=none` report exactly what
# `-mm=rc` reports here; the model is named only because the pass has to pick one.
#
# Sharded purely so ctest can spread the cost; the shards are one sweep, not one test each.

# Run with `cmake -P`, so no policy version is inherited from the project. Without this,
# CMP0057 defaults to OLD and `IN_LIST` below is not an operator.
cmake_minimum_required(VERSION 3.17.3)

if(NOT DEFINED TSLANG OR NOT DEFINED TESTS_DIR OR NOT DEFINED SHARD OR NOT DEFINED SHARDS)
    message(FATAL_ERROR "TSLANG, TESTS_DIR, SHARD and SHARDS are all required")
endif()

if(NOT DEFINED MODEL)
    set(MODEL "rc")
endif()

# Files that do not compile under these flags for reasons of their own, and so have nothing to
# report. Kept as a list rather than by ignoring the exit code, so that a file which stops
# compiling for a NEW reason - a crash, most of all - fails this test instead of passing it
# silently.
set(not_compilable_alone
    # needs a companion module that is not on this command line
    00switch_state.ts
    import_vars.ts
    # written for `-nostrictnull`
    raytrace-0.ts
    # an error by design: a call on an instance its method's written `this:` refuses (test-compile-00-method-written-this-type-error)
    00method_written_this_type_error.ts
    # an error by design: a failing program reports only its own error (test-compile-00-no-stale-constraint-error)
    00no_stale_constraint_error.ts
    # an error by design: as above, with a type guard's narrowing not made (test-compile-00-no-stale-narrowing-cast-error)
    00no_stale_narrowing_cast_error.ts
    # an error by design: a string given to a union of literals (test-compile-00-literal-union-assign-error)
    00literal_union_assign_error.ts
    # ...and a number a written literal type does not name (#1763)
    00literal_type_init_error.ts
    00literal_type_int_error.ts
    00literal_type_kept_error.ts
    00literal_type_number_error.ts
    # a write through a union of field names that is an error by design (00class_keyof_keys.ts)
    00class_keyof_write_intersection_error.ts
    # an error by design: a ': this' method returning another parameter (test-compile-own-this-result-other-param-error)
    00own_this_result_other_param_error.ts
    00own_field_base_class_error.ts
    # an error by design: an unrelated class lacking a method (test-compile-class-missing-method-error)
    00class_missing_method_error.ts
    00class_to_type_literal_error.ts
    00class_method_overloads_error.ts
    # an error by design: WeakMap needs -mm=gc (test-compile-rc-weakmap-needs-gc-error)
    00weakmap_needs_gc_error.ts
    # an error by design: __storeInside of an element that owns memory (test-compile-rc-element-inside-owning-error)
    00element_inside_owning_error.ts
    # an error by design: an inline_asm flag that is not volatile, intel or alignStack (test-compile-inline-asm-flags-error)
    00inline_asm_flags_error.ts
    # errors by design: a var over a let, a duplicate parameter, "use strict" with non-simple parameters (#1904-#1906)
    00var_over_let_error.ts
    00duplicate_parameter_error.ts
    00use_strict_non_simple_parameters_error.ts
    # ...and a loop over an iterator that returns nothing, a block's let after its block, a spread of a length only, a
    # generic class's object given where its type argument is any (#1917-#1924)
    00for_of_void_iterator_error.ts
    00module_block_let_after_block_error.ts
    00missing_return_arrow_error.ts
    00missing_return_error.ts
    00spread_length_only_error.ts
    00generic_class_boxed_arg_error.ts
    # alias-tag guards over Float32Array, Float16Array and DataView: they need the default library
    # (test-alias-guard-defaultlib)
    00alias_guard_typed_views.ts
    00alias_guard_dataview.ts
    00alias_guard_typed_local.ts
    # a Float16Array: needs the default library (test-typed-array-defaultlib)
    00float16_array_jit.ts
    # charCodeAt: needs the default library (test-string-length-defaultlib-ir)
    00string_length_ir_dl.ts
    00array_data_kinds_dl.ts
    00quick_shapes_ir_dl.ts
    # (the default library: console.log)
    00one_line_no_helpers_dl.ts
    00string_searches_dl.ts
    # typed arrays: need the default library (test-counters-meet-defaultlib-ir, test-stepped-pairs-defaultlib-ir,
    # test-number-to-int-defaultlib-ir)
    00counters_meet_dl.ts
    00step_stores_dl.ts
    00stepped_pairs_dl.ts
    00number_to_int_dl.ts
    00rounding_dl.ts
    00array_chain_one_loop_dl.ts
    00constructor_fields_dl.ts
    00number_text_local_dl.ts
    00from_char_code_one_dl.ts
    00string_concat_call_dl.ts
    00closure_composed_dl.ts
    00swap_pairs_loop_dl.ts
    00fluent_chain_counts_dl.ts
    00converging_index_dl.ts
    00scaled_index_window_dl.ts
    00float32_element_reads_dl.ts
    00held_object_loads_dl.ts
    # asks the collector how often it ran, which rc does not have (test-compile-00gc_few_collections)
    00gc_few_collections.ts
    # objects that point at each other, for the collector: rc keeps such a pair, own refuses it (#2468)
    00gc_heap_grows_and_shrinks.ts
    # WeakRef<T> is an error under rc (own spec 84): rc has no weak count
    00weakref.ts
    00weakref_basic.ts
    00weakref_frame.ts
    00weakref_literal.ts
    00weakref_narrowed.ts
    # @weak fields are an error under rc as well (own spec 93)
    00weak_field.ts
    # a @cpp class is an error under rc and own (cppvtable/memory_model.ts)
    00cpp_slot.ts
    00cpp_overloads.ts
    00cppvtable_class.ts
    00cppvtable_hidden_return.ts
    export_cppvtable_class.ts
    import_cppvtable_class.ts
    export_cppvtable_hidden_return.ts
    import_cppvtable_hidden_return.ts
    # an error by design: it extends a @final class (test-compile-shared-import-final-extends)
    import_final_extends.ts
    # an error by design: an object literal for an imported @value class
    # (test-compile-shared-import-value-types-structural)
    import_value_types_structural.ts
    # errors by design (test-compile-class-value-constructor-error, test-compile-class-local-capture-error)
    class_value_constructor_error.ts
    class_value_union_abstract_error.ts
    own_tuple_as_array_error.ts
    own_field_read_by_global_error.ts
    tuple_union_cast_fill_error.ts
    # compiled with --strict-null-checks=false (test-compile-tuple-union-cast-fill-nonstrict-*): null fills a string
    tuple_union_cast_fill_nonstrict.ts
    class_local_capture_error.ts
    class_field_capture_error.ts
    class_capture_written_error.ts
    class_capture_unknown_error.ts
    class_capture_value_error.ts
    class_capture_module_error.ts
    cpp_class_value_error.ts
    final_interface_export_error.ts
    final_interface_extends_error.ts
    final_interface_object_error.ts
    # errors by design (test-compile-for-in-any-error, test-compile-enum-variable-error)
    for_in_any_error.ts
    enum_variable_error.ts
    # errors by design (test-compile-new-function-error, test-compile-arguments-arrow-error,
    # test-compile-type-as-value-error)
    new_function_error.ts
    arguments_arrow_error.ts
    type_as_value_error.ts
    # an error by design (test-compile-mixin-runtime-base-error)
    mixin_runtime_base_error.ts
    # errors by design (test-check-return-*: a string returned where a number is, and back)
    generic_field_wrong_body_error.ts
    object_field_number_for_string_error.ts
    return_string_from_number_error.ts
    return_number_from_string_error.ts
    return_arrow_body_string_error.ts
    # an error by design (test-compile-ref-element-layout-error)
    ref_element_layout_error.ts
    # errors by design (test-compile-assign-string-to-number-error, test-compile-assign-number-to-string-error)
    assign_string_to_number_error.ts
    assign_number_to_string_error.ts
    # an error by design (test-compile-argument-string-to-number-error)
    argument_string_to_number_error.ts
    # errors by design (test-compile-argument-array-to-string-error, test-compile-assign-array-to-string-error)
    argument_array_to_string_error.ts
    assign_array_to_string_error.ts
    # errors by design (test-compile-assign-string-literal-union-error, -string-to-literal-union-error,
    # test-compile-argument-string-literal-union-error)
    assign_string_literal_union_error.ts
    assign_string_to_literal_union_error.ts
    argument_string_literal_union_error.ts
    # errors by design (test-compile-object-field-string-to-literal-error, -shorthand-literal-union-error)
    object_field_string_to_literal_error.ts
    object_field_shorthand_literal_union_error.ts
    # errors by design (test-compile-object-set-prototype-of-error, -get-own-property-descriptors-error)
    object_set_prototype_of_error.ts
    object_get_own_property_descriptors_error.ts
    # error by design (test-compile-own-rest-kept-through-class-value-error)
    own_rest_kept_through_class_value_error.ts
    # imports export_ctor_overloads.ts (test-compile-export-import-ctor-overloads-*)
    import_ctor_overloads.ts
    # uses the default library, which this test does not give (test-own-facts-246-virtual)
    own_facts246_virtual_main.ts
    # declares a class export_declared_method_overloads.ts implements (test-compile-import-declared-method-overloads-*)
    import_declared_method_overloads.ts
    # errors by design (test-compile-argument-union-member-to-class-error, -assign-union-member-to-class-error,
    # -declare-union-member-to-class-error)
    argument_union_member_to_class_error.ts
    assign_union_member_to_class_error.ts
    declare_union_member_to_class_error.ts
    # errors by design (test-compile-assign-boolean-to-number-error, -boolean-to-string-error,
    # -number-to-boolean-error, test-compile-argument-boolean-to-number-error)
    assign_boolean_to_number_error.ts
    assign_boolean_to_string_error.ts
    assign_number_to_boolean_error.ts
    argument_boolean_to_number_error.ts
    # an error by design (test-compile-cdecl-closure-error)
    cdecl_closure_error.ts
    # errors by design (TSLANG 192 error tests)
    accessor_failed_getter_error.ts
    unknown_name_in_choice_error.ts
    instanceof_failed_class_error.ts
    break_outside_loop_error.ts
    continue_outside_loop_error.ts
    # errors by design (TSLANG 193 error tests)
    class_not_array_error.ts
    class_reads_block_local_error.ts
    class_static_block_local_error.ts
    type_not_value_error.ts
    # errors by design: a value given as a type it is not held as (#2437, cast-unalike.cmake)
    cast_unalike_error.ts
    # errors by design (TSLANG 204 error tests)
    too_few_type_args_error.ts
    destructuring_no_initializer_error.ts
    tuple_index_pattern_error.ts
    index_signature_optional_error.ts
    enum_numeric_name_error.ts
    generic_class_expression_error.ts
    catch_rest_any_error.ts
    class_itself_interface_error.ts
    class_itself_string_error.ts
    index_signature_key_error.ts
    # an error by design (test-compile-computed-name-failed-error)
    computed_name_failed_error.ts
    # an error by design (test-compile-subclass-field-failed-error)
    subclass_field_failed_error.ts
    # errors by design (test-compile-final-method-override-error, -abstract-error, final-accessor-override-error)
    final_method_override_error.ts
    final_method_abstract_error.ts
    final_accessor_override_error.ts
    # an error by design (test-compile-generic-self-recursion-untyped-error)
    generic_self_recursion_untyped_error.ts
    # errors by design (test-class-extends-local-class-value, test-literal-symbol-key-object-value: the error, not a crash)
    00class_extends_local_class_value.ts
    00literal_symbol_key_object_value.ts
    # (a part of 00reference_names_later_class.ts, whose class it names)
    00reference_names_later_class_used.ts
    # errors by design (test-compile-00-tuple-rest-element-error, -index-error)
    00tuple_rest_element_error.ts
    00tuple_rest_element_index_error.ts
    # an error by design (test-compile-decorator-function-error)
    decorator_function_error.ts
    function_value_as_method_error.ts
    class_as_tuple_error.ts
    tuple_write_lost_error.ts
    object_as_number_error.ts
    cast_failed_in_arrow_error.ts
    override_parameter_error.ts)

file(GLOB corpus "${TESTS_DIR}/*.ts")
list(SORT corpus)

set(failures "")
set(checked 0)
set(index 0)
foreach(file ${corpus})
    math(EXPR bucket "${index} % ${SHARDS}")
    math(EXPR index "${index} + 1")
    if(NOT bucket EQUAL SHARD)
        continue()
    endif()

    get_filename_component(name "${file}" NAME)
    if(name IN_LIST not_compilable_alone)
        continue()
    endif()

    execute_process(
        COMMAND "${TSLANG}" --emit=mlir-affine "-mm=${MODEL}" --verify-ownership --no-default-lib "${file}"
        OUTPUT_QUIET
        ERROR_VARIABLE diagnostics
        RESULT_VARIABLE status)

    math(EXPR checked "${checked} + 1")

    if(diagnostics MATCHES "error: ownership:")
        string(REGEX MATCHALL "[^\n]*error: ownership:[^\n]*" reported "${diagnostics}")
        string(REPLACE ";" "\n    " reported "${reported}")
        list(APPEND failures "  ${name}\n    ${reported}")
    elseif(NOT status EQUAL 0)
        list(APPEND failures "  ${name}\n    did not compile (exit ${status}), so nothing was checked")
    endif()
endforeach()

if(failures)
    string(REPLACE ";" "\n" report "${failures}")
    message(FATAL_ERROR "ownership verifier, shard ${SHARD} of ${SHARDS}:\n${report}")
endif()

message(STATUS "ownership verifier clean over ${checked} files (shard ${SHARD} of ${SHARDS}, -mm=${MODEL})")
