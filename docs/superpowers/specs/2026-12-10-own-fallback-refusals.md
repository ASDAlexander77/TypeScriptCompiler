# What `--own-fallback=count` still refuses (2026-12-11)

The table of Stage 1, Task 2 of the plan `docs/superpowers/plans/2026-12-10-own-structural-fallback.md`. It is made
by `tslang/test/fuzz/own_err_audit.py` and replaces the plan's hand-counted family figures. Stage 2 takes the
families one at a time, largest first, as [the fallback design's "Adding a family"](2026-11-22-own-rc-fallback-design.md#adding-a-family) says.

How it was made, on `e65d30379` (main and this branch's fix of the four internal errors), Release, Windows:

    python tslang/test/fuzz/own_err_audit.py --tslang <tslang.exe> --tests tslang/test/tester/own \
        --out FILE.md --flag --sources tslang --rc-ops

Each `own_err_*.ts` is compiled with `--emit=llvm --no-default-lib --opt --opt_level=3 -mm=own --own-fallback=count`,
on a copy of the folder. A file is grouped by its first error, with names, numbers and quoted code elided.

- **Without the flag**: 369 of the 371 files are refused. The two that compile, `own_err_weak_field_rc` and
  `own_err_weakref_rc`, are errors under rc only.
- **With the flag**: 132 compile, and 239 are refused under 95 messages. That is 8 more files than the plan's 231.
  Two are tests added since the plan. The other six, `own_err_fallback_held_read_*`, compiled with the flag and
  were wrong: a double free, or a read of freed memory. They were found by the fuzzer and by the review of this
  change, and are refused now. None is the compiler's own failure. The four that stopped at lowering's "ownership
  inference left a retain behind" now give plain own's errors.

The columns:

- **Raised by**: the source files that hold the longest run of the message's words. These are inference
  (`OwnershipInference*.cpp`), the signature pass (`OwnershipSignature*.cpp`), MLIRGen, or a file's name.
  "MLIRGen, inference" means the words are in both, and the message is put together in one of them.
- **rc op to keep**: taken from the group's first file. It lists the retains and releases rc's IR has, by kind and
  source position (the file's own lines only), that own's IR before inference (`--own-skip-inference`) does not
  have. "all" means own's IR holds each of rc's operations, so a count can keep them, which is the design's
  constraint 5. A list shows what a repair would have to add. This is a first approximation: an operation own places
  at another position counts as missing, so a list is a place to look, not a verdict.

Not ownership refusals, and out of scope for the fallback, because they stay errors with or without it:

- the `@weak` and `WeakRef` declaration rules;
- the decorator rules (`@keeps`, `@lends`, `@immortalizes` naming what they cannot);
- MLIRGen's `can't resolve name` for a decorator given an identifier.

`own_err_audit.py --flag`: 371 `own_err` files, 132 compile, 239 refused under 95 messages.

| Files | First error (names elided) | Raised by | rc op to keep | Files |
| ---: | --- | --- | --- | --- |
| 13 | 'X' is used here after its value was moved | inference | all | conditional_move_read, kept_param_record_used, literal_let_twice, literal_let_used_after, literal_moved_twice, literal_two_records, method_value_twice, method_value_used_after, read_after_move_after_loop, read_after_move_loop, select_used_after, union_narrowed_moved, weakref_captured |
| 12 | 'X' borrows 'X' and cannot be stored, returned or captured | inference | missing Release@14:19 | borrow_bound_method, borrow_catch_local, borrowing_record_field_written, destructure_element_returned, fallback_held_read_capture, fallback_held_read_chain, fallback_held_read_literal, fallback_held_read_new, fallback_held_read_push, fallback_held_read_stored, record_literal_let_field, value_record_captured |
| 12 | 'X' borrows 'X' but is used here after it may be released or overwritten | inference | missing Release@17:31 Release@17:43 Release@26:20 Release@34:15 | borrowing_record_kept_param, captured_string_drops, deferred_release_in_loop, destructure_element_reassigned, list_cut_through_alias, list_unlink_walk, named_walk_let, walk_alias_cut, walk_const_head_cut, walk_copy_cut, walk_local_head_assigned, walk_local_head_cut |
| 11 | a value read out of the global 'X' is lent to a call that may release or overwrite it; -mm=own cannot prove it outlives the call | signature pass | missing Release@46:11 ReleaseSlot@24:44 Retain@46:11 Retain@8:5 ... | callback_interface_field, callback_interface_param, callback_interface_slot_drops, callback_interface_slot_targets, global_argument_assigned, global_argument_field_let, global_argument_indirect, global_argument_transitive, global_method_assigns, global_method_transitive, global_this_field_move |
| 11 | a value that borrows 'X' cannot be stored, returned or captured | MLIRGen, inference | missing Release@13:15 | back_reference_stored, back_reference_taken, borrowing_record_kept_arg, borrowing_record_open, borrowing_record_returned_local, list_refill_from_param, record_field_overwritten, shared_place_literal, shared_place_tuple, value_record_field_stored, value_record_global |
| 9 | 'X' is a parameter, returned here, but -mm=own cannot tell the callers of 'X' that the result borrows it | inference | missing Release@22:15 Release@23:15 | callback_disagrees, interface_borrow_param, interface_family_disagrees, interface_fn_any_param, interface_fn_any_result, interface_from_interface, interface_public_exported, interface_public_reachable, param_returned_exported |
| 8 | 'X' is a parameter, kept here, but -mm=own cannot make the callers of 'X' give it up | inference | missing Release@14:15 Release@9:43 ReleaseSlot@15:5 Retain@8:5 ... | generator_method_this, interface_keeps_literal, interface_keeps_param, override_imported_base, override_imported_class, override_nameable_base, param_assigned_exported, param_kept_exported |
| 8 | 'X' is lent to 'X', but is given a new value before the call takes it; -mm=own cannot prove it outlives the call | inference | missing Release@17:11 Retain@17:11 | argument_assigned, argument_assigned_closure, argument_assigned_conditional, interface_arg_assigned_in_call, kept_and_borrowed_arg_assigned_in_call, kept_arg_assigned_in_and, kept_arg_assigned_in_call, kept_arg_assigned_on_arm |
| 7 | 'X' borrows 'X' but is used here after 'X' is released or overwritten | inference | missing Release@17:31 Release@17:43 Release@21:20 Release@24:11 ... | borrowing_record_let_outlives, conditional_move_old_view, let_borrows_local_loop, let_borrows_local_owner_assigned, let_borrows_merge_assigned, merged_locals_overwritten, param_assign_merge_let_reassigned |
| 6 | 'X' is captured by a closure that escapes, and is still used here | inference | missing Release@18:17 | callback_result_captured, capture_two_closures, closure_calls_closure_returned, closure_calls_closure_stored, closure_escape_twice, closure_escape_used |
| 6 | 'X' is moved here on some paths only; -mm=own cannot release it on the others yet | inference | missing Retain@7:5 | closure_escape_some_paths, conditional_move_bound_method, conditional_move_catch, conditional_move_field_borrow, conditional_move_read_after_join, conditional_move_view |
| 6 | 'X' is moved inside a loop but was made outside it; only a borrow could do that, and -mm=own cannot prove one yet | inference | missing Retain@6:5 | closure_escape_loop, conditional_move_outer, select_in_loop, ternary_loop_captured, ternary_loop_returned, ternary_loop_stored |
| 6 | a value that borrows 'X' is used here after it may be released or overwritten | inference | missing Release@6:15 ReleaseSlot@10:5 ReleaseSlot@5:17 RetainSlot@7:11 | counted_read_used_in_try, interface_fn_field_exported, pushed_let_popped, record_borrow_in_try, shared_place_arg, shared_place_two_uses |
| 5 | 'X' borrows the result of 'X' but is used here after it may be released or overwritten | inference | missing Release@18:99 Release@24:22 Release@26:16 Release@29:11 | borrowing_record_borrowed_again, borrowing_record_const_field, borrowing_record_outlives, call_result_record, value_record_let_reassigned |
| 5 | the initializer of global 'X' holds the result of 'X', which borrows its argument; a global cannot hold a borrow under -mm=own | signature pass | all | global_borrowed_result, global_borrowed_temporary, global_chain_other_global, global_concat_borrowed, immortal_region_call |
| 4 | 'X' borrows the result of 'X' and cannot be stored, returned or captured | inference | missing Release@22:25 | lent_param_result_try, lent_result_freed_in_try, optional_record_field_kept, value_record_field_written |
| 4 | a @weak field needs a class type | MLIRGen | all | weak_field_array, weak_field_generic, weak_field_union, weak_field_value |
| 4 | a value that borrows 'X' is used here after 'X' is released or overwritten | MLIRGen, inference | all | global_let_destructure, global_let_holder, global_let_holder_static, global_record |
| 3 | 'X' applies only to a field of a class | MLIRGen | all | weak_field_local, weak_field_param, weak_field_static |
| 3 | 'X' takes a second reference; -mm=own cannot prove a move or a borrow here yet | inference, signature pass | missing Release@12:19 | borrow_finally_local, closure_reassigned_captured_call, unknown_producer |
| 3 | a closure that escapes owns what it captures, but -mm=own cannot move 'X' into it: its value is the caller's | inference | missing Release@18:15 Release@19:18 | back_reference_captures, closure_escape_param, closure_param_returned_borrow |
| 3 | a value that borrows its generator's arguments cannot be stored, returned or captured | MLIRGen, inference | missing Retain@2:1 | generator_bounded_escapes, generator_keeps_bounded, generator_this_param_returned |
| 3 | a value that borrows the object the @weak field 'X' refers to cannot be stored, returned or captured | MLIRGen, inference | all | weak_field_captured, weak_field_returned, weak_field_stored |
| 3 | a value that borrows the result of 'X' cannot be stored, returned or captured | inference | missing Release@19:99 Release@36:11 | borrowing_record_stored, interface_fn_field_unknown, value_record_stored |
| 3 | the value read from 'X' is kept where its end at an assignment of 'X' cannot be checked; -mm=own cannot prove it outlives the global's value | inference | missing Release@25:5 Retain@25:5 | global_kept_field, global_kept_typeof, param_kept_not_owned |
| 2 | 'X' borrows 'X', which it captures, but runs here after 'X' is released | inference | missing ReleaseSlot@10:9 ReleaseSlot@6:17 Retain@10:9 RetainSlot@7:9 | closure_outlives_cell, closure_upcast_const_released |
| 2 | 'X' cannot be seen as 'X': its field 'X' is @weak | MLIRGen | all | weak_field_interface, weak_field_object_type |
| 2 | 'X' is a @weak field and 'X' may free objects; the call could free the object it runs on | inference | all | weak_field_arg_drops, weak_field_call_drops |
| 2 | 'X' is used here after the value it borrows is released or overwritten | inference | missing Release@10:16 Retain@2:1 | generator_outlives_arg, generator_place_overwritten |
| 2 | 'X' of 'X' names 'X', but it neither makes a generator whose state borrows its arguments nor returns one | signature pass | missing Release@20:12 Release@24:15 Release@9:35 ReleaseSlot@25:5 ... | borrows_mixed_return, borrows_not_generator |
| 2 | -mm=own cannot make a WeakRef to a 'X' in a program that shares what may hold one with another thread: a weak count is not atomic | signature pass | all | weak_field_thread, weakref_thread |
| 2 | -mm=own: 'X' cannot hold 'X' (its 'X'): an element has to be a value, a string, an any or a Shared<T> handle; use 'X' | MLIRGen | missing Release@12:17 Release@13:5 ReleaseSlot@12:5 Retain@12:17 ... | shared_elements_inferred, shared_elements_object |
| 2 | a value is used here after the value it borrows is released or overwritten | inference | missing Release@17:15 Retain@5:1 Retain@9:1 | generator_keeps_bounded_outlives, generator_method_reassigned |
| 2 | a value that borrows the object a WeakRef refers to is used here after it may be released or overwritten | inference | all | weakref_after_call, weakref_after_release |
| 2 | a value that borrows what it holds and owns nothing (a tuple that holds a borrow) meets a value that owns a block here; -mm=own cannot release them alike | inference | missing Retain@4:57 | conditional_value_records_mixed, value_record_mixed_local |
| 2 | the @weak field 'X' cannot own a new object; it would be freed at once | inference | all | weak_field_fresh, weak_field_fresh_conditional |
| 1 | 'X' borrows 'X' and cannot be assigned; -mm=own cannot prove that yet | inference | all | field_let_assigned |
| 1 | 'X' borrows 'the generator's source' but is used here after 'the generator's source' is released or overwritten | inference | missing Release@5:5 Retain@9:3819 | generator_map_outlives |
| 1 | 'X' borrows a call's result but is used here after it may be released or overwritten | inference | missing Release@14:35 Release@15:30 ReleaseSlot@10:63 ReleaseSlot@13:83 ... | interface_member_any |
| 1 | 'X' borrows a captured variable but is used here after it may be released or overwritten | inference | missing Release@17:31 Release@17:43 Release@21:15 Release@22:24 ... | borrowing_record_cell |
| 1 | 'X' borrows a temporary and cannot be stored, returned or captured | inference | all | destructured_field_returned |
| 1 | 'X' borrows the object a WeakRef refers to and cannot be stored, returned or captured | inference | all | weakref_returned |
| 1 | 'X' borrows the object a WeakRef refers to but is used here after it may be released or overwritten | inference | all | weakref_local_reassigned |
| 1 | 'X' cannot be on an abstract field: it has no storage of its own | MLIRGen | all | weak_field_abstract |
| 1 | 'X' cannot say both 'X' and 'X': its caller owns a result that borrows, and nothing of one it is lent | signature pass | all | lends_and_borrows |
| 1 | 'X' has the result type 'X', but its body returns something else than the object it is called on, on some path; -mm=own takes 'X' for that object | signature pass | all | this_result_other |
| 1 | 'X' is a captured parameter and cannot be assigned under -mm=own: its value is the caller's | inference | missing Release@16:15 Release@8:15 RetainSlot@7:22 | closure_assigns_param |
| 1 | 'X' is a parameter and cannot be assigned under -mm=own yet | inference | missing Release@14:15 Release@8:15 RetainSlot@7:21 | closure_param_assigned |
| 1 | 'X' is a parameter, returned here, but -mm=own cannot tell the callers of this function expression that the result borrows it | inference | missing Retain@8:18 | function_expression_name |
| 1 | 'X' is lent to 'X', which may run a closure that gives 'X' a new value; -mm=own cannot prove it outlives the call | inference | missing ReleaseSlot@11:9 RetainSlot@11:20 | callback_assigns_receiver |
| 1 | 'X' is moved here while 'X' borrows it; a borrowed value cannot be moved | inference | all | let_borrows_local_moved |
| 1 | 'X' is read through an interface, and 'X' fills it with a getter, whose new value -mm=own frees only where it is read: it cannot be returned, kept or outlive its block; read the field where it is used | inference | all | getter_read_returned |
| 1 | 'X' keeps 'X' for good, but -mm=own cannot make every caller make it immortal: the function is called through a value | signature pass | missing Retain@4:5 | keeper_called_through_value |
| 1 | 'X' keeps 'X' for good, but -mm=own cannot tell its callers in other modules; 'X' would say it in its signature | signature pass | missing Retain@4:5 | keeper_exported |
| 1 | 'X' names 'X', which is not a parameter of this function | MLIRGen | all | marker_unknown_param |
| 1 | 'X' of 'X' names 'X', 'X', but its body returns a borrow of 'X' | signature pass | all | lends_two_params |
| 1 | 'X' of 'X' names 'X', but a method's 'X' can name only its first N arguments, the receiver among them | MLIRGen | all | lends_index_64 |
| 1 | 'X' of 'X' names 'X', but its body does not return a borrow of it | signature pass | all | lends_not_borrow |
| 1 | 'X' of 'X' names 'X', but its body keeps 'X' | signature pass | all | keeps_mismatch |
| 1 | 'X' of 'X' names 'X', but its body keeps 'X', 'X' | signature pass | missing Retain@5:1 Retain@9:1 | generator_keeps_missing |
| 1 | 'X' of 'X' names 'X', but its body keeps for good 'X' | signature pass | missing Retain@3:5 | keeper_declared |
| 1 | 'X' of 'X' names 'X', but its body returns a borrow of 'X' | signature pass | all | lends_mismatch |
| 1 | 'X' of 'X' says its result is a borrowing record, but no 'X' names what it borrows | signature pass | missing Release@17:15 Release@18:15 Release@19:11 | record_without_lends |
| 1 | 'X' of 'X' says its result is a record that borrows 'X', but its body returns a borrow of it as it is | signature pass | missing Release@14:15 | record_not_record |
| 1 | 'X' of a value this function does not own: under -mm=own only a local or a field that owns its value can be deleted | MLIRGen | missing Release@10:15 Release@12:5 Retain@12:5 Retain@3:1 | delete_param |
| 1 | 'X' overrides 'X', and has to say the same 'X', 'X', 'X' and 'X' | signature pass | all | marker_override |
| 1 | 'X' owns nothing under -mm=own (it is declared without a value, or in a catch or finally clause), so it cannot be given a new value here | inference | missing ReleaseSlot@11:17 ReleaseSlot@13:9 ReleaseSlot@17:1192 ReleaseSlot@17:993 ... | catch_let_without_value |
| 1 | 'X' returns a record that borrows 'X', 'X', which another module can learn only from 'X' beside its 'X' | signature pass | all | record_exported_unsaid |
| 1 | 'X' returns a tuple that borrows 'X' and owns nothing, which -mm=own cannot tell another module yet | signature pass | all | value_export_borrowing |
| 1 | 'X' would give an element of type 'X' a second owner, which -mm=own cannot do; hold the elements as 'X' | inference | missing ReleaseSlot@11:9 ReleaseSlot@12:9 RetainSlot@11:20 RetainSlot@12:20 | shares_elements_called |
| 1 | -mm=own cannot make the value kept in 'X' immortal here: it is not made here, nor a parameter | signature pass | missing Retain@4:5 | keeper_unknown_value |
| 1 | WeakRef needs a class object | MLIRGen | all | weakref_not_class |
| 1 | a Shared<Node> in a union with 'X', which -mm=own does not count, is not supported | inference | all | shared_union_owned |
| 1 | a closure that escapes owns what it captures, but -mm=own cannot move this variable into it: it is captured from an enclosing function | inference | missing Release@10:15 Release@9:15 | closure_escape_inherited |
| 1 | a method read through an interface cannot be stored or returned under -mm=own yet: call it where it is read, or take the method from the class | inference | missing Release@19:15 | interface_method_value_returned |
| 1 | a value is merged from several branches (`X`, `X`, `X`, `X`, a loop); -mm=own cannot prove which one owns it yet | inference | all | merged_result |
| 1 | a value takes a second reference; -mm=own cannot prove a move or a borrow here yet | inference, signature pass | missing Release@14:25 Retain@14:25 | parameter_let_stored |
| 1 | a value that borrows a captured variable cannot be stored, returned or captured | inference | all | captured_returned |
| 1 | a value that borrows a field is used here after it may be released or overwritten | MLIRGen | missing Release@8:15 Retain@8:15 | field_function_reassigned |
| 1 | a value that borrows an element is used here after it may be released or overwritten | inference | missing Release@11:19 ReleaseSlot@17:17 ReleaseSlot@20:5 Retain@20:5 ... | alias_read_popped |
| 1 | a value that borrows the generator's argument cannot be stored, returned or captured | MLIRGen, inference | missing ReleaseSlot@8:5 Retain@2:1 Retain@3:5 RetainSlot@8:16 | generator_yields_borrow |
| 1 | a value that borrows the object a WeakRef refers to cannot be stored, returned or captured | MLIRGen, inference | all | weakref_stored |
| 1 | a value that borrows the object the @weak field 'X' refers to is used here after it may be released or overwritten | inference | all | weak_field_held |
| 1 | a view of an array borrows its elements, but something that may free one runs while the view is still read; read the view first, or copy it | inference | missing Retain@9:15 | view_after_pop |
| 1 | an Opaque only borrows what it points at, and nothing else keeps this object under -mm=own: keep the object in a variable first | inference | all | opaque_temporary |
| 1 | an argument is given to 'X', which keeps it, but -mm=own cannot move it here: this function does not own it | inference | missing Release@21:15 Retain@4:5 | keeper_popped |
| 1 | an element taken out of a rest parameter is the caller's: -mm=own lets a function take one only when it keeps what it takes; read it by its index instead | inference | missing Release@10:18 Release@11:5 Release@6:19 Retain@11:5 | rest_take_dropped |
| 1 | can't resolve name: it | ? | all | marker_identifier_arg |
| 1 | method 'X' returns a borrow ('X', 'X', 'X' or the result type 'X'), but the method of 'X' it overrides does not: under -mm=own a call through 'X' takes the result for its own | MLIRGen | missing Release@16:25 ReleaseSlot@4:5 ReleaseSlot@8:5 Retain@12:1 ... | override_lends |
| 1 | the @weak field 'X' cannot implement an abstract field of a base class | MLIRGen | all | weak_field_abstract_impl |
| 1 | the field 'X' is @weak in 'X', so a redeclaration of it must be @weak as well | MLIRGen | all | weak_field_redeclare |
| 1 | the field 'X' is not @weak in 'X', so a redeclaration of it cannot be @weak | MLIRGen | all | weak_field_redeclare_weak |
| 1 | the initializer of global 'X' gives 'X' a value it keeps, but -mm=own cannot move it there | signature pass | all | global_kept_not_fresh |
| 1 | the initializer of global 'X' takes a second reference; -mm=own cannot prove a move or a borrow here yet | inference, signature pass | missing Release@5:23 Retain@5:23 | shared_literal_borrowed |
| 1 | this function expression keeps 'X' for good, but -mm=own cannot make every caller make it immortal: the function is called through a value | signature pass | missing Retain@9:5 | callback_forwarded_keeps |
