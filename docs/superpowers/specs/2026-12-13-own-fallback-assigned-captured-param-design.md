# `--own-fallback=count`: a captured parameter that is assigned

Status: design, for approval. Date: 2026-12-13.

## Intent

`-mm=own --own-fallback=count` leaves each refusal of `-mm=own` to `-mm=rc`'s counting (USER RULING 2026-12-09). It
still refuses a parameter a closure captures when the function or the closure assigns it:
- "'c' is a captured parameter and cannot be assigned under -mm=own: its value is the caller's";
- with it, "'c' is a parameter and cannot be assigned under -mm=own yet".

This is the "a cell whose value is the caller's" item left over from the closures family. It refuses four programs:
- `tests/00param_assigned_owned` (rc's #512 test);
- `tests/15references`;
- `tests/15references_capture`;
- `own/own_err_closure_param_assigned`.

## Today

- **Under rc:** a captured parameter is copied into an owned captured local. The local takes a count of the caller's
  value on entry (`ts.RetainSlot`). The assignment releases that count (`ts.ReleaseSlot`) and stores the new value, and
  the cell's last release frees what it then holds.
- **Under own:** the parameter's own slot is the cell (`ts.Param` with `captured = true`), with no count. Its
  `ts.ReleaseCell` is marked `OWN_CELL_BORROWS`, so it frees the cell alone and never the value. An assignment would
  free the caller's value, so `decideEscaping`'s parameter-cell walk (OwnershipInferenceClosures.cpp,
  `reportCapturedParamAssigned`) and the assigned-parameter check (`assignsParameter`, OwnershipInferencePass.cpp)
  refuse it.
- **Not captured:** an assigned parameter already compiles with the flag. The callee takes its parameter over, and the
  caller counts its later use.

## Design (one sensible way: rc's)

With the flag, such a cell gets rc's form:

1. **A counted `ts.RetainSlot` of the cell** (`__own_counted`), inserted right after the cell is made. This is the
   cell's own count of the caller's value, as under rc.
2. **Its `ts.ReleaseCell`s are not marked `OWN_CELL_BORROWS`.** The cell's last release frees what it holds, as an
   owning cell's does.
3. **The assignment** (`ts.ReleaseSlot` and the store, in the function, or a closure that assigns the capture,
   `OWN_ASSIGNS_CAPTURES`) is left as it is: it gives back the cell's count of the old value and stores the new one.
   Neither check reports it.
4. **The warning:** "-mm=own counts this object here (--own-fallback=count): a captured parameter that is assigned
   holds a count of its value".

The caller keeps owning its argument; nothing changes on its side. Plain `-mm=own` is unchanged.

**Why not the other ways:** having the callee take the parameter over (the uncaptured path) would also change every
caller's facts, and the cell would still need an owning release. rc's count local to the cell is smaller and is what
rc does.

## Tests

- `own/own_fallback_assigned_captured_param_loop.ts`, under rc and the flag. Shapes:
  - assigned in the function after the closure is made;
  - assigned inside the closure;
  - assigned on one path only;
  - assigned and then the closure escapes (pushed to a global array, called later);
  - a string parameter;
  - a throw after the assignment.

  Each read is after a `churn()`. Memory must be flat against rc at 40000 and 400000 rounds.
- The four programs compile with the flag and print rc's output. `own_err_closure_param_assigned` joins
  `fallback_general_test`'s run list.
- The full gate. The PR opens after the targeted tests pass.
