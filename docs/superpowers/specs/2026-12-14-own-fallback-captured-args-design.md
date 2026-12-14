# --own-fallback=count: arguments a callee captures (#1373) — design

Approved 2026-12-14.

## Why
#1371 made `dropsChain` treat a call as able to free what is under a local stored into a closure's capture box in the
same function. When a helper makes the closure (`makeDrainer(k13)` returns `() => k.drain()`), the box is in the
helper. The flag counts that capture there ("cannot move 'k' into it: its value is the caller's"), the caller's
object is shared with the closure from then on, and the caller can't see it. A `for...of` element of `k13.arr`
stayed borrowed across `k12.run()`, which ran the closure and emptied the array (use after free).

## Goals
- Under `--own-fallback=count`, a borrow under an argument a callee may capture is not assumed to survive later calls,
  so it gets its own count, as rc keeps it.
- Plain `-mm=own` is untouched.
- No reading of other functions' bodies in the threaded inference pass (#1301).

## Non-goals
- #1375 (a callee that keeps the argument with no closure, and the caller's counted use after the move): a separate fix.
- Counting less: a borrow under a captured argument is counted even when the closure never runs in the loop.

## Approaches
1. **A fact from the signature pass, pinned on call ops (chosen).** That pass reads every body serially before
   inference and already pins `OWN_PARAMS` on calls the same way.
2. Any local given to any call counts as possibly captured: simpler, but it counts borrows across almost every program
   under the flag.
3. Making a helper that captures a parameter by value own it, so callers move it: changes plain own's rules.

## Design
- `OwnershipSignaturePass::markCapturedArgs`, run last:
  - A parameter is captured when its value (through its slot, loads and casts) or its cell is stored into a closure's
    capture box: a box a `ts.CreateBoundFunction` is made of. A generator's state box only borrows its arguments and
    doesn't count.
  - A parameter is also captured when it's passed to a call that captures that argument. This runs to a fixed point.
  - Merging at calls: the union over the call's callees (with the callback shift). An unknown callee (a function value,
    an open slot) captures every heap argument. An imported function says what it keeps in its signature, so it
    captures nothing here.
  - Written as `OWN_CAPTURED_ARGS_ATTR_NAME` on each call (argument indices), stripped at the end of inference like
    the other call facts.
- Inference: `capturedByClosure`'s once-a-run set (#1371) also takes each argument a call's facts say is captured,
  and each object it is read out of (`makeDrainer(h.k)` shares what is under `h`).

## Left to the builder
The exact walk of parameter values (slot, loads, casts) and the depth limits.
