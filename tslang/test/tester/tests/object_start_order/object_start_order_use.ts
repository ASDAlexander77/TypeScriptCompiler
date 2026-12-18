// Compiled into an object of its own (--emit=obj) and linked before the module it imports, its top-level code ran
// first: CALLED and NAMES were not made yet, and it read 0 for both.
import { TEXELS, CALLED, NAMES } from "./object_start_order_core";

const STRIP = TEXELS * 16;
const FROM_CALLED = CALLED * 16;
const COUNT = NAMES.length;

export function check() {
    assert(STRIP == 1536);
    assert(FROM_CALLED == 3072);
    assert(COUNT == 3);
}
