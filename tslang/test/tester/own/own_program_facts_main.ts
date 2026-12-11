// -mm=own: the facts of a module the program imports, compiled by the same --emit=exe command
// (own_program_facts_lib.ts): 'width' frees nothing, so 'i' stays a borrow across it, not a count.
// Compiled alone (--emit=mlir-affine), the call may free anything and 'i' is counted.
import { Outer, width } from "./own_program_facts_lib";

function main() {
    const o = new Outer();
    const i = o.inner;      // a borrow of o.inner
    const w = width(o);     // frees nothing: the borrow stays a borrow
    print(i.x + w);
    print("done.");
}
