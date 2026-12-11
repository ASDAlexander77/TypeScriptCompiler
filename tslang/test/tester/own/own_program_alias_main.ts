// -mm=own: a class extended through an alias of it (`const B = Outer`) is seen as extended: the count in
// own_program_extended_lib.ts stays (plan own-whole-program-facts Task 4, Review Focus).
import { Inner, Outer } from "./own_program_extended_lib";
const B = Outer;
class Wide extends B {
    area(): number { this.inner = new Inner(9); return 1; }
}
function main() { print(new Wide().describe()); print("done."); }
