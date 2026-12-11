// -mm=own: a program whose imports lead back to it is not closed (plan own-whole-program-facts Task 4, Review
// Focus): 'describe' in own_program_cycle_closed_lib.ts keeps its count.
import { Outer } from "./own_program_cycle_closed_lib";
export const tag = "";

function main() {
    print(new Outer().describe());
    print("done.");
}
