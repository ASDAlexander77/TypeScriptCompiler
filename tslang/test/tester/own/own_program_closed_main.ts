// -mm=own: a class no module of the program extends is closed in a program build (plan own-whole-program-facts
// Task 4): 'describe' in own_program_closed_lib.ts counts nothing across 'this.area()'.
import { Outer } from "./own_program_closed_lib";

function main() {
    print(new Outer().describe());
    print("done.");
}
