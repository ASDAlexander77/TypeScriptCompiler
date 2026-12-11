// -mm=own: a class another module of the program extends stays open (plan own-whole-program-facts Task 4): 'Wide'
// overrides 'area' to free 'inner', which 'describe' borrows across the call - counted, so it prints gc's 4.
import { Inner, Outer } from "./own_program_extended_lib";

class Wide extends Outer {
    area(): number { this.inner = new Inner(9); return 1; }
}

function main() {
    print(new Wide().describe());
    print("done.");
}
