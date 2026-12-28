import { nameA, genericNameA } from './export_any_interface_a';
import { nameB, genericNameB } from './export_any_interface_b';

// `any` to an interface asks the classes a module knows: each module's own function, and each generic's that calls it (#2617)
function main() {
    assert(nameA() == "A1");
    assert(nameB() == "B1");
    assert(genericNameA() == "A2");
    assert(genericNameB() == "B2");
    print("done.");
}
