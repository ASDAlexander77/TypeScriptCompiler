import { numberA, genericA, totalA, makeA } from './export_any_number_a';
import { numberB, genericB, totalB, makeB } from './export_any_number_b';

// Each module converts an `any` holding an object of a class of its own: one module's conversion stood for both, and threw
// for the other's object (#2617)
function main() {
    assert(numberA() == 7);
    assert(numberB() == 700);
    assert(genericA() == 7);
    assert(genericB() == 700);
    assert(totalA() == 7);
    assert(totalB() == 700);

    // of a class this module can't name
    assert(<number>makeA() == 8);
    assert(<number>makeB() == 800);
    print("done.");
}
