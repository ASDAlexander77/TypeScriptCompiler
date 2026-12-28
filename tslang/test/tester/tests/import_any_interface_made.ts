import { Named } from './export_any_interface_generic';
import { makeItemA } from './export_any_interface_a';
import { makeItemB } from './export_any_interface_b';

// an object of a class the other module does not export, cast to an interface here: this did not link (#2617)
function main() {
    const a = makeItemA();
    assert((<Named>a).name() == "A3");
    const b = makeItemB();
    assert((<Named>b).name() == "B3");
    print("done.");
}
