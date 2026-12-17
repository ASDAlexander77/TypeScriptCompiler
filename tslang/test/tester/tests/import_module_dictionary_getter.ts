// Another module's getter returns a generic class this module makes no instance of: an interface value's keys are still
// read and written through an `any` (RegExp's groups, #1654)
import { Found } from './import_module_dictionary_getter_lib'

interface Counted {
    n: number;
}

function main() {
    const x: Counted = { n: 1 };
    const a: any = x;
    a["n"] = 7;
    assert(x.n == 7 && a["n"] == 7, "written through the interface");
    assert(new Found(0).groups === undefined, "the getter");
    print("done.");
}

main();
