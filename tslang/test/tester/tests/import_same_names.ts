// two modules of one library, or of one program, that export the same names (#1577)
import { name, both, Kind, Box, size } from './export_same_names'
import * as b from './export_same_names_b'

let hidden = 100;
class Derived extends Kind { hello(): string { return "derived " + super.hello(); } }

function main() {
    assert(name() == "a2" && b.name() == "b!" && both() == "a3b!!", "functions");
    assert(hidden == 100 && name() == "a4", "private names");
    assert(new Kind().hello() == "kind a" && new b.Kind().hello() == "kind bx", "classes");
    assert(new Derived().hello() == "derived kind a", "a subclass");
    assert(new Box<number>(5).get() == 5 && new b.Box<string>("s").count() == 2, "generic classes");
    assert(size == 10 && b.size == 20, "constants");
    print("done.");
}
