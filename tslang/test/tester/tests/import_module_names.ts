// #1577: two modules, of files with the same name, export the same names
import first, { name, list, next, Kind, Shape, Box, same } from './module_names/one/index'
import second, * as two from './module_names/two/index'
import { name as otherName, Kind as OtherKind, Shape as OtherShape } from './module_names/two/index'

class Derived extends Kind { hello(): string { return "derived " + super.hello(); } }

function main() {
    assert(name() == "one" && otherName() == "two" && two.name() == "two", "functions");
    assert(list.length == 2 && two.list[0] == "x", "constants");
    assert(next() == 6 && two.next() == 51 && next() == 7, "each module's own variable");
    assert(new Kind().hello() == "kind one" && new OtherKind().hello() == "kind two", "classes");
    assert(new Derived().hello() == "derived kind one", "a subclass");
    const a: Shape = { q: 3 };
    const b: OtherShape = { z: "s" };
    assert(a.q == 3 && b.z == "s", "interfaces");
    assert(new Box<string>("g").get() == "g" && new two.Box<number>(4).size() == 2, "generic classes");
    assert(same(5) == 5 && two.same(5) == "two", "generic functions");
    assert(first() == "default one" && second() == "default two", "default exports");
    print("done.");
}
