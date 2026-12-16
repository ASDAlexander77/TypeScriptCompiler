// #1577: names of other modules given on by a module that declares nothing, and what a class is called when shown
import { count, Pt, origin, apply, Pair, Color, Deep, nameOfOne, KindOfOne, defaultOfTwo, two } from './module_names/index'
import * as all from './module_names/index'
import './module_names/one/extra'

let hidden = 1;
function helper(): string { return "mine"; }
class K { }

function main() {
    assert(helper() == "mine" && hidden == 1, "this module's own names");
    assert(count() == 10 && all.count() == 11 && hidden == 1, "the other's private names");
    assert(Pt.add(origin(), new Pt(2)).x == 3 && new all.Pt(5).x == 5, "a value class");
    assert(apply((x) => x * 2, 4) == 8, "an interface of one signature");
    const p: Pair<number> = { a: 1, b: 2 };
    const q: all.Pair<string> = { a: "a", b: "b" };
    assert(p.a + p.b == 3 && q.a + q.b == "ab", "a generic alias");
    assert(Color.Blue == 4 && all.Color.Red == 3, "an enum");
    assert(Deep.depth == 7 && new all.Deep.In().v == 8, "a namespace");
    assert(nameOfOne() == "one" && new KindOfOne().hello() == "kind one", "renamed");
    assert(defaultOfTwo() == "default two", "a default export renamed");
    assert(two.name() == "two" && all.two.name() == "two", "a module as a name");
    const k: any = new K();
    assert(k instanceof K, "instanceof");
    print("done.");
}
