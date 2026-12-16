// #1542: a module's own names are its own, whatever a module it imports declares, exported or not
import { used, callHidden } from './export_own_names'

const x: string[] = ["mine"];
function name(priv: number) { return priv * 3; }
class Kind { w = 2; x = 4; twice() { return this.x * 2; } }
interface Shape { z: string; name: number }
type Text = string;
enum Colour { Blue = 3 }
const priv = "p";
function hidden() { return 4; }
function deep() { return 8; }

function shadow() {
    const x = 10;
    const inner = (name: number) => name + x;
    return inner(5);
}

function objects() {
    const x = 4;
    const o = { x, priv, name: 6, hidden: 9 };
    assert(o.x == 4 && o.priv == "p" && o.name == 6 && o.hidden == 9, "members keep their names");
    const { name, priv: other } = o;
    assert(name == 6 && other == "p", "a pattern");
    let deep = 0;
    ({ name: deep } = { name: 12 });
    assert(deep == 12, "an assignment pattern");
    const s: Shape = { z: "s", name: 1 };
    return s.z + s.name;
}

function main() {
    assert(x[0] == "mine" && x.length == 1 && used == 5, "a const");
    assert(name(2) == 6 && hidden() == 4 && deep() == 8, "functions");
    const k = new Kind();
    assert(k.w == 2 && k.twice() == 8, "a class");
    const t: Text = "t";
    assert(t == "t" && Colour.Blue == 3 && priv == "p", "types, an enum");
    assert(shadow() == 15 && objects() == "s1", "locals and members");
    assert(callHidden() == "hidden1112lib1", "the module's own are its own");
    print("done.");
}
