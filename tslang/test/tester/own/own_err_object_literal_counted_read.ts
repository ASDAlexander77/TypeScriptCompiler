class V { x: number; constructor(x: number) { this.x = x; } }
class N { items: V[] = [new V(9)]; }
interface IX { v: V; }
let G: N = new N();
// f frees G.items[0], which the object literal it is given holds: not counted across the call (its uses through
// the literal are f's), refused (found by mm_fuzz.py --deep)
function f(p: IX): number { G.items[0] = new V(2); return p.v.x; }
function main() {
    print(f({ v: G.items[0] }));
}
