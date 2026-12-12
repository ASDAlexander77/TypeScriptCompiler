// -mm=own rejects: `G` borrows the result `g1` lends from the parameter `p6`, which `g4` gives away after. With
// --own-fallback=count it is held in a hidden local given back at each way out, the `try`'s too: rc's 2 (before, the
// `try` kept the error; earlier, checking whether something may free it after the call took the parameter's read
// for a field's, and the compiler crashed: mm_fuzz --classes --own-fallback 777290).
class V { x: number; constructor(x: number) { this.x = x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
class K {
    n: N = mk(1);
    arr: N[] = [mk(2), mk(3)];
    first(): N { return this.arr[0]; }
    head(): N { return this.n; }
}
let G: N = mk(6);
function g1(p2: N, p3: N): N {
    return p2;
}
function g4(p5: K, p6: N): N {
    G = g1(p6, p6);
    if (p5.first().v.x > 9) {
        try {
            const n10 = p5.head();
        } finally {
        }
    }
    p6 = p5.arr[0];
    return p6;
}

function main() {
    print(g4(new K(), mk(4)).v.x);
}
