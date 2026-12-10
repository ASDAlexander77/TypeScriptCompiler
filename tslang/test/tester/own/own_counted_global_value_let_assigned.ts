// -mm=own: a `let` that owns a value it made (`new K()`) and is then given a global's (`k = G`) reads what the global
// holds. `const n = k.arr[0]; G.swapIn(); n.x` is a read of the global's element past a call that frees it, counted as
// the same read through `let k = G` is (USER RULING 11-27). It was taken for a read of the `let`'s own value alone and
// read freed memory (mm_fuzz --classes 760009).
class N { x: number; constructor(x: number) { this.x = x; } }
class K {
    arr: N[] = [new N(3)];
    swapIn() {
        this.arr = [new N(4)];
        // the freed element's memory is given to others
        const junk: N[] = [];
        for (let i = 0; i < 64; i++) { junk.push(new N(777)); }
    }
}

const G = new K();
let g: K = new K();

function main() {
    let s: number = 0;
    for (let i = 0; i < 3; i++) {
        let k: K = new K();
        k = G;
        const n = k.arr[0];
        G.swapIn();
        s += n.x;
    }

    let m: K = new K();
    m = g;
    const e = m.arr[0];
    g.swapIn();
    s += e.x;

    assert(s == 3 + 4 + 4 + 3, "the elements read before swapIn");
    print(s);
}
