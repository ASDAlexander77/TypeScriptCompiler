// #1252: an interface's `G.m()` (`G: I`), and `H?.m()` (`H: I | null`), of an `m` that gives the global a new
// value and then reads `this` - the global's old value. Plain -mm=own refuses them as it refuses a class's
// `G.m()`; with --own-fallback=count each read is counted across the call.
interface I {
    m(): number;
}

class C implements I {
    v: number[] = [];
    constructor(public x: number) {
        for (let k = 0; k < 200; k++) this.v.push(k);
    }
    m() {
        G = new C(this.x + 1);
        H = new C(this.x + 1);
        junk();
        return this.x + this.v.length;
    }
}

function junk() {
    let s = 0;
    for (let j = 0; j < 4; j++) {
        const q = new C(-1000);
        s += q.v.length;
    }
    return s;
}

let G: I = new C(1);
let H: I | null = new C(1);

function main() {
    let t = 0;
    for (let i = 0; i < 100; i++) t += G.m();
    let u = 0;
    for (let i = 0; i < 100; i++) u += H?.m() ?? 0;
    assert(t == 25050 && u == 35050);
    print("done.");
}
