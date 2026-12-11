// #1252: a method reached through a global gives the global a new value and then reads `this` - the
// global's old value, which the caller holds across the call (under rc as for a plain `G.m()`): through
// an optional chain (`G?.m()`) and through an interface (`G.m()` with `G: I`, and `H?.m()` with `H: I | null`).
// `junk` allocates right after the global is replaced, so a freed block would be reused at once.
interface I {
    m(): number;
    x: number;
}

class C implements I {
    v: number[] = [];
    constructor(public x: number) {
        for (let k = 0; k < 200; k++) this.v.push(k);
    }
    m() {
        if (this.x > 0) G = new C(this.x + 1);
        if (this.x > 0) H = new C(this.x + 1);
        if (this.x > 0) J = new C(this.x + 1);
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

let G: C | null = new C(1);
let H: I = new C(1);
let J: I | null = new C(1);

function main() {
    let t = 0;
    for (let i = 0; i < 100; i++) t += G?.m() ?? 0;
    assert(t == 25050, "G?.m()");

    let u = 0;
    for (let i = 0; i < 100; i++) u += H.m();
    assert(u == 35050, "H.m()");

    let w = 0;
    for (let i = 0; i < 100; i++) w += J?.m() ?? 0;
    assert(w == 45050, "J?.m()");

    print("done.");
}
