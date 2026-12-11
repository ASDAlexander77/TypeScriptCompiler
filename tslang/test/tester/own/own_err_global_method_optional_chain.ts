// #1252: `G?.m()` of an `m` that gives `G` a new value and then reads `this` - the global's old value. Plain
// -mm=own refuses it as it refuses `G.m()`; with --own-fallback=count the read is counted across the call.
// `junk` allocates right after `G` is replaced, so a freed block would be reused at once.
class C {
    v: number[] = [];
    constructor(public x: number) {
        for (let k = 0; k < 200; k++) this.v.push(k);
    }
    m() {
        G = new C(this.x + 1);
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

function main() {
    let t = 0;
    for (let i = 0; i < 100; i++) t += G?.m() ?? 0;
    assert(t == 25050);
    print("done.");
}
