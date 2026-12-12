// A method of an object literal taken as a value (`o.len`) holds the literal, as a class object's method
// does: under rc the literal is counted by the method value, so it outlives the function that made it.
// Returned straight, returned by a callee given the literal for an object type, kept in a global. Other
// literals are made and dropped in between, so a literal freed too early is read after reuse. A method
// stored into a field of its own literal holds it weakly, as a class object's does: no cycle.
class Box {
    constructor(public v: number) {}
}

function churn() {
    let s: number = 0;
    for (let j = 0; j < 64; j++) {
        const q = { a: j as number, b: new Box(999), f(): number { return this.a; } };
        s += q.f();
    }
    return s;
}

function direct(i: number) {
    const o = { x: i as number, b: new Box(i), len(): number { return this.x * 10 + this.b.v; } };
    const g: () => number = o.len;
    return g;
}

function pick(o: { x: number; len: () => number }) {
    return o.len;
}

function picked(i: number) {
    const o = { x: i as number, len(): number { return this.x * 100; } };
    return pick(o);
}

let saved: (() => number) | null = null;

function kept(i: number) {
    const o = { x: i as number, s: "v" + i, len(): number { return this.x + this.s.length; } };
    saved = o.len;
}

type Self = { x: number; fn: (() => number) | null; len(): number };

function selfStored(i: number) {
    const o: Self = { x: i as number, fn: null, len(): number { return this.x; } };
    o.fn = o.len;
    return o.fn!();
}

function main() {
    let sum: number = 0;
    for (let i = 0; i < 200; i++) {
        const f = direct(7);
        const g = picked(8);
        kept(9);
        churn();
        sum += f() + g() + saved!() + selfStored(5);
    }

    assert(sum == 200 * (77 + 800 + 11 + 5), "sum");
    print("done.");
}
