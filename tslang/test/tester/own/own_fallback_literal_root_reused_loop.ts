// -mm=own --own-fallback=count: an object literal moved into another literal, an array or a callee
// that keeps it, and used again after it, is counted as rc counts it. Its block is made by a `new`
// cast to the object, and the cast carries the owned mark: rc writes that block's count as one, as a
// class object's (bornRoot). Each value is read after churn() has reused anything freed too early.
class C {
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }
}

function churn() {
    const junk: C[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new C(999));
    }
}

interface Shape {
    area(): number;
}

class K {
    items: { n: number, items: number[] }[] = [];

    keep(o: { n: number, items: number[] }) {
        this.items.push(o);
    }
}

// an inner block's record holds it, and dies first; then returned
function make(i: number) {
    const o = { n: i, c: new C(i) };
    {
        const h = { inner: o };
        if (h.inner.n != i) print("bad h");
    }

    churn();
    return o;
}

function round(i: number) {
    let s = 0;

    // into another literal
    const o = { n: i, items: [i] };
    const h = { inner: o };
    churn();
    s += o.n + h.inner.items[0];

    // into an array, twice
    const d = [o, o];
    churn();
    s += d[0].n + d[1].items[0];

    // through an interface
    const sq = { w: i, area() { return this.w; } };
    const shapes: Shape[] = [<Shape>sq];
    churn();
    s += shapes[0].area() + sq.area();

    // kept by a method
    const o2 = { n: i, items: [i] };
    const k = new K();
    k.keep(o2);
    churn();
    s += o2.n + k.items[0].items[0];

    // a `let` given a second literal after the move
    let o3 = { n: i, items: [i] };
    const h3 = { inner: o3 };
    o3 = { n: 1, items: [1] };
    churn();
    s += o3.n + h3.inner.items[0];

    // returned after an inner record held it
    const r = make(i);
    churn();
    s += r.c.v[0] - r.n;

    return s + thrown(i);
}

// a throw after the move (in a function of its own: in one with a `try`, the `let` given a second
// literal above stays an error, as a class object's does - most repairs leave a function with a `try`)
function thrown(i: number) {
    let s = 0;
    const o4 = { n: i, c: new C(i) };
    try {
        const h4 = { inner: o4 };
        if (i % 3 == 0) throw new C(1);
        s += h4.inner.c.x;
    } catch (e) {
        s += 1;
    }

    churn();
    s += o4.c.v[0];
    return s;
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += round(i);
    }

    print(total);
}
