// A field read held across an overwrite of that field inside a `try` (#1266): plain own counts it (a warning),
// and its release on the way out of the `try` went into a block put before the `catch`'s landing pad, which
// lowering refused ("first operation in unwind destination should be a llvm.landingpad"). The way out by an
// exception is left to the unwind releases, which give the count back after a landing pad of their own: a
// call that throws while the read is held frees it once. Every model runs it.
class V {
    constructor(public x: number, public s: string) {
        if (x < 0) throw new V(1, "err");
    }
}

class H {
    f: V;
    constructor(i: number) {
        this.f = new V(i, "h" + i);
    }
}

function step(i: number): number {
    const h = new H(i);
    let r: number = 0;
    try {
        const n = h.f;
        h.f = new V(i % 2 == 0 ? i : -1, "n" + i);
        r += n.x + n.s.length;
    } catch (e) {
        r += 1000;
    }
    return r + h.f.x;
}

function nested(i: number): number {
    const h = new H(i);
    let r: number = 0;
    try {
        try {
            const n = h.f;
            h.f = new V(i % 3 == 0 ? -1 : i, "m" + i);
            r += n.x;
        } finally {
            r += 1;
        }
    } catch (e) {
        r += 100;
    }
    return r + h.f.x;
}

function main() {
    const h = new H(7);
    try {
        const n = h.f;
        h.f = new V(5, "five");
        assert(n.x == 7, "n");
    } catch (e) {
        assert(false, "no throw");
    }
    assert(h.f.x == 5, "h.f");

    let t: number = 0;
    for (let i = 0; i < 200; i++) {
        t += step(i) + nested(i);
    }


    assert(t == 170212, "t");
    print("done.");
}
