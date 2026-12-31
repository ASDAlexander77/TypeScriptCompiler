// A parameter that is an integer, `a: int` or `a = 1` (the literal is an int), stays one whatever a call gives it: a `number` is
// made an integer there, with a warning (USER RULING 2026-12-31, #2911; test-compile-integer-literal-truncation-imported_parameter reads the warning)
function byDefault(a = 1) { return a; }
function written(a: int) { return a; }
function ofAnother(n = 1, k = n) { return n * 10 + k; }
function ofLength(xs: number[], end = xs.length) { return end; }

// (lengths are counted in 64 bits on WebAssembly: a wider integer, and no fraction)
function fromEnd(xs: number[], start = 0) {
    if (start < 0) {
        start = start + xs.length;
    }

    return xs[start];
}

function wider(v: s64, k = 0) {
    k = v;
    return k;
}

class C {
    constructor(public q = 1) {}
    m(d = 0) { return d; }
    static s(d = 0) { return d; }
}

class D extends C {
    m(d = 0) { return d + 1; }
}

function main() {
    const half: number = 2.5;
    assert(byDefault() == 1 && byDefault(3) == 3 && byDefault(half) == 2, "a default");
    assert(written(4) == 4 && written(half) == 2 && written(-half) == -2, "written");
    assert(ofAnother() == 11 && ofAnother(half) == 22 && ofAnother(1, half) == 12, "another parameter's");
    assert(ofLength([1, 2]) == 2 && ofLength([1, 2], half / 2) == 1, "a length");
    assert(fromEnd([1, 2, 3], -1) == 3 && fromEnd([1, 2, 3]) == 1 && wider(7) == 7, "a wider integer stored in one");
    const c = new C(half);
    const d = new D();
    assert(c.q == 2 && c.m(half) == 2 && C.s(half) == 2 && d.m(half) == 3, "a class's");
    const o = { t(d = 0) { return d; } };
    const w = (d = 0) => d;
    assert(o.t(half) == 2 && w(half) == 2, "an object's, a closure's");
    print("done.");
}
