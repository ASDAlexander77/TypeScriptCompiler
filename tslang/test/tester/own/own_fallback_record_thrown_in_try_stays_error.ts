// -mm=own --own-fallback=count keeps it an error: a record that borrows `o` thrown in a function with a `try` goes with
// the exception, which no frame's release gives back (counted as rc's, each throw's record leaked when looped).
class C {
    constructor(public x: number) {}
}

function f(i: number) {
    let s: number = 0;
    let o = new C(i);
    const h = { inner: o };
    o = new C(1);
    try {
        if (i % 2 == 0) throw h;
        s += h.inner.x;
    } catch (e) {
        s += 1;
    }

    return s + o.x;
}

function main() {
    print(f(1));
}
