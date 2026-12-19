// a method of an object literal reads and writes an accessor of the literal through `this`, written before it (#1931)
function main() {
    const w = { c: 100, get f() { return this.c * 2; }, show() { return this.f; } };
    assert(w.show() == 200, "this.f in a method");

    const v = {
        c: 1,
        get f() { return this.c * 2; },
        set f(x: number) { this.c = x / 2; },
        bump() { this.f = this.f + 10; return this.c; }
    };
    assert(v.bump() == 6 && v.f == 12, "this.f written in a method");

    print("done.");
}
