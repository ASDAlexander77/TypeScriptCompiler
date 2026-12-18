// an object literal's accessors fill an interface's field: a read calls the getter, a write the setter (#1884)
interface Temp { c: number; readonly f: number }
interface Celsius { c: number; f: number; show(): number }

function mk(): Temp {
    return { c: 100, get f() { return this.c * 1.8 + 32; } };
}

function main() {
    const t: Temp = { c: 100, get f() { return this.c * 1.8 + 32; } };
    assert(t.f == 212, "getter through the interface");
    t.c = 0;
    assert(t.f == 32, "getter sees the field written");

    const m = mk();
    m.c = 10;
    assert(m.f == 50, "returned as the interface");

    const w: Celsius = {
        c: 0,
        get f() { return this.c * 1.8 + 32; },
        set f(v: number) { this.c = (v - 32) / 1.8; },
        show() { return this.c; }
    };
    w.f = 212;
    assert(w.c == 100 && w.f == 212 && w.show() == 100, "setter through the interface");

    print("done.");
}
