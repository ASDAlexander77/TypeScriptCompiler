// #1494: a parameter property's default value may read the parameters before it, as any parameter's default does
class A {
    constructor(public x: number, public z = x + 1) { }
}

class B {
    z: number;
    constructor(x: number, public w = x + 1) { this.z = w; }
}

class C {
    constructor(public x: number, public y?: number, public z = x + (y ?? 10)) { }
}

class S {
    constructor(public s = "a", public t = s + "b", public u = t.length) { }
}

function main() {
    const a = new A(3);
    assert(a.x == 3 && a.z == 4, "A");
    const a2 = new A(3, 9);
    assert(a2.z == 9, "A given z");

    const b = new B(3);
    assert(b.z == 4 && b.w == 4, "B");

    const c = new C(3);
    assert(c.z == 13, "C without y");
    const c2 = new C(3, 1);
    assert(c2.z == 4, "C with y");

    const s = new S();
    assert(s.s == "a" && s.t == "ab" && s.u == 2, "S");

    print("done.");
}
