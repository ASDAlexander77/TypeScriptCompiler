// `.bind` of a method value (#2019): `m.times.bind(m)` is the method bound to m; bound to another object, its `this` is
// that one. It was "Can't resolve property 'bind'".
class M {
    f = 2;
    times(x: number) {
        return x * this.f;
    }
}

function main() {
    const m = new M();
    const t = m.times.bind(m);
    assert(t(3) == 6, "bound to its own object");

    const other = new M();
    other.f = 10;
    const u = m.times.bind(other);
    assert(u(3) == 30, "bound to another object");

    m.f = 4;
    assert(t(1) == 4, "this is the object, not a copy");
    print("done.");
}
