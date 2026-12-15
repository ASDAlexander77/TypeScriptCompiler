// `[t1, ..., tn] = [e1, ..., en]` as a statement reads every value first, then stores each target: loads, then
// stores, with no array or tuple between them (USER RULING on #1455). Values a target holds move between the targets
// (exchanges); a value of no target is evaluated before any store, in the order written. Under -mm=own the moves are
// accepted, as JavaScript has them; what cannot be done so (a target read by another's place, a hole, a value read
// through a target) is the tuple, as before.

class C {
    constructor(public v: number) {}
}

class H {
    x = new C(1);
    y = new C(2);
}

let order = "";

function mk(tag: string, v: number): C {
    order += tag;
    return new C(v);
}

function num(tag: string, v: number): number {
    order += tag;
    return v;
}

function main() {
    // numbers: each value read, then each stored
    let f = 0, g = 1;
    for (let i = 0; i < 10; i++) [f, g] = [g, f + g];
    assert(f == 55 && g == 89, "fibonacci");

    // a rotation of three locals, and of three fields
    let a = new C(1), b = new C(2), c = new C(3);
    [a, b, c] = [b, c, a];
    assert(a.v == 2 && b.v == 3 && c.v == 1, "rotation of locals");
    const h = new H();
    let z = new C(3);
    [h.x, h.y, z] = [h.y, z, h.x];
    assert(h.x.v == 2 && h.y.v == 3 && z.v == 1, "rotation of fields and a local");

    // a value of no target: evaluated before any store, in the order written; the old value no target takes is dropped
    let x = new C(1), y = new C(2), w = new C(3);
    [x, y, w] = [mk("a", 10), w, mk("b", 20)];
    assert(order == "ab" && x.v == 10 && y.v == 3 && w.v == 20, "values of no target");
    let n1 = 0, n2 = 0;
    [n1, n2] = [num("c", 1), num("d", 2)];
    assert(order == "abcd" && n1 == 1 && n2 == 2, "numbers in order");

    // a target that keeps its own value
    let k = new C(6), m = new C(7);
    [k, m] = [k, new C(8)];
    assert(k.v == 6 && m.v == 8, "a target given itself");

    // a number read through a target before the target changes
    let n = 3, o = new C(11);
    [n, o] = [o.v, new C(n)];
    assert(n == 11 && o.v == 3, "read before stored");

    // as before: a target read by another's place, a hole, a string made from a target
    let i = 0;
    const xs = [0, 0, 0];
    [i, xs[i]] = [1, 9];
    assert(i == 1 && xs[0] == 0 && xs[1] == 9, "a target's place read after it is stored");
    let u = 1, t = 3, q = 2;
    [u, , q] = [t, u, u];
    assert(u == 3 && q == 1, "a hole");
    let s1 = "a", s2 = "b";
    [s1, s2] = [s2, s1 + "!"];
    assert(s1 == "b" && s2 == "a!", "strings");

    // many moves and drops: nothing leaks or is freed twice
    let total = 0;
    let m1 = new C(1), m2 = new C(2), m3 = new C(3);
    for (let r = 0; r < 1000; r++) {
        [m1, m2, m3] = [m2, m3, m1];
        [m1, m2] = [m2, new C(r)];
        [h.x, m3, h.y] = [m3, h.y, new C(r)];
        total += m1.v + h.x.v;
    }

    assert(total > 0, "loop");

    print("done.");
}
