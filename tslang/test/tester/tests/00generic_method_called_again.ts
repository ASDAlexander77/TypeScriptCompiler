// The second call of a generic method with its type arguments written, given an arrow function with no types of its own: the
// method was made already, and the arrow was left a `() => void` (#2716)
class P {
    n = 1;
    fold<V>(f: (v: V) => V, i: V): V { return f(i); }
    maybe<V>(i: V, f?: (v: V) => V): V { return f ? f(i) : i; }
    two<A, B>(a: A, f: (a: A) => B): B { return f(a); }
    twice<V>(i: V, f: (v: V) => V, g: (v: V) => V): V { return g(f(i)); }
    a() { return this.fold<string>((s) => s + this.n, "a"); }
    b() { return this.fold<string>((s) => s + this.n, "b"); }
}

class Box<T> {
    constructor(public v: T) { }
    fold<V>(f: (v: V, t: T) => V, i: V): V { return f(i, this.v); }
}

class D extends P { }

function other(p: P) { return p.fold<string>((s) => s + 3, "o"); }

function main() {
    const p = new P();
    assert(p.fold<string>((s) => s + 1, "a") == "a1", "first");
    assert(p.fold<string>((s) => s + 2, "b") == "b2", "second");
    assert(p.fold<number>((s) => s + 1, 1.5) == 2.5, "another type");
    assert(p.fold<string>(function (s) { return s + 4; }, "f") == "f4", "a function expression");
    assert(p.fold<number>((s) => s * 2, 1.5) == 3, "another type again");
    assert(other(p) == "o3", "in another function");
    assert(p.a() == "a1" && p.b() == "b1", "of this");
    assert(new D().fold<string>((s) => s + 5, "d") == "d5", "of a subclass");

    assert(p.maybe<string>("a") == "a", "none given");
    assert(p.maybe<string>("a", (s) => s + 1) == "a1", "then one given");

    assert(p.two<string, number>("abc", s => s.length) == 3, "two types");
    assert(p.two<string, number>("ab", s => s.length) == 2, "two types again");

    const t = "!";
    assert(p.twice<string>("a", s => s + t, s => s + s) == "a!a!", "two arrows, one with a captured variable");
    assert(p.twice<string>("b", s => s + s, s => s + t) == "bb!", "two arrows again");

    const box = new Box<number>(1.5);
    assert(box.fold<string>((s, x) => s + x, "a") == "a1.5", "a generic class");
    assert(box.fold<string>((s, x) => x + s, "b") == "1.5b", "a generic class again");

    let kept = "";
    for (const w of ["x", "y"]) {
        kept += p.fold<string>((s) => p.fold<string>((q) => q + w, s) + "-", "k");
    }

    assert(kept == "kx-ky-", "one in another");
    print("done.");
}
