// An object literal with a function, given to a method whose type arguments are written: it was made before the method was, with no
// types from its parameter, and refused, "generic function should be used in 'const' variable declaration" (#2728)
interface Step<V> { run: (v: V) => V; name?: string; }

class P {
    n = 1;
    once<V>(o: { f: (v: V) => V }, i: V): V { return o.f(i); }
    step<V>(s: Step<V>, i: V): V { return s.run(i); }
    all<V>(fs: ((v: V) => V)[], i: V): V { let r = i; for (const f of fs) r = f(r); return r; }
    pair<A, B>(o: { to: (a: A) => B, back: (b: B) => A }, a: A): A { const b = o.to(a); return o.back(b); }
    make<V>(f: () => V): V { return f(); }
    list<V>(items: V[]): number { return items.length; }
    own(s: string): string { return this.once<string>({ f: (v) => v + 1 }, s); }
    static still<V>(o: { f: (v: V) => V }, i: V): V { return o.f(i); }
}

class Box<T> {
    constructor(public v: T) { }
    with<V>(o: { f: (v: V, t: T) => V }, i: V): V { return o.f(i, this.v); }
}

class D extends P {
    base(s: string): string { return super.once<string>({ f: (v) => v + 7 }, s); }
}

function g(s: string): string { return s + 1; }
function plain<V>(o: { f: (v: V) => V }, i: V): V { return o.f(i); }

function main() {
    const p = new P();
    assert(p.once<string>({ f: g }, "a") == "a1", "a function");
    assert(p.once<string>({ f: s => s + 2 }, "b") == "b2", "an arrow");
    assert(p.once<string>({ f: (s: string) => s + 3 }, "c") == "c3", "an arrow with types");
    assert(p.once<string>({ f(s) { return s + 4; } }, "d") == "d4", "a method");
    assert(p.once<number>({ f: x => x * 2 }, 1.5) == 3, "of numbers");
    assert(p.step<string>({ run: s => s + "!" }, "e") == "e!", "an interface");
    assert(p.all<string>([s => s + 1, s => s + 2], "x") == "x12", "an array of arrows");
    assert(p.pair<string, number>({ to: s => s.length, back: n => `${n}` }, "abc") == "3", "two types");
    assert(p.make<number | undefined>(() => undefined) === undefined, "a result");
    assert(p.make<number>(() => 1) == 1, "an integer result");
    assert(p.list<number | string>([1, "a"]) == 2, "an array of a union");
    assert(p.own("m") == "m1", "of this");
    assert(P.still<string>({ f: s => s + 1 }, "s") == "s1", "a static method");
    assert(plain<string>({ f: s => s + 1 }, "p") == "p1", "a function");
    assert(new D().once<string>({ f: s => s + 5 }, "d") == "d5" && new D().base("d") == "d7", "of a subclass, and of super");

    const suffix = "?";
    assert(p.once<string>({ f: s => s + suffix }, "q") == "q?", "a captured variable");

    const box = new Box<number>(1.5);
    assert(box.with<string>({ f: (s, x) => s + x }, "b") == "b1.5", "a generic class");
    print("done.");
}
