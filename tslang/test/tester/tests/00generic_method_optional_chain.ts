// A generic method called with `?.` on an object that is never undefined, or one that may be null: it was read as an optional of the
// method, which no type argument had made, "failed to legalize operation 'ts.CallInternal'" (#2733)
class P {
    n = 3;
    next: P | null = null;
    id<V>(v: V): V { return v; }
    fold<V>(f: (v: V) => V, i: V): V { return f(i); }
    once<V>(o: { f: (v: V) => V }, i: V): V { return o.f(i); }
    keep<V>(v: V): void { this.n++; }
    plain(v: string): string { return v + this.n; }
    static still<V>(v: V): V { return v; }
}

class D extends P { }

class Box<T> {
    constructor(public v: T) { }
    with<V>(f: (v: T) => V): V { return f(this.v); }
}

let made = 0;
function make(): P { made++; return new P(); }
function find(there: boolean): P | null { return there ? new P() : null; }
function look(there: boolean): P | undefined { return there ? new P() : undefined; }

function main() {
    const p = new P();
    assert(p?.id("o") == "o", "a class value");
    assert(p?.id<string>("o") == "o", "with the type argument");
    assert(p?.id(1.5) == 1.5, "of a number");
    assert(p?.fold<string>(s => s + 1, "a") == "a1", "with an arrow");
    assert(p?.once<string>({ f: s => s + 6 }, "o") == "o6", "with an object literal");
    assert(p?.id("abc").length == 3, "a longer chain");
    p?.keep("x");
    assert(p.n == 4, "of no result");
    assert(p?.plain("p") == "p4", "a plain method");

    assert(make()?.id("m") == "m" && made == 1, "the object is made once");
    const o = { p: new P() };
    assert(o?.p?.id("o") == "o" && o.p?.id(1.5) == 1.5, "in an object");
    assert(new D()?.id("d") == "d", "of a base class");
    assert(new Box<number>(1.5)?.with<string>(x => `${x}`) == "1.5", "of a generic class");
    assert(P?.still("s") == "s", "a static method");

    assert(find(true)?.id("n") == "n", "of one that may be null");
    assert(find(false)?.id("n") === undefined, "of null");
    assert(look(true)?.id("u") == "u", "of one that may be undefined");
    assert(look(false)?.id("u") === undefined, "of undefined");
    assert(p.next?.id("x") === undefined, "of a null field");
    p.next = new P();
    assert(p.next?.id("x") == "x", "of a field");
    print("done.");
}
