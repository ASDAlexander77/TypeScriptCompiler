// Generic classes and interfaces declared in a function, with methods that have type parameters of their own (#3029)
let out = "";
function note(s: string) { out += s + "|"; }
function check(name: string, expected: string) {
    if (out != expected) { print("got", name, out); throw "failed"; }
    out = "";
}

function byBase() {
    abstract class O<T> { abstract or(d: T): T; abstract map<U>(f: (v: T) => U): O<U>; }
    class S1<T> extends O<T> { v: T; constructor(v: T) { super(); this.v = v; } map<U>(f: (v: T) => U): O<U> { return new S1<U>(f(this.v)); } or(d: T) { return this.v; } }
    class N<T> extends O<T> { map<U>(f: (v: T) => U): O<U> { return new N<U>(); } or(d: T) { return d; } }
    const o: O<number> = new S1<number>(2);
    note(o.map((x) => "v" + x).or("none"));
    const n: O<number> = new N<number>();
    note(n.map((x) => "v" + x).or("none"));
}

function byInterface(k: string) {
    interface IO<T> { map<U>(f: (v: T) => U): IO<U>; get(): T; }
    class A<T> implements IO<T> { v: T; constructor(v: T) { this.v = v; } map<U>(f: (v: T) => U): IO<U> { return new A<U>(f(this.v)); } get(): T { return this.v; } }
    class B<T> implements IO<T> { v: T; constructor(v: T) { this.v = v; } map<U>(f: (v: T) => U): IO<U> { return new A<U>(f(this.v)); } get(): T { return this.v; } }
    const all: IO<number>[] = [new A<number>(1), new B<number>(2)];
    for (const io of all) note(io.map((v) => k + v).get());
}

// a class first made in a method with a type parameter of the same name
function madeInMethod() {
    class S<T> { m<U>(u: U): string { return "S" + u; } }
    class Maker<T> { g<U>(u: U): string { const s = new S<T>(); return s.m<U>(u); } }
    note(new Maker<number>().g("x"));
    function g<T, U>(t: T, u: U): string { const s = new S<T>(); return s.m<U>(u); }
    note(g("a", "y"));
}

byBase(); check("byBase", "v2|none|");
byInterface("k"); check("byInterface", "k1|k2|");
madeInMethod(); check("madeInMethod", "Sx|Sy|");
print("done.");
