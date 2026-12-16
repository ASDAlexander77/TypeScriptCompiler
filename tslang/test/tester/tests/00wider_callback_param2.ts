// #1527: a callback that takes an interface for a class, an object type with fewer fields; a class's method taking a wider
// type, or fewer parameters, for an interface's property of a function type
let log = "";

interface Named { n: string }

class Person implements Named { n = "p"; age = 1.5; }

class Pet { n = "pet"; }

interface Handler { on: (s: string) => void }

interface Both extends Handler { two: (s: string, n: number) => number }

class Any implements Handler { v = "v"; on(a: any) { log += `${a}${this.v};`; } }

class Union implements Handler { v = "v"; on(a: string | number) { log += `${a}${this.v};`; } }

class Nothing implements Handler { v = "v"; on() { log += `none${this.v};`; } }

class Derived extends Any { on(a: any) { log += `d${a}${this.v};`; } }

class Two implements Both {
    on(a: string | null) { log += `${a};`; }
    two(a: unknown) { return 2.5; }
}

function person(f: (p: Person) => void) { f(new Person()); }

function pet(f: (p: Pet) => void) { f(new Pet()); }

function fields(f: (o: { a: number, b: string }) => void) { for (let i = 0; i < 2; i++) f({ a: i + 0.5, b: "b" + i }); }

function first(f: (o: { a: number, b: string }) => void): number { const o = { a: 1.5, b: "b" }; f(o); return o.a; }

function takesB(o: { b: string }) { log += `${o.b};`; }

function handle(h: Handler) { h.on("h"); }

function main() {
    person((p: Named) => { log += `${p.n};`; });
    pet((p: Named) => { log += `${p.n};`; });
    const f: (p: Person) => void = (p: Named) => { log += `${p.n}!;`; };
    f(new Person());
    assert(log == "p;pet;p!;", "an interface for a class");

    log = "";
    let k = 0;
    fields(takesB);
    fields((o: { b: string }) => { k++; log += `${o.b}${k};`; });
    assert(log == "b0;b1;b01;b12;", "fewer fields");
    assert(first((o: { a: number }) => { o.a = 7.5; }) == 7.5, "a change to the same object");

    log = "";
    handle(new Any());
    handle(new Union());
    handle(new Nothing());
    handle(new Derived());
    assert(log == "hv;hv;nonev;dhv;", "a class's method for a property");

    log = "";
    const b: Both = new Two();
    b.on("t");
    assert(b.two("a", 1) == 2.5, "fewer parameters, wider");
    assert(log == "t;", "through a derived interface");

    print("done.");
}
