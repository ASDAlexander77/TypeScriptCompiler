// Everyday programs that differed from Node (hunt 17), in every memory model.

// #2204, #2207
enum Color { Red, Green = 5, Blue }
enum Level { Low = "low", High = "high" }

// #2202: the type of another object with methods
const writer = { least: 1, write(s: string) { return s.length > this.least; } };
type Writer = typeof writer;
function wrap(w: Writer): Writer { return { least: 9, write: s => w.write(s) }; }

// #2208
abstract class Shape { abstract area(): number; }
class Square extends Shape { constructor(private side: number) { super(); } area() { return this.side * this.side; } }
type ShapeCtor = new (n: number) => Shape;
const makeShape = (C: ShapeCtor, n: number) => new C(n);

// #2209: a function value as a method, and a method type with an optional method
class Source<T> {
    constructor(private sub: (o: { next(v: T): void; done?(): void }) => void) { }
    run(next: (v: T) => void) { this.sub({ next }); }
}

type Sink = { next(v: number): void };
const log = (v: number) => console.log("log", v);
function plain(v: number) { console.log("plain", v); }
const counter = { next(v: number) { console.log("counter", this.k + v); }, k: 5 };

// #2213 and others: objects whose methods use the variables around them
type Reader = { read(x: string, times: number): number; limit?: number; unit: string };
const reader = (base: number): Reader => ({ unit: "cm", read(x) { return x.length + base; } });
type Task = { run(v: number): void };
function task(done: string[]): Task { return { run: v => done.push("run " + v) }; }

// #2215, #2216, #2217
class A { n = 1; made: string; constructor() { this.made = new.target.name; } }
class B extends A { m = 2; }
type Ctor<T> = new (...a: any[]) => T;
function called() { return new.target === undefined; }

class Failure extends Error { constructor(readonly status: number) { super("x"); } }

function main() {
    // #2201
    outer: for (let i = 0; i < 6; i++) {
        switch (i) {
            case 1: continue outer;
            case 3: break outer;
            default: console.log(i);
        }
    }

    console.log(wrap(writer).write("ab"), wrap(writer).write("a"));

    console.log(Color);
    console.log(Level, Object.keys(Color));

    // #2205
    console.log(Object.prototype.toString.call(new A()), Object.prototype.toString.call(new Failure(1)));

    const next = (c: Color) => c + 1;
    console.log([0, 5].map(next));
    console.log(makeShape(Square, 2).area());

    new Source<number>(o => { o.next(1); o.done?.(); }).run(v => console.log(v));
    const s1: Sink = { next: log };
    const s2: Sink = { next: plain };
    const s3: Sink & { k: number } = { next: counter.next, k: 1 };
    s1.next(1);
    s2.next(2);
    s3.next(3);

    const r = reader(10);
    console.log(r.read("abc", 1), r.unit, r.limit);
    const did: string[] = [];
    task(did).run(4);
    console.log(did);

    // #2214
    const converters = [String, (x: number) => "n" + x];
    const convert: (x: number) => string = String;
    console.log(converters[0](4), converters[1](5), convert(6));

    const ctors: Ctor<A>[] = [A, B];
    console.log(ctors.map(C => C.name), new A().made, new B().made, called());
    const assigned = Object.assign(new B(), { m: 9 });
    console.log(assigned.m, assigned.n);
    console.log("done.");
}
