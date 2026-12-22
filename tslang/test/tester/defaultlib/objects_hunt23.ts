// Hunt 23's fixes of objects, functions and records (#2329-#2348)

// #2329: a mixin given what another made
type Ctor<T = {}> = new (...a: any[]) => T;
class Base { z = 1; }
const Tagged = <X extends Ctor>(b: X) => class extends b { at = 5; };
const Timed = <X extends Ctor>(b: X) => class extends b { bt = 6; };
class Both extends Tagged(Timed(Base)) { own = 7; }
const both = new Both();
console.log(both.at, both.bt, both.z, both.own);
function inFunction() {
    class Inner extends Timed(Tagged(Base)) { }
    const i = new Inner();
    return i.at + i.bt;
}
console.log(inFunction());

// #2330: a write through an assertion of an any
const source = { d: 1.5 };
const boxed: any = source;
(boxed as { d: number }).d = 7;
console.log(boxed.d, source.d);

// #2331: a constant's records read as a record of a union of texts
const machine = { idle: { start: "running" }, running: { stop: "idle" } } as const;
type State = "idle" | "running";
function step(s: State, event: string): State {
    const t = machine[s] as Record<string, State>;
    return t[event] ?? s;
}
console.log(step("idle", "start"), step("running", "stop"), step("idle", "none"));

// #2332: a literal given to an observer or a function
type Observer<T> = { next(v: T): void };
class Observable<T> {
    constructor(private sub: (o: Observer<T>) => void) { }
    subscribe(o: Observer<T> | ((v: T) => void)) {
        this.sub(typeof o === "function" ? { next: o } : o);
    }
}
const letters = new Observable<string>(o => o.next("a"));
letters.subscribe({ next: v => console.log("object", v) });
letters.subscribe(v => console.log("function", v));

// #2333: a record of records as JSON
const nested: Record<string, Record<string, number>> = { a: { b: 1 }, c: {} };
console.log(JSON.stringify(nested));

// #2334: fields copied by a key of both objects
function pick<T, K extends keyof T>(o: T, ks: K[]) {
    const r = {} as Pick<T, K>;
    for (const k of ks) r[k] = o[k];
    return r;
}
console.log(pick({ id: 1, tags: ["a"], on: true }, ["id", "tags"]));

// #2338: an any of an object given to a record
const keysOf = (o: Record<string, any>) => Object.keys(o).join();
const loose: any = { c: 2, s: "x" };
console.log(keysOf(loose), keysOf({ a: 1 }));

// #2339: a list of functions of any kind
function listen<T>(l: Function[], h: (m: T) => void) { l.push(h); }
const listeners: Function[] = [];
listen<string>(listeners, s => console.log("heard", s));
listeners[0]("q");

// #2340: a symbol with a brand
type Token<T> = symbol & { __type?: T };
const token: Token<number> = Symbol("l");
console.log(token.toString());

// #2342: labels of a tuple are no fields
const pair: [k: string, v: number] = ["a", 1];
console.log(pair, pair.length, Array.isArray(pair));
for (const i in pair) console.log(i, pair[i]);

// #2346: a method that may give a function
interface Plugin { setup(): void | (() => void) }
class Quiet implements Plugin { setup() { console.log("quiet"); } }
class Cleaner implements Plugin { setup() { return () => console.log("cleaned"); } }
const plugins: Plugin[] = [new Quiet(), new Cleaner(), { setup() { console.log("literal"); } }];
for (const p of plugins) {
    const cleanup = p.setup();
    console.log(typeof cleanup);
    if (cleanup) cleanup();
}

// #2348: untyped functions beside typed ones
const compose = <T>(...fs: ((x: T) => T)[]) => (x: T) => fs.reduce((v, f) => f(v), x);
const add = (a: number) => (b: number) => a + b;
console.log(compose(add(1), add(2), x => x * x)(3));

// #2343: ...and to the end of a splice
const numbers = [1, 2, 3];
const rest = numbers.splice(1, Infinity);
console.log(numbers, rest);

console.log("done.");
