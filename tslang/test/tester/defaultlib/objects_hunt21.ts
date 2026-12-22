// Objects, generators and promises that were refused or gave another result (hunt 21).

// #2287: an Iterable is read from its start each time
function iterables() {
    const list = { *[Symbol.iterator]() { yield 1; yield 2; } };
    const i: Iterable<number> = list;
    console.log([...i], [...i]);
    const s: Iterable<string> = new Set(["a", "b"]);
    console.log([...s], [...s].length);
}

// #2288: Object.fromEntries of a map to pairs
function entries() {
    const inv = [{ n: "pen", q: 3 }, { n: "ink", q: 1 }];
    const byName = Object.fromEntries(inv.map(({ n, ...r }) => [n, r]));
    console.log(byName.pen.q, byName);
}

// #2293: an interface of one array field, made of a literal and written by an async method
interface Ctx { log: string[] }
interface Plugin { name: string; run(ctx: Ctx): void | Promise<void> }
async function plugins() {
    const ps: Plugin[] = [{ name: "a", run(c) { c.log.push(this.name); } }, { name: "b", async run(c) { await null; c.log.push(this.name + "!"); } }];
    const ctx: Ctx = { log: [] };
    for (const p of ps) await p.run(ctx);
    console.log(ctx.log);
}

// #2295: a function given to a callable type with properties
type Fn = { (x: number): string; desc?: string };
interface FnI { (x: number): string; desc?: string }
type Counter = { (): number; reset: () => void; interval: number };
const f: Fn = (x: number) => "r" + x;
f.desc = "d";
const fi: FnI = (x: number) => "i" + x;
fi.desc = "e";
function counter(): Counter {
    let n = 0;
    const c = (() => ++n) as Counter;
    c.reset = () => { n = 0; };
    c.interval = 5;
    return c;
}
function callIt(h: { (x: number): string; k?: number }) { return h(3); }
function callables() {
    console.log(f(1), f.desc, fi(1), fi.desc, callIt(x => "z" + x));
    const c = counter();
    console.log(c(), c(), c.interval);
    c.reset();
    console.log(c());
}

// #2296: console.dir
function dir() {
    const root = { id: 1, kids: [{ id: 2, kids: [] as number[] }] };
    console.dir(root, { depth: null });
}

// #2297: the record of a finished async generator
async function* pages(n: number) { for (let i = 1; i <= n; i++) { await null; yield { page: i }; } }
async function finished() {
    const g = pages(1);
    console.log(await g.next(), await g.next());
}

// #2298: Object.create(null) as a record
function nullPrototype() {
    const o = Object.create(null) as Record<string, number>;
    o.a = 1;
    console.log(o.a, "a" in o, "b" in o);
}

// #2299: a generator in a const that calls itself
type Tree = { v: number; l?: Tree; r?: Tree };
const walk = function* (n?: Tree): Generator<number> { if (n) { yield* walk(n.l); yield n.v; yield* walk(n.r); } };

// #2303: a record that holds itself
type Rec = { [k: string]: number | Rec };
interface RecI { [k: string]: number | RecI }
const sumAll = (r: Rec): number => Object.values(r).reduce<number>((s, v) => s + (typeof v === "number" ? v : sumAll(v)), 0);
function sumI(r: RecI): number {
    let s = 0;
    for (const k in r) { const v = r[k]; s += typeof v === "number" ? v : sumI(v); }
    return s;
}

// #2304: the length of a function given for one with a rest parameter
function curry(g: (...a: any[]) => any, ...a: any[]): any {
    return (...b: any[]) => { const all = [...a, ...b]; return all.length >= g.length ? g(...all) : curry(g, ...all); };
}

// #2305: a rejected promise kept in a const
const p = Promise.reject(new Error("bad"));
let caught = "";
p.catch(e => { caught = e.message; });
async function rejected() {
    const q = Promise.reject(new Error("worse"));
    console.log("made");
    try { await q; } catch (e) { console.log("tried", (e as Error).message); }
    const r = await q.catch(() => 5);
    console.log(r);
}

// #2307: typeof of what a record gives
type Leaf = { n: number };
function ofRecord(r: { [k: string]: number | Leaf }) {
    let sum = 0;
    for (const k in r) { const v = r[k]; sum += typeof v === "number" ? v : v.n; }
    return sum;
}

async function main() {
    iterables();
    entries();
    await plugins();
    callables();
    dir();
    await finished();
    nullPrototype();
    console.log([...walk({ v: 2, l: { v: 1 }, r: { v: 3 } })]);
    console.log(sumAll({ a: 1, b: { c: 2 } }), sumI({ a: 1, b: { c: 2, d: { e: 4 } } }));
    console.log(curry((a: number, b: number, c: number) => a + b + c)(1)(2, 3));
    console.log(ofRecord({ a: 1, b: { n: 2 } }));
    await rejected();
    console.log(caught);
    console.log("done.");
}
main();
