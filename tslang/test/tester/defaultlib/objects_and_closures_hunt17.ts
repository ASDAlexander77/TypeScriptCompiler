// Everyday programs that differed from Node (hunt 17), which -mm=own refuses.

// #2203
type Options = { h?: string; t?: { on?: boolean; port?: number } };
type Full = { h: string; t: { on: boolean; port: number } };
function merge(a: Full, b: Options): Full { return { ...a, ...b, t: { ...a.t, ...b.t } }; }
type Point = { x: number; y: number };
function moved(p: Point | undefined) { return { x: 7, ...p, z: 1 }; }

// #2206
type Item = { s: string; n: number };
const by = <T, K extends keyof T>(k: K) => (a: T, b: T) => a[k] < b[k] ? -1 : a[k] > b[k] ? 1 : 0;

// #2209
type Sink = { next(v: number, w?: string): void; done?(): void; n: number };
const log = (v: number) => console.log("log", v);
let changing = (v: number) => console.log("first", v);
const holder = { f: (v: number) => console.log("held", v) };
function make(k: number) { return (v: number) => console.log("made", v + k); }
function local(cb: (v: number) => void, k: number): Sink { const add = (v: number) => cb(v + k); return { next: add, n: 1 }; }
class Runner { constructor(private sink: Sink) { } go() { this.sink.next(3); this.sink.done?.(); } }

// #2212
const numbers = { *[Symbol.iterator]() { yield 1; yield 2; } };
function sum(a: Iterable<number>) { let s = 0; for (const x of a) s += x; return s; }

// #2213
type Parser<T> = { parse(x: string): T };
const num: Parser<number> = { parse(x) { return Number(x); } };
const listOf = <T>(s: Parser<T>): Parser<T[]> => ({ parse(x) { return x.split(",").map(v => s.parse(v)); } });

function main() {
    console.log(merge({ h: "h", t: { on: false, port: 1 } }, { h: "z" }), merge({ h: "h", t: { on: false, port: 1 } }, { t: { on: true } }));
    console.log(moved({ x: 1, y: 2 }), moved(undefined).x);

    const items: Item[] = [{ s: "a", n: 2 }, { s: "b", n: 0 }];
    console.log([...items].sort(by<Item, "n">("n")).map(i => i.s));

    const a: Sink = { next: log, n: 1 };
    const b: Sink = { next: changing, n: 1 };
    changing = v => console.log("second", v);
    const c: Sink = { next: holder.f, n: 1 };
    const d: Sink = { next: make(10), n: 1 };
    for (const sink of [a, b, c, d]) sink.next(1);
    local(v => console.log("cb", v), 100).next(6);
    new Runner({ next: log, done() { console.log("done"); }, n: 2 }).go();
    const each = [1, 2].map(i => local(v => console.log("i", i, v), i));
    for (const sink of each) sink.next(0);

    // #2210
    const counts = [..."mississippi"].reduce((o: Record<string, number>, c) => { o[c] = (o[c] || 0) + 1; return o; }, {});
    console.log(counts);

    // #2211
    let cur;
    const queue: [number, string][] = [[1, "a"], [2, "b"]];
    while ((cur = queue.pop())) { const [d, n] = cur; console.log(d, n); }

    console.log(sum(numbers), sum([1, 2]));
    console.log(listOf(num).parse("1,2"));
    console.log("done.");
}
