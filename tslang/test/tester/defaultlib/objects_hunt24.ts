// Hunt 24's fixes whose programs share objects (#2352, #2359, #2360, #2361, #2366): not under -mm=own

// #2352: a type parameter constrained to string literals keeps those of the object given
type Schema = { [k: string]: "string" | "number" };
type Of<S extends Schema> = { [K in keyof S]: S[K] extends "string" ? string : number };
function read<S extends Schema>(s: S, raw: Record<string, string>): Of<S> {
    const o: any = {};
    for (const k in s) o[k] = s[k] === "number" ? Number(raw[k]) : raw[k];
    return o;
}
const r = read({ a: "string", b: "number" }, { a: "x", b: "5" });
console.log(r.a.length, r.b + 1);

// #2359: an interface over a record
interface Extended extends Record<string, number> { a: number }
const e: Extended = { a: 1, b: 2 };
console.log(e.a, e["b"], Object.keys(e));
interface Indexed { a: number; [k: string]: number }
const x: Indexed = { a: 1, b: 2 };
x.c = 4;
console.log(x.a, x["b"], x.c, x);
interface Picked extends Record<"a" | "b", number> { c: string }
const p: Picked = { a: 1, b: 2, c: "z" };
console.log(p.a, p["b"], p.c);
type Base = { a: number; b: string };
interface Part extends Partial<Base> { c: string }
const q: Part = { a: 1, c: "z" };
console.log(q.a, q["b"], q.c);
type Numbers = Record<string, number>;
interface OfAlias extends Numbers { a: number }
const total = (o: OfAlias) => o.a + o["b"];
console.log(total({ a: 1, b: 2 }));

// #2360: an iterator spread in a case of a switch
function* two() {
    yield 1;
    yield 2;
}
function pick(k: number) {
    switch (k) {
        case 1:
            const [c, ...d] = [...two()];
            return c + d.length;
        case 2:
            return new Set([...two(), 3]).size;
        default:
            return Math.max(...two());
    }
}
console.log(pick(1), pick(2), pick(3));
type Expr = { k: "lit"; v: number } | { k: "let"; n: string; v: Expr; b: Expr };
function run(e: Expr, m: Map<string, number>): number {
    switch (e.k) {
        case "lit": return e.v + m.size;
        case "let": return run(e.b, new Map([...m, [e.n, run(e.v, m)]]));
    }
}
console.log(run({ k: "let", n: "x", v: { k: "lit", v: 4 }, b: { k: "lit", v: 3 } }, new Map()));

// #2361: an array in an object asserted to a tuple
const deep = { b: [1, 2, { c: "deep" }] };
const { b: [one, , { c }] } = deep as { b: [number, number, { c: string }] };
console.log(one, c);

// #2362: T of a function with only a rest parameter
const partial = <T, R>(f: (a: T, ...r: T[]) => R, a: T) => (...r: T[]) => f(a, ...r);
console.log(partial(Math.max, 5)(1, 9));
const glue = (...xs: string[]) => xs.join("+");
console.log(partial(glue, "q")("w", "e"));

// #2366: bind(c) of an arrow kept in a field
class Clicker {
    n = 1;
    inc = () => ++this.n;
}
const clicker = new Clicker();
const bound = clicker.inc.bind(clicker);
console.log(bound(), clicker.n);

// #2370: an array of a Map rebuilt by a spread (the compiler crashed under -mm=own; it says why it can't now)
const index = new Map<string, string[]>();
index.set("x", ["a"]);
index.set("x", [...(index.get("x") ?? []), "b"]);
console.log(index.get("x")!.length);

console.log("done.");
