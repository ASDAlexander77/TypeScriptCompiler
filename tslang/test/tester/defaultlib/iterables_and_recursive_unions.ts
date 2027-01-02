// lists given for an Iterable (#3061), iterables that may be left out, and a function type that gives a union which holds itself
function pairs(x: Iterable<[number, string]>) { return new Map(x).size; }
function stats(x: Iterable<number>) { return [new Set(x).size, Array.from(x).length, Math.max(...x)].join(); }
function pairsOr(x?: Iterable<[number, string]>) { return new Map<number, string>(x).size; }
function valuesOr(x?: Iterable<number>) { const s = new Set(x); s.add(9.5); return s.size; }
class Bag<T> { s: Set<T>; constructor(x?: Iterable<T>) { this.s = new Set(x); } }
class Index<K, V> { m: Map<K, V>; constructor(x?: Iterable<[K, V]>) { this.m = new Map(x); } }
console.log(pairs([[1, "a"], [2, "b"]]), pairs(new Map([[1, "a"]])), stats([1, 2, 2]), stats(new Set([5])));
console.log(pairsOr([[1, "a"]]), pairsOr(), valuesOr([1, 2]), valuesOr(), valuesOr(new Set([1])));
console.log(new Bag<number>().s.size, new Bag([1, 2]).s.size, new Index<string, number>().m.size, new Index<string, number>([["a", 1]]).m.get("a"));

type Value = number | boolean | string | ((...a: Value[]) => Value);
type Env = Map<string, Value>;
type Code = (env: Env[]) => Value;
const num = (v: Value): number => { if (typeof v !== "number") throw new TypeError("not a number"); return v; };
const globals: Env = new Map<string, Value>([["pi", 3], ["max", (...a) => Math.max(...a.map(num))], ["yes", true]]);
const name = (n: string): Code => (env) => { for (const e of env) { const v = e.get(n); if (v !== undefined) return v; } throw new ReferenceError(n); };
const call = (l: Code, args: Code[]): Code => (env) => { const f = l(env); if (typeof f !== "function") throw new TypeError("not a function"); return f(...args.map((a) => a(env))); };
const run = (c: Code) => { try { const r = c([globals]); return typeof r === "function" ? "function" : String(r); } catch (e) { return (e as Error).name + ": " + (e as Error).message; } };
console.log(run(call(name("max"), [name("pi"), () => 8])), run(name("yes")), run(name("none")), run(call(name("pi"), [])), run(call(name("max"), [name("yes")])));
console.log("done.");
