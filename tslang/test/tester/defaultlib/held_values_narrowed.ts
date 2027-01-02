// what an unknown, an any or an object holds: after a test that leaves one type of it (#3062), spread (#3064), read as a
// Record (#3074), and asked for its class (#3075)
function size(x: unknown, m?: number): string { if (typeof x !== "string") return "no"; else { if (m !== undefined && x.length < m) return "short"; } return "ok" + x.length; }
function either(x: unknown): string { if (typeof x !== "string" && typeof x !== "number") return "other"; return typeof x === "string" ? x.toUpperCase() : x.toFixed(1); }
class A { k = "A"; } class B { k2 = "B"; } class C extends A { k3 = 1; }
function classes(x: unknown) { if (!(x instanceof A) && !(x instanceof B)) return "no"; return x instanceof A ? x.k : x.k2; }
console.log(size("ab", 3), size("abc", 3), size(1), either("a"), either(2), either(null));
console.log(classes(new A()), classes(new B()), classes(new C()), classes(3));

class Base { toJSON(): object { return { a: 1 }; } }
class Derived extends Base { toJSON() { return { ...super.toJSON(), b: 2 }; } }
console.log(JSON.stringify(new Derived().toJSON()));
function withId(u: unknown) { const r = { id: 1, ...(u as object) }; return JSON.stringify(r); }
console.log(withId({ a: 2 }), withId(JSON.parse('{"id":5,"n":null}')));

function keys(v: unknown) { if (typeof v !== "object" || v === null) return "no"; const o = v as Record<string, unknown>; return Object.keys(o).join() + ":" + typeof o["0"]; }
console.log(keys(JSON.parse("[5,6]")), keys([1.5]), keys(JSON.parse('{"a":1}')), keys(null), keys(2), keys({ q: 1 }));
function* walk(v: unknown, p = "$"): Generator<string> { if (typeof v !== "object" || v === null) { yield p; return; } const o = v as Record<string, unknown>; for (const k of Object.keys(o)) { if (k in o) yield* walk(o[k], `${p}.${k}`); } }
console.log([...walk(JSON.parse('{"a":1,"b":{"c":[2,3]}}'))].join());

const held: object[] = [new A(), new B(), new C(), { k: 1 }, [1], () => 1];
console.log(held.map((o) => o instanceof A).join(), held.map((o) => o instanceof C).join());
let o: object = new C();
console.log(o instanceof B, o instanceof A ? o.k : "none");
console.log("done.");
