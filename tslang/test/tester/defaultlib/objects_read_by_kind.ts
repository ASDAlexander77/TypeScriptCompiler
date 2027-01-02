// What an `object` and a `{}` hold, asked by kind: Array.isArray, Object.entries, a spread, JSON (#3107, #3108, #3105)
function size(o: object) { return Array.isArray(o) ? "list of " + o.length : "keys " + Object.keys(o).join(); }
console.log(size([1, 2, 3]), size({ a: 1, b: 2 }));
const o: object = { a: 1, b: { c: [1, 2] } };
for (const [k, v] of Object.entries(o)) console.log(k, JSON.stringify(v));
console.log(Object.values(o).length);
function first(x: object | null) { return Array.isArray(x) ? x[0] : "none"; }
console.log(first(["q"]), first(null), first({}));
function kind(x: {}) { return typeof x === "string" ? "text " + x.length : typeof x === "number" ? "number" : Array.isArray(x) ? "list" : "object"; }
console.log(kind("abc"), kind(1.5), kind([1]), kind({ a: 1 }));
const config: {} = { a: 1, t: "x" };
console.log(JSON.stringify(config), JSON.stringify({ ...config, z: 2 }));
const mixed: {}[] = [1, "a", true];
console.log(mixed.join());
const byName: { [k: string]: {} } = { a: 1, b: "z" };
console.log(JSON.stringify(byName));
function withDefault(given: {} = {}) { return JSON.stringify({ ...given, x: 1 }); }
console.log(withDefault(), withDefault({ y: 2 }));
let held: object = new Set<number>([1, 2]);
console.log((held as Set<number>).size);
held = [1, 2];
console.log(Array.isArray(held), (held as number[])[1]);
const pairs: [string, number][] = Object.entries({ a: 1, b: 2 });
pairs.push(["c", 2.5]);
console.log(pairs.map(([k, v]) => k + v).join());
console.log("done.");
