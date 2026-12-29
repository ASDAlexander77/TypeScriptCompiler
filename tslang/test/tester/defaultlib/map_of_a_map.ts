// `new Map(m)` and `new Set(s)` of a Map and a Set, and of what they iterate (#2663): refused, "cast from class type to array
// type". The new one is a copy: neither changes with the other
const m = new Map<string, number>([["a", 1], ["b", 2]]);
const o = new Map(m);
o.set("c", 3);
m.delete("a");
console.log(o.size, [...o.keys()].join(), m.size, o.get("a"));
const p = new Map(m.entries());
console.log(p.size, p.get("b"));
const s = new Set(["x", "y"]);
const t = new Set(s);
t.add("z");
console.log(t.size, [...t].join(), s.size);
const u = new Set(o.keys());
console.log(u.size, u.has("c"));
const e = new Map(new Map<string, number>());
console.log(e.size, new Set(new Set<number>()).size);
const n = new Set(new Set([1, 2, 2, 3]));
let sum = 0;
for (const x of n) sum += x;
console.log(n.size, sum);
console.log("done.");
