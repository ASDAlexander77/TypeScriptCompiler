// A text grown in place (#2665): the ways a program adds to one through the library's callbacks, each read, held and joined
// to itself on the way. Long ones, so that the block is one that grows. (Not -mm=own, which refuses the array of texts
// held: text_grown_ways_own.ts)
const parts: string[] = []; for (let i = 0; i < 400; i++) parts.push("p" + (i % 7));
function sum(s: string): number { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) % 1000003; return h; }
function show(n: string, s: string) { console.log(n, s.length, sum(s)); }
show("reduce", parts.reduce((s, x) => s + x, ""));
show("sep", parts.reduce((s, x, i) => (i > 0 ? s + "," : s) + x, ""));
show("block", parts.reduce((s, x) => { const t = s + x; return t; }, "start"));
show("front", parts.reduce((s, x) => x + s, ""));
show("both", parts.reduce((s, x) => x + s + x, ""));
show("self", parts.slice(0, 12).reduce((s, x) => s + s + x, "seedseedseed"));
let u = ""; parts.forEach(x => { u += x; }); show("each", u);
const kept: string[] = [];
const last = parts.reduce((s, x) => { kept.push(s); return s + x; }, "");
let h = 0; for (const k of kept) h = (h + sum(k)) % 1000003; console.log("kept", h, last.length);
let prev = ""; const w = parts.reduce((s, x) => { prev = s; return s + x; }, ""); show("prev", prev); show("w", w);
const some = parts.reduce((s, x, i) => i % 3 == 0 ? s : s + x, ""); show("some", some);
const seed = "0123456789".repeat(40); const big = parts.reduce((s, x) => s + x, seed); show("seed", seed); show("big", big);
function add(s: string, x: string): string { return s + x; }
let v = seed; for (let i = 0; i < 300; i++) { v = add(v, parts[i]); } show("add", v);
let a = seed + "!"; let b = a; for (let i = 0; i < 50; i++) { a = add(a, "z"); } show("a", a); show("b", b);
try { parts.reduce((s, x, i) => { if (i == 300) throw new Error("stop " + s.length); return s + x; }, ""); } catch (e) { console.log((e as Error).message); }
const o = { t: "" + seed }; const p = { t: o.t }; for (let i = 0; i < 30; i++) o.t = add(o.t, o.t.substring(0, 5)); show("o", o.t); show("p", p.t);
show("two", parts.map(x => x + "-").reduce((s, x) => { let r = s + x; r = r + "."; return r; }, ""));
let c1 = "", c2 = ""; parts.forEach((x, i) => { c1 += x; if (i % 2 == 0) c2 += c1.length % 10; else c2 = c2 + "," + x; }); show("c1", c1); show("c2", c2);
let c3 = ""; const inner = (x: string) => { c3 += x; look(); c3 += "."; }; let seen = 0; function look() { seen += c3.length; } parts.forEach(inner); show("c3", c3); console.log(seen);
let c4 = "s"; const snaps: number[] = []; parts.forEach(x => { for (let j = 0; j < 3; j++) { c4 += x; const held = c4; c4 += "!"; snaps.push(held.length); } }); show("c4", c4); console.log(snaps[1199]);
console.log("done.");
