// Maps and sets made of whole numbers, given fractions or given where ones of numbers are wanted (#3106)

const byId = new Map([[1, { n: 1 }]]); byId.set(2, { n: 2.5 }); console.log(byId.get(2)!.n);
const nested = new Map([["a", new Map([["b", 1]])]]); nested.get("a")!.set("c", 1.5); console.log(nested.get("a")!.get("c"));
function g(n: Map<string, Map<string, number>>) { return n.size; } console.log(g(nested));
const groups = new Map([["a", [1]]]); groups.get("a")!.push(2.5); console.log(groups.get("a")!.join());
const seen = new Set<number>([1]); const other = new Set([2, 3]); for (const x of other) seen.add(x); console.log(seen.size);
let best = new Map([["k", 0]]); best = new Map([["k", 0.5]]); console.log(best.get("k"));
class Store { private data = new Map([["a", 0]]); inc(k: string, by: number) { this.data.set(k, (this.data.get(k) ?? 0) + by); return this.data.get(k); } } console.log(new Store().inc("a", 0.25));
const big = new Set([1]); big.add(5000000000); console.log([...big].join());
const w = new Map([["a", 1]]); const avg = [...w.values()].reduce((a, b) => a + b, 0) / 2; console.log(avg);
const gs = new Map([["a", [1, 2]], ["b", [3]]]);
for (const [k, xs] of gs) xs.push(0.5);
const three = gs.get("b")!; three.push(7.25); console.log([...gs.values()].map((x) => x.join("/")).join());
const pts = new Map([["p", { x: 1, y: 2 }]]); const pt = pts.get("p")!; pt.x = 1.5; pt.y += 0.25; console.log(JSON.stringify(pts.get("p")));
const shared = { n: 1 }; const ms = new Map([["s", shared]]); ms.get("s")!.n++; console.log(shared.n);
const tags = new Map([["t", new Set([1])]]); tags.get("t")!.add(2.5); console.log([...tags.get("t")!].join());
const held = new Map([["a", { v: 1, tags: ["x"] }]]); held.set("b", { v: 0.5, tags: [] }); let sum = 0; for (const [, e] of held) sum += e.v; console.log(sum);
const cnt = new Map([["a", 1]]); function bump(k: string) { cnt.set(k, (cnt.get(k) || 0) + 1); } bump("a"); bump("b"); console.log(cnt.get("a"), cnt.get("b"));
console.log("done.");
