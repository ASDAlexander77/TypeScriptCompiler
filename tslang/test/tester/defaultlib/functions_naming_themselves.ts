// Functions that name themselves in everyday code: listeners taken off, retries, timers, recursion through callbacks
// (#2826-#2829). The output is Node's.
class Bus { hs: (() => void)[] = []; on(h: () => void) { this.hs.push(h); } off(h: () => void) { this.hs = this.hs.filter(x => x !== h); } fire() { for (const h of this.hs) h(); } }
function run() { let c = 0; const b = new Bus(); function onTick() { c++; } b.on(onTick); b.fire(); b.off(onTick); b.fire(); return c + "," + b.hs.length; }
function run2() { let c = 0; const b = new Bus(); function once() { c++; b.off(once); } b.on(once); b.fire(); b.fire(); return c + "," + b.hs.length; }
function sub(b: Bus, log: string[]) { function h() { log.push("h"); } b.on(h); return () => b.off(h); }
const log: string[] = []; const b = new Bus(); const un = sub(b, log); b.fire(); un(); b.fire();
console.log(run(), run2(), log.join(), b.hs.length);
function hoisted() { let c = 1; const a = [f, f]; function f() { return c++; } return a.map(x => x()).join(); }
function mutual(n: number) { let steps = 0; function even(k: number): boolean { steps++; return k == 0 ? true : odd(k - 1); } function odd(k: number): boolean { steps++; return k == 0 ? false : even(k - 1); } return [n].map(even).concat([n].map(odd)).join() + steps; }
function loop() { let s = 0; const hs: ((n: number) => void)[] = []; function add(n: number) { s += n; } for (let i = 0; i < 3; i++) { hs.push(add); add(i); } hs.forEach((h, i) => h(i * 10)); return s + " " + (hs[0] === hs[2]); }
console.log(hoisted(), mutual(5), loop());
function walk<T>(xs: T[], show: (t: T) => string) { const out: string[] = []; function go(i: number): void { if (i >= xs.length) return; out.push(show(xs[i])); [i + 1].forEach(go); } go(0); const back = (i: number): void => { if (i < 0) return; out.push(show(xs[i])); back(i - 1); }; back(xs.length - 1); return out.join(); }
console.log(walk([1, 2], x => "n" + x), walk(["a", "b"], x => x + x));
{ let c = 0; const hs: (() => void)[] = []; function tick() { c++; if (c < 3) hs.push(tick); } tick(); hs[0](); hs[0](); console.log(c, hs.length, hs[0] === tick, hs[0] === hs[1]); }
type Node1 = { v: number; kids: Node1[] };
const tree: Node1 = { v: 1, kids: [{ v: 2, kids: [{ v: 3, kids: [] }] }, { v: 4, kids: [] }] };
function sum(t: Node1) { let s = 0; const visit = (n: Node1) => { s += n.v; n.kids.forEach(k => visit(k)); }; visit(t); return s; }
function depth(t: Node1) { let calls = 0; function d(n: Node1): number { calls++; return 1 + Math.max(0, ...n.kids.map(d)); } return d(t) + "/" + calls; }
const fact = (n: number): number => n < 2 ? 1 : n * fact(n - 1);
console.log(sum(tree), depth(tree), fact(6));
function perms(xs: number[]) { const out: string[] = []; const used: boolean[] = xs.map(() => false); const cur: number[] = []; function go() { if (cur.length === xs.length) { out.push(cur.join("")); return; } xs.forEach((x, i) => { if (used[i]) return; used[i] = true; cur.push(x); go(); cur.pop(); used[i] = false; }); } go(); return out.join(); }
function shadow() { let c = 0; function f(f: number) { c += f; return f; } const a = [1, 2].map(f); return a.join() + c; }
function cnt() { let c = 0; const inc = function self(n: number): number { c++; return n > 0 ? self(n - 1) : c; }; return [inc(2), inc(1)].join(); }
function setObj() { const seen = new Set<() => void>(); let c = 0; function h() { c++; } seen.add(h); seen.add(h); seen.forEach(x => x()); return seen.size + "," + seen.has(h) + "," + c; }
console.log(perms([1, 2, 3]), shadow(), cnt(), setObj());
function memo() { const cache = new Map<number, number>(); const fib = (n: number): number => { if (n < 2) return n; const c = cache.get(n); if (c !== undefined) return c; const r = fib(n - 1) + fib(n - 2); cache.set(n, r); return r; }; return fib; }
const fibOf = memo(); console.log(fibOf(40), fibOf(41));
class Timer { n = 0; run(done: (n: number) => void) { const step = () => { this.n++; if (this.n < 3) setTimeout(step, 1); else done(this.n); }; step(); } }
function retry(fn: () => boolean, max: number) { let t = 0; const go = (): string => { t++; try { if (fn()) return "ok" + t; throw new Error("x"); } catch (e) { return t < max ? go() : "gave up" + t; } }; return go(); }
let tries = 0; console.log(retry(() => ++tries > 2, 5), retry(() => false, 3));
const f2: (n: number) => number = n => n <= 0 ? 0 : n + f2(n - 1); function typed(q: number) { const g: (n: number) => number = n => n <= 0 ? q : 1 + g(n - 1); return g(4); } console.log(f2(4), typed(2));
async function sleep(n: number): Promise<number> { return n; }
async function asyncOnes() { let n = 0; async function step(k: number): Promise<number> { n++; await sleep(1); return k > 0 ? 1 + await step(k - 1) : 0; } console.log(await step(3), n);
 const again = async (k: number): Promise<void> => { n++; if (k > 0) { await sleep(1); await again(k - 1); } }; await again(2); console.log(n);
 async function all(ks: number[]): Promise<number> { n++; if (ks.length < 2) return ks.length; const r = await Promise.all([ks.slice(0, 1), ks.slice(1)].map(all)); return r[0] + r[1]; } console.log(await all([1, 2, 3]), n); }
asyncOnes().then(() => new Timer().run(n => { console.log("steps", n); console.log("done."); }));
