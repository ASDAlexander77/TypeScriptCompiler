// ...those -mm=own refuses: type parameters told by the other arguments, callbacks as defaults (#3006, #3009, #3017)
type K_t5b1 = { c: string; n: number }; const g_t5b1 = (xs: K_t5b1[]): Record<string, K_t5b1[]> => { const r: Record<string, K_t5b1[]> = {}; for (const x of xs) (r[x.c] ??= []).push(x); return r; };
const mv_t5b1 = <A, B_t5b1>(f: (a: A) => B_t5b1) => (r: Record<string, A>): Record<string, B_t5b1> => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, f(v)]));
console.log(JSON.stringify(mv_t5b1((l: K_t5b1[]) => l.length)(g_t5b1([{ c: "x", n: 1 }]))));
console.log("--");
const mv_t5b2 = <A, B_t5b2>(r: Record<string, A>, f: (a: A) => B_t5b2): Record<string, B_t5b2> => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, f(v)]));
console.log(JSON.stringify(mv_t5b2({ a: [1, 2], b: [3] }, (l) => l.length)), JSON.stringify(mv_t5b2({ a: 1 }, (l) => "s" + l)));
console.log("--");
type K_t5b5 = { c: string; n: number }; const mv_t5b5 = <A, B_t5b5>(f: (a: A) => B_t5b5) => (r_t5b5: Record<string, A>): Record<string, B_t5b5> => { const o: Record<string, B_t5b5> = {}; for (const k in r_t5b5) o[k] = f(r_t5b5[k]); return o; };
const r_t5b5: Record<string, K_t5b5[]> = { x: [{ c: "x", n: 1 }] }; console.log(JSON.stringify(mv_t5b5((l: K_t5b5[]) => l.length)(r_t5b5)));
console.log("--");
type K_t5b6 = { c: string; n: number }; const mv_t5b6 = <A, B_t5b6>(f: (a: A) => B_t5b6) => (r_t5b6: Record<string, A>): Record<string, B_t5b6> => Object.fromEntries(Object.entries(r_t5b6).map(([k, v]) => [k, f(v)]));
const r_t5b6: Record<string, K_t5b6[]> = { x: [{ c: "x", n: 1 }] }; console.log(JSON.stringify(mv_t5b6((l: K_t5b6[]) => l.length)(r_t5b6)));
console.log("--");
const mv_t5b7 = <A, B_t5b7>(f: (a: A) => B_t5b7) => (r_t5b7: Record<string, A>): Record<string, B_t5b7> => Object.fromEntries(Object.entries(r_t5b7).map(([k, v]) => [k, f(v)]));
const r_t5b7: Record<string, number> = { x: 1 }; console.log(JSON.stringify(mv_t5b7((l: number) => "s" + l)(r_t5b7)));
console.log("--");
type K_t5b9 = { c: string; n: number }; function pipe_t5b9<A, B_t5b9, C>(a: A, f: (a: A) => B_t5b9, g_t5b9: (b: B_t5b9) => C): C { return g_t5b9(f(a)); }
const mv_t5b9 = <A, B_t5b9>(f: (a: A) => B_t5b9) => (r: Record<string, A>): Record<string, B_t5b9> => { const o: Record<string, B_t5b9> = {}; for (const k in r) o[k] = f(r[k]); return o; };
const g_t5b9 = (xs: K_t5b9[]): Record<string, K_t5b9[]> => { const r: Record<string, K_t5b9[]> = {}; for (const x of xs) (r[x.c] ??= []).push(x); return r; }; console.log(JSON.stringify(pipe_t5b9([{ c: "x", n: 1 }], g_t5b9, mv_t5b9((l: K_t5b9[]) => l.length))));
console.log("--");
const mv_t5c1 = <A, B_t5c1>(f: (a: A) => B_t5c1) => (r: A[]): B_t5c1[] => r.map(f); console.log(mv_t5c1((l: number) => "s" + l)([1, 2]).join());
console.log("--");
function mv_t5c2<A, B>(f: (a: A) => B) { return (r: Record<string, A>): Record<string, B> => { const o: Record<string, B> = {}; for (const k in r) o[k] = f(r[k]); return o; }; }
const h_t5c2 = mv_t5c2((l: number) => "s" + l); console.log(JSON.stringify(h_t5c2({ x: 1 })));
console.log("--");
const mv_t5c3 = <B_t5c3>(b: B_t5c3) => (r: number): Record<string, B_t5c3> => ({ a: b }); const h_t5c3 = mv_t5c3("s"); console.log(JSON.stringify(h_t5c3(1)));
console.log("--");
const mv_t5c6 = <B>(b: B): ((r: number) => Record<string, B>) => (r) => ({ a: b }); const h_t5c6 = mv_t5c6("s"); console.log(JSON.stringify(h_t5c6(1)));
console.log("--");
console.log("done.");
