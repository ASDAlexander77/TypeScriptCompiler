// lists given the type of their place, folds from a literal (#2992-#2997, #3001)
type H_t2a1 = { type: "leaf"; w: number; s: string } | { type: "branch"; w: number; l: H_t2a1 };
const a_t2a1: H_t2a1[] = [1, 2].map((w) => ({ type: "leaf", s: "q", w })); console.log(a_t2a1.length, a_t2a1[0].w);
console.log("--");
type H_t2a2 = { type: "leaf"; w: number; s: string } | { type: "branch"; w: number; l: string };
const a_t2a2: H_t2a2[] = [1, 2].map((w) => ({ type: "leaf", s: "q", w })); console.log(a_t2a2.length, a_t2a2[0].w);
console.log("--");
type H_t2a3 = { type: "leaf"; w: number; s: string } | { type: "branch"; w: number; l: H_t2a3 };
const a_t2a3: H_t2a3[] = [1, 2].map((w) => ({ type: "leaf", w, s: "q" })); console.log(a_t2a3.length, a_t2a3[0].w);
function f_t2a3(): H_t2a3[] { return [1, 2].map((w) => ({ type: "leaf", w, s: "q" })); } console.log(f_t2a3().length);
console.log("--");
interface C_t2c4<T> { t: string; w?: number; get: (r: T) => string | number } type R_t2c4 = { n: string; q: number };
const cols_t2c4: C_t2c4<R_t2c4>[] = [{ t: "N", get: (x) => x.n }, { t: "Q", w: 3, get: (x) => x.q }]; console.log(cols_t2c4.map((c) => c.get({ n: "a", q: 2 })).join());
console.log("--");
interface C_t2c5<T> { t: string; w?: number; get: (r: T) => string | number }
function one_t2c5<T>(rows: T[], c: C_t2c5<T>) { return rows.map((r) => c.get(r)).join(); } console.log(one_t2c5([{ n: "a" }], { t: "N", get: (x) => x.n }));
function many_t2c5<T>(rows: T[], c: C_t2c5<T>[]) { return rows.map((r) => c[0].get(r)).join(); } console.log(many_t2c5([{ n: "a" }], [{ t: "N", get: (x) => x.n }]));
console.log("--");
console.log("done.");
