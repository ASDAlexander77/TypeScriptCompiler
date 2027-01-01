// callbacks that give objects, lists of objects with callbacks, interfaces seen as others (#2999, #3003, #3012, #3014, #3016)
interface C_t8a1<T> { t: string; w?: number; get: (r: T) => string | number } function one_t8a1<T>(rows: T[], c: C_t8a1<T>) { return rows.map((r) => c.get(r)).join(); } console.log(one_t8a1([{ n: "a" }], { t: "N", get: (x) => x.n }));
console.log("--");
interface C_t8a2<T> { t: string; get: (r: T) => string } function one_t8a2<T>(rows: T[], c: C_t8a2<T>) { return rows.map((r) => c.get(r)).join(); } console.log(one_t8a2([{ n: "a" }], { t: "N", get: (x) => x.n }));
console.log("--");
interface C_t8a3<T> { t: string; w?: number; get: (r: T) => string | number } function one_t8a3<T>(rows: T[], c: C_t8a3<T>) { return rows.map((r) => c.get(r)).join(); } console.log(one_t8a3([{ n: "a" }], { t: "N", w: 1, get: (x) => x.n }));
console.log("--");
interface C_t8a4<T> { t: string; get: (r: T) => string | number } function one_t8a4<T>(rows: T[], c: C_t8a4<T>) { return rows.map((r) => c.get(r)).join(); } console.log(one_t8a4([{ n: "a" }], { t: "N", get: (x) => x.n }));
console.log("--");
interface C_t8a5<T> { t: string; w?: number; get: (r: T) => string | number } function many_t8a5<T>(rows: T[], c: C_t8a5<T>[]) { return rows.map((r) => c[0].get(r)).join(); } console.log(many_t8a5([{ n: "a" }], [{ t: "N", get: (x) => x.n }]));
console.log("--");
interface C_t8a6<T> { t: string; w?: number; get: (r: T) => string | number } type R_t8a6 = { n: string }; const rs_t8a6: R_t8a6[] = [{ n: "a" }]; function many_t8a6<T>(rows: T[], c: C_t8a6<T>[]) { return rows.map((r) => c[0].get(r)).join(); } console.log(many_t8a6(rs_t8a6, [{ t: "N", get: (x) => x.n }]), many_t8a6<R_t8a6>(rs_t8a6, [{ t: "N", get: (x) => x.n }, { t: "M", w: 2, get: (x) => x.n.length }]));
console.log("--");
interface S_t8b3 { user: string; hits: number } const b_t8b3 = (x: number) => ({ user: "d" + x, hits: x }); const l_t8b3: ((x: number) => S_t8b3)[] = [b_t8b3]; console.log(l_t8b3[0](2).user); const m_t8b3: Record<string, (x: number) => S_t8b3> = { b: b_t8b3 }; console.log(m_t8b3.b(3).user); const t_t8b3: (x: number) => S_t8b3 = b_t8b3; console.log(t_t8b3(4).user); class E_t8b3 { constructor(public f: (x: number) => S_t8b3) {} } console.log(new E_t8b3(b_t8b3).f(5).user); console.log([1, 2].map(b_t8b3).length);
console.log("--");
const ps_t8f1 = [1.5, 2.25]; console.log(ps_t8f1.reduce((a, p) => [a[0] + p, a[1] + 1], [0, 0]).join());
console.log("--");
const ps_t8f2 = [1.5, 2.25]; const s_t8f2 = [0, 0]; console.log(ps_t8f2.reduce((a, p) => [a[0] + p, a[1] + 1], s_t8f2).join());
console.log("--");
const ps_t8f4 = [1.5, 2.25]; const [s_t8f4, n_t8f4] = ps_t8f4.reduce(([s_t8f4, n_t8f4], p) => [s_t8f4 + p, n_t8f4 + 1], [0, 0]); console.log(s_t8f4 / n_t8f4); const r_t8f4 = ps_t8f4.reduce<[number, number]>((a, p) => [a[0] + p, a[1] + 1], [0, 0]); console.log(r_t8f4[0]); const [lo_t8f4, hi_t8f4] = ps_t8f4.reduce(([l, h], p) => [Math.min(l, p), Math.max(h, p)], [Infinity, -Infinity]); console.log(lo_t8f4, hi_t8f4); console.log([3, 4].reduce((a, p) => [...a, p / 2], [0]).join());
console.log("--");
interface Col_t8l1<T> extends Iterable<T> { readonly size: number; add(x: T): void } class Bag_t8l1<T> implements Col_t8l1<T> { private xs: T[] = []; get size() { return this.xs.length; } add(x: T) { this.xs.push(x); } *[Symbol.iterator](): Iterator<T> { for (const x of this.xs) yield x; } }
const b_t8l1 = new Bag_t8l1<number>(); b_t8l1.add(1); b_t8l1.add(2); console.log([...b_t8l1].join(), b_t8l1.size); for (const x of b_t8l1) console.log(x); function sum_t8l1(x: Iterable<number>) { let s = 0; for (const a of x) s += a; return s; } console.log(sum_t8l1(b_t8l1));
console.log("--");
console.log("done.");
