// lists of object literals given to a generic whose constraint says `number` (#2963)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function byId_pc3<T extends { id: number }>(xs: T[], n: number): T { for (const x of xs) if (x.id === n) return x; return xs[0]; } const us_pc3 = [{ id: 1, n: "a" }, { id: 2, n: "b" }]; note(byId_pc3(us_pc3, 2).n);
check("pc3", "b|");

function byId_pc4<T extends { id: number }>(xs: T[]): number { return xs[0].id; } note(byId_pc4([{ id: 1, n: "a" }]));
check("pc4", "1|");

function byId_pc5<T>(xs: T[]): T { return xs[0]; } const us_pc5 = [{ id: 1, n: "a" }, { id: 2, n: "b" }]; note(byId_pc5(us_pc5).n);
check("pc5", "a|");

type U_pc6 = { id: number; n: string }; function byId_pc6<T extends { id: number }>(xs: T[], n: number): T | undefined { for (const x of xs) if (x.id === n) return x; return undefined; } const us_pc6: U_pc6[] = [{ id: 1, n: "a" }, { id: 2, n: "b" }]; note(byId_pc6(us_pc6, 2)?.n);
check("pc6", "b|");

function byId_pc7<T extends { id: number }>(xs: T[], n: number): T | undefined { for (const x of xs) if (x.id === n) return x; return undefined; } const us_pc7 = [{ id: 1, n: "a" }, { id: 2, n: "b" }]; note(byId_pc7(us_pc7, 2)?.n);
check("pc7", "b|");

function byId_pc8<T extends { id: number }>(xs: T[], n: number): T | undefined { return xs[0]; } const us_pc8 = [{ id: 1, n: "a" }]; note(byId_pc8(us_pc8, 2)?.n);
check("pc8", "a|");

function one_pc9<T extends { id: number }>(x: T): number { return x.id; } note(one_pc9({ id: 1, n: "a" }));
check("pc9", "1|");

function id_pc10<T extends { k: number }>(x: T): number { return x.k; } note(id_pc10({ k: 1, n: "a" }));
check("pc10", "1|");

function id_pc11<T extends { id: number }>(x: T): number { return x.id; } note(id_pc11({ id: 1, n: "a" }));
check("pc11", "1|");

function f_pd1<T extends { id: number }>(xs: T[]): number { return xs[0].id; } const us_pd1 = [{ id: 1 }]; note(f_pd1(us_pd1));
check("pd1", "1|");

function f_pd2<T extends { id: number }>(xs: T[]): number { return xs[0].id; } const us_pd2 = [{ id: 1, n: "a" }]; note(f_pd2(us_pd2));
check("pd2", "1|");

function f_pd3<T extends { id: number }>(x: T): number { return x.id; } const us_pd3 = { id: 1, n: "a" }; note(f_pd3(us_pd3));
check("pd3", "1|");

interface I_pd4 { id: number } function f_pd4<T extends I_pd4>(xs: T[]): number { return xs[0].id; } const us_pd4 = [{ id: 1, n: "a" }]; note(f_pd4(us_pd4));
check("pd4", "1|");

function f_pd5<T extends { id: number }>(xs: T[]): number { return xs[0].id; } const us_pd5 = [{ id: 1.5, n: "a" }]; note(f_pd5(us_pd5));
check("pd5", "1.5|");

function f_pd6<T extends { id: number }>(xs: readonly T[]): number { return xs[0].id; } function g_pd6() { const us = [{ id: 1, n: "a" }]; return f_pd6(us); } note(g_pd6());
check("pd6", "1|");

function f_pd7<T extends { id: number }>(xs: T[]): number { return xs[0].id; } note(f_pd7([{ id: 1, n: "a" }]));
check("pd7", "1|");

function f_pd8<T extends { id: number }>(xs: T[]): number { return xs[0].id; } function mk_pd8() { return [{ id: 1, n: "a" }]; } note(f_pd8(mk_pd8()));
check("pd8", "1|");

function f_pd9<T extends { id: number }>(...xs: T[]): number { return xs[0].id; } note(f_pd9({ id: 1, n: "a" }, { id: 2, n: "b" }));
check("pd9", "1|");

function f_pd10<T extends { id: number }>(o: { items: T[] }): number { return o.items[0].id; } note(f_pd10({ items: [{ id: 1, n: "a" }] }));
check("pd10", "1|");

class S_pd11<T extends { id: number }> { xs: T[]; constructor(xs: T[]) { this.xs = xs; } first() { return this.xs[0]; } } const us_pd11 = [{ id: 1, n: "a" }]; note(new S_pd11(us_pd11).first().n);
check("pd11", "a|");

function f_pd12<T extends { id: number }>(xs: T[]): number { return xs[0].id; } const us_pd12 = [{ id: 1, n: "a" }]; us_pd12.push({ id: 2, n: "b" }); us_pd12[0].id = 7; note(f_pd12(us_pd12), us_pd12[1].id);
check("pd12", "7 2|");

function f_pd13<T extends { id: number }, K>(xs: T[], k: K): T { xs[0].id += 0.5; return xs[0]; } const us_pd13 = [{ id: 1, n: "a" }]; note(f_pd13(us_pd13, 1).id, us_pd13[0].id);
check("pd13", "1.5 1.5|");

function f_pd14<T extends { p: { q: number } }>(xs: T[]): number { return xs[0].p.q; } const us_pd14 = [{ p: { q: 3 }, n: "a" }]; note(f_pd14(us_pd14));
check("pd14", "3|");

function f_pd15<T extends number>(xs: T[]): number { return xs[0]; } const us_pd15 = [1, 2]; note(f_pd15(us_pd15)); note(f_pd15([3, 4]));
check("pd15", "1|3|");

function f_pd16<T extends { id: number }>(xs: T[][]): number { return xs[0][0].id; } const us_pd16 = [[{ id: 1, n: "a" }]]; note(f_pd16(us_pd16));
check("pd16", "1|");

function f_pd17<T extends { id: number }>(xs: T[]): number { return xs[0].id; } const a_pd17 = { id: 1, n: "a_pd17" }; const us_pd17 = [a_pd17, { id: 2, n: "b" }]; note(f_pd17(us_pd17), f_pd17([a_pd17]));
check("pd17", "1 1|");

function f_pd18<T extends { id: number }>(xs: T[], by: (x: T) => string): string { return by(xs[0]); } const us_pd18 = [{ id: 1, n: "a" }]; note(f_pd18(us_pd18, x => x.n)); note(f_pd18([{ id: 1, n: "a" }], x => x.n + x.id));
check("pd18", "a|a1|");

print("done.");
