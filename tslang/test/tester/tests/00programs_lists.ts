// lists given the type of their place, folds from a literal (#2992-#2997, #3001)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type H_t2b2 = { k: "x"; n: number } | { k: "y"; s: string };
function mp_t2b2<T, U>(xs: T[], f: (x: T) => U): U[] { const r: U[] = []; for (const x of xs) r.push(f(x)); return r; }
const a_t2b2: H_t2b2[] = mp_t2b2([1, 2], (n) => ({ k: "x", n })); note(a_t2b2.length, a_t2b2[0].k);
check("t2b2", "2 x|");

type P_t2d1 = { g: number }; const ps_t2d1: P_t2d1[] = [{ g: 1.5 }, { g: 2.25 }];
note(ps_t2d1.reduce((a, p) => ({ g: a.g + p.g }), { g: 0 }).g);
check("t2d1", "3.75|");

function fold_t2d3<T, U>(xs: T[], f: (a: U, x: T) => U, s: U): U { let r = s; for (const x of xs) r = f(r, x); return r; }
note(fold_t2d3([1.5, 2], (a, x) => ({ g: a.g + x }), { g: 0 }).g, fold_t2d3([1.5, 2], (a, x) => a + x, 0));
const init_t2d3 = { g: 0 }; note([1.5, 2].reduce((a, x) => ({ g: a.g + x }), init_t2d3).g);
check("t2d3", "3.5 3.5|3.5|");

type P_t2f1 = { g: number }; const ps_t2f1: P_t2f1[] = [{ g: 1.5 }, { g: 2.25 }];
note(ps_t2f1.reduce((a, p) => ({ ...a, g: a.g + p.g }), { g: 0, n: 1 }).g);
check("t2f1", "3.75|");

type P_t2f2 = { g: number }; const ps_t2f2: P_t2f2[] = [{ g: 1.5 }, { g: 2.25 }];
note(ps_t2f2.reduce((a, p) => ({ ...a, g: a.g + p.g }), { g: 0.5, n: 1.5 }).n);
check("t2f2", "1.5|");

type P_t2f3 = { g: number }; const ps_t2f3: P_t2f3[] = [{ g: 1.5 }, { g: 2.25 }];
note(ps_t2f3.reduce((a, p) => ({ ...a, g: a.g + p.g }), { g: 0.5, n: "x" }).n);
function k_t2f3(a: { g: number; n: number }) { return { ...a, g: a.g + 1 }; } note(k_t2f3({ g: 1, n: 2 }).n);
check("t2f3", "x|2|");

type A_t2g1 = { g: number; n: number };
function fold_t2g1<U>(f: (a: U) => U, s: U): U { return f(s); }
note(fold_t2g1((a) => ({ ...a, g: a.g + 1 }), { g: 0.5, n: 1.5 }).n);
check("t2g1", "1.5|");

function fold_t2g2<U>(s: U, f: (a: U) => U): U { return f(s); }
note(fold_t2g2({ g: 0.5, n: 1.5 }, (a) => ({ ...a, g: a.g + 1 })).n);
check("t2g2", "1.5|");

function fold_t2g3<U>(s_t2g3: U, f: (a: U) => U): U { return f(s_t2g3); } const s_t2g3: { g: number; n: number } = { g: 0.5, n: 1.5 };
note(fold_t2g3(s_t2g3, (a) => ({ ...a, g: a.g + 1 })).n);
check("t2g3", "1.5|");

function go_t2g4(s: { g: number; n: number }, f: (a: { g: number; n: number }) => { g: number; n: number }) { return f(s); }
note(go_t2g4({ g: 0.5, n: 1.5 }, (a) => ({ ...a, g: a.g + 1 })).n);
check("t2g4", "1.5|");

type P_t2g5 = { g: number }; const ps_t2g5: P_t2g5[] = [{ g: 1.5 }, { g: 2.25 }]; const s_t2g5: { g: number; n: number } = { g: 0.5, n: 1.5 };
note(ps_t2g5.reduce((a, p) => ({ ...a, g: a.g + p.g }), s_t2g5).n);
check("t2g5", "1.5|");

print("done.");
