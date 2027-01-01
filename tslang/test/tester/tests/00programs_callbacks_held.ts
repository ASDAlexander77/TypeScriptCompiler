// ...those -mm=own refuses: callbacks that give objects, lists of objects with callbacks, interfaces seen as others (#2999, #3003, #3012, #3014, #3016)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type S_t8b4 = { user: string; tags: string[]; at?: number }; function use_t8b4(f: (k: string) => S_t8b4) { return f("k").tags.length; } const b_t8b4 = (k: string) => { const tags = [k]; return { user: k, tags }; }; note(use_t8b4(b_t8b4)); const e_t8b4 = () => ({ user: "x", tags: [] as string[] }); const ff_t8b4: () => S_t8b4 = e_t8b4; note(ff_t8b4().user);
check("t8b4", "1|x|");

type Fn_t8g5 = (x: number) => number | Fn_t8g5; const f_t8g5: Fn_t8g5 = (x) => x > 1 ? 1 : f_t8g5; note(f_t8g5(2)); type Node2_t8g5 = { v: number; f: (n_t8g5: Node2_t8g5) => Node2_t8g5 }; const n_t8g5: Node2_t8g5 = { v: 1, f: (m) => ({ ...m, v: m.v + 1 }) }; note(n_t8g5.f(n_t8g5).v);
check("t8g5", "1|2|");

interface U_t8g6 { s(x: unknown): unknown } const q_t8g6: U_t8g6 = { s: (x: unknown) => x }; note(q_t8g6.s("me")); interface P_t8g6<T> { s(): T } const p_t8g6: P_t8g6<string> = { s: () => "k" }; const r_t8g6: P_t8g6<unknown> = p_t8g6; note(r_t8g6.s()); const l_t8g6: P_t8g6<unknown>[] = [p_t8g6]; note(l_t8g6[0].s());
check("t8g6", "me|k|k|");

interface P_t8g7<T> { v: T } const p_t8g7: P_t8g7<string> = { v: "k" }; const r_t8g7: P_t8g7<unknown> = p_t8g7; note(r_t8g7.v); class B_t8g7<T> { constructor(public v: T) {} get(): T { return this.v; } }
check("t8g7", "k|");

interface P_t8g8<T> { s(a: unknown): T | undefined } class K_t8g8 implements P_t8g8<string> { s(a: unknown) { return typeof a === "string" ? a : undefined; } } const p_t8g8: P_t8g8<string> = new K_t8g8(); const r_t8g8: P_t8g8<unknown> = p_t8g8; note(r_t8g8.s("a"), r_t8g8.s(1));
check("t8g8", "a undefined|");

class A_t8i2 { n: string; constructor(n: string) { this.n = n; } hi() { return "hi " + this.n; } } interface H_t8i2 { n: string; hi(): string } interface P_t8i2<T> { v: T; get(): T; put(x: T): void } class B_t8i2<T> implements P_t8i2<T> { v: T; constructor(v: T) { this.v = v; } get() { return this.v; } put(x: T) { this.v = x; } }
const p_t8i2: P_t8i2<A_t8i2> = new B_t8i2(new A_t8i2("x")); const h_t8i2: P_t8i2<H_t8i2> = p_t8i2; note(h_t8i2.v.hi(), h_t8i2.get().hi()); p_t8i2.put(new A_t8i2("y")); note(h_t8i2.v.n, h_t8i2.get().n); function show_t8i2(b: P_t8i2<unknown>) { return typeof b.v; } note(show_t8i2(new B_t8i2(3) as P_t8i2<number>), show_t8i2(new B_t8i2("s") as P_t8i2<string>));
check("t8i2", "hi x hi x|y y|number string|");

type Mw_t8j1<T> = (ctx: T, next: Mw_t8j1<T> | null) => string; const a_t8j1: Mw_t8j1<number> = (c, n) => "a" + c + (n ? n(c + 1, null) : ""); note(a_t8j1(1, (c) => "b" + c));
type St_t8j1 = (s: string) => { out: string; next: St_t8j1 | null }; const s1_t8j1: St_t8j1 = (s) => ({ out: s + "1", next: s2_t8j1 }); const s2_t8j1: St_t8j1 = (s) => ({ out: s + "2", next: null }); let st_t8j1: St_t8j1 | null = s1_t8j1; let r_t8j1 = ""; while (st_t8j1) { const o: { out: string; next: St_t8j1 | null } = st_t8j1("x"); r_t8j1 += o.out; st_t8j1 = o.next; } note(r_t8j1);
check("t8j1", "a1b2|x1x2|");

print("done.");
