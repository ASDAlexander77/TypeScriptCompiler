// a function field assigned through an interface whose object is a class or a literal, and functions kept before that (#2954, #2965)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

interface I_ib1 { f: (a: number) => number } function put_ib1(t: I_ib1, k: number) { t.f = a => a * k; } const o_ib1 = { f: (a: number) => a }; put_ib1(o_ib1, 3); note(o_ib1.f(2));
check("ib1", "6|");

interface I_ib6 { on: () => void } class B_ib6 { on: () => void = () => {}; } let s_ib6 = ""; function hook_ib6(t: I_ib6, n: string) { t.on = () => { s_ib6 += n; }; } const b_ib6 = new B_ib6(); const o_ib6 = { on: () => {} }; hook_ib6(b_ib6, "b"); hook_ib6(o_ib6, "o"); b_ib6.on(); o_ib6.on(); note(s_ib6);
check("ib6", "bo|");

interface I_if1 { x?: number; s?: string } const i_if1: I_if1 = {}; i_if1.x = 5; i_if1.s = "a"; note(i_if1.x, i_if1.s);
check("if1", "5 a|");

interface I_if2 { x?: number; n: number } function mk_if2(): I_if2 { return { n: 1 }; } const i_if2 = mk_if2(); i_if2.x = 5; note(i_if2.x, i_if2.n);
check("if2", "5 1|");

type T_if3 = { f?: (a: number) => number; n?: number }; const t_if3: T_if3 = {}; t_if3.f = a => a + 1; t_if3.n = 4; note(t_if3.f(1), t_if3.n);
check("if3", "2 4|");

interface H_if8 { on: () => void } const o_if8 = { on: () => {} }; let s_if8 = ""; function hook_if8(t: H_if8) { t.on = () => { s_if8 += "o"; }; } hook_if8(o_if8); o_if8.on(); note(s_if8);
check("if8", "o|");

type F_ig4 = (() => void) | undefined; interface H_ig4 { on?: () => void } const o_ig4: { on?: () => void } = { on: (() => { note("first"); }) as F_ig4 }; o_ig4.on!();
check("ig4", "first|");

interface I_ia1 { f: (x: number) => number } class A_ia1 { f: (x: number) => number = (x) => x; } const a_ia1 = new A_ia1(); const i_ia1: I_ia1 = a_ia1; let k_ia1 = 3; i_ia1.f = (x) => x * k_ia1; note(i_ia1.f(2), a_ia1.f(2));
check("ia1", "6 6|");

interface I_ia3 { f: () => string } class A_ia3 { f = () => "a"; } const i_ia3: I_ia3 = new A_ia3(); i_ia3.f = () => "b"; note(i_ia3.f());
check("ia3", "b|");

interface I_ia4 { f: (() => string) | null } class A_ia4 { f: (() => string) | null = null; } const i_ia4: I_ia4 = new A_ia4(); const t_ia4 = "x" + 1; i_ia4.f = () => t_ia4; if (i_ia4.f) note(i_ia4.f());
check("ia4", "x1|");

print("done.");
