// ...those -mm=own refuses: a function field assigned through an interface whose object is a class or a literal, and functions kept before that (#2954, #2965)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

interface I_ie1 { f: (a: number) => number } class C_ie1 { k: number; f: (a: number) => number; constructor(k: number) { this.k = k; this.f = a => a * k; } } function take_ie1(): (a: number) => number { const i: I_ie1 = new C_ie1(7); return i.f; } const g_ie1 = take_ie1(); note(g_ie1(2)); note(take_ie1()(3));
check("ie1", "14|21|");

interface I_ie2 { f: (a: number) => number } class C_ie2 { k = 3; f(a: number) { return a * this.k; } } function take_ie2(): (a: number) => number { const c = new C_ie2(); const i: I_ie2 = c; c.k = 5; return i.f.bind(c); } note(take_ie2()(2));
check("ie2", "10|");

interface I_ie3 { f: (a: number) => number } class C_ie3 { f: (a: number) => number = a => a; } function use_ie3(g: (a: number) => number, i: I_ie3) { i.f = a => a * 100; return g(1) + i.f(1); } const k_ie3 = 2; const c_ie3 = new C_ie3(); c_ie3.f = a => a + k_ie3; note(use_ie3((c_ie3 as I_ie3).f, c_ie3)); note(c_ie3.f(1));
check("ie3", "103|100|");

interface I_ie4 { f: (a: number) => number } const fs_ie4: ((a: number) => number)[] = []; class C_ie4 { f: (a: number) => number = a => a; } const i_ie4: I_ie4 = new C_ie4(); for (let n_ie4 = 0; n_ie4 < 4; n_ie4++) { fs_ie4.push(i_ie4.f); i_ie4.f = a => a + n_ie4 * 10; } note(fs_ie4.length); let t_ie4 = 0; for (const f_ie4 of fs_ie4) t_ie4 += f_ie4(1); note(t_ie4);
check("ie4", "4|34|");

interface Log_ie5 { write: (s: string) => void } class L_ie5 implements Log_ie5 { out: string[] = []; write: (s: string) => void = s => { this.out.push(s); }; } function tag_ie5(l: Log_ie5, t: string) { const w = l_ie5.write; l_ie5.write = s => w(t + s); } const l_ie5 = new L_ie5(); tag_ie5(l_ie5, "a:"); tag_ie5(l_ie5, "b:"); l_ie5.write("x"); note(l_ie5.out[0]);
check("ie5", "a:b:x|");

interface I_ie6 { f: (a: number) => number } const o_ie6 = { f: (a: number) => a + 1 }; const i_ie6: I_ie6 = o_ie6; const old_ie6 = i_ie6.f; o_ie6.f = a => a * 50; note(old_ie6(1), i_ie6.f(1), o_ie6.f(1));
check("ie6", "2 50 50|");

interface I_ie7 { f: (a: number) => number } const o_ie7 = { n: 3, f(a: number) { return a * this.n; } }; const i_ie7: I_ie7 = o_ie7; const g_ie7 = i_ie7.f; o_ie7.n = 4; note(i_ie7.f(2)); note(typeof g_ie7);
check("ie7", "8|function|");

interface I_ie8 { f: () => string } class A_ie8 { f: () => string = () => "a"; } class B_ie8 { f: () => string = () => "b"; } const xs_ie8: I_ie8[] = [new A_ie8(), new B_ie8()]; const t_ie8 = xs_ie8[0].f; xs_ie8[0].f = xs_ie8[1].f; xs_ie8[1].f = t_ie8; note(xs_ie8[0].f(), xs_ie8[1].f());
check("ie8", "b a|");

interface I_ie9 { f: () => string } class A_ie9 { f: () => string = () => "a"; } class B_ie9 { f: () => string = () => "b"; } function swap_ie9(x: I_ie9, y: I_ie9) { [x.f, y.f] = [y.f, x.f]; } const a_ie9 = new A_ie9(); const b_ie9 = new B_ie9(); swap_ie9(a_ie9, b_ie9); note(a_ie9.f(), b_ie9.f());
check("ie9", "b a|");

interface I_ie10 { f: (a: string) => string } function mk_ie10(p: string): I_ie10 { return { f: a => p + a }; } const i_ie10 = mk_ie10("x" + 1); const keep_ie10 = i_ie10.f; i_ie10.f = a => "new" + a; note(keep_ie10("q"), i_ie10.f("q"));
check("ie10", "x1q newq|");

interface I_ie11 { f: (a: string) => string } function mk_ie11(p: string): I_ie11 { return { f: a => p + a }; } function last_ie11() { const i = mk_ie11("x" + 2); i.f = a => "new" + a; return i.f; } const g_ie11 = last_ie11(); note(g_ie11("z"));
check("ie11", "newz|");

interface I_ie12 { n: number; f: () => number } function counter_ie12(): I_ie12 { const o: I_ie12 = { n: 0, f: () => 0 }; o.f = () => ++o.n; return o; } const c_ie12 = counter_ie12(); c_ie12.f(); c_ie12.f(); note(c_ie12.n);
check("ie12", "2|");

interface I_ie13 { f: (a: number) => number } const i_ie13: I_ie13 = { f: a => a }; const { f } = i_ie13; i_ie13.f = a => a + 9; note(f(1), i_ie13.f(1));
check("ie13", "1 10|");

interface I_ie14 { f: (a: number) => number } const i_ie14: I_ie14 = { f: a => a }; const g_ie14 = i_ie14["f"]; i_ie14["f"] = a => a + 9; note(g_ie14(1), i_ie14["f"](1));
check("ie14", "1 10|");

interface I_ie15 { f?: (a: number) => number } class C_ie15 { f?: (a: number) => number = a => a; } const c_ie15 = new C_ie15(); const i_ie15: I_ie15 = c_ie15; const g_ie15 = i_ie15.f; c_ie15.f = a => a + 9; note(g_ie15!(1), i_ie15.f!(1)); c_ie15.f = undefined; note(i_ie15.f === undefined, g_ie15!(4));
check("ie15", "1 10|true 4|");

interface I_ie16 { f?: (a: number) => number } const i_ie16: I_ie16 = {}; note(i_ie16.f === undefined); i_ie16.f = a => a + 1; note(i_ie16.f(1)); const j_ie16: I_ie16 = { f: a => a }; j_ie16.f = a => a * 3; note(j_ie16.f!(5));
check("ie16", "true|2|15|");

interface I_ie17 { f: (a: number) => number } interface J_ie17 extends I_ie17 { g: () => void } class C_ie17 implements J_ie17 { f: (a: number) => number = a => a; n = 0; g: () => void = () => { this.n++; }; } const c_ie17 = new C_ie17(); const j_ie17: J_ie17 = c_ie17; const i_ie17: I_ie17 = j_ie17; const old_ie17 = i_ie17.f; i_ie17.f = a => old_ie17(a) + 1; const og_ie17 = j_ie17.g; j_ie17.g = () => { og_ie17(); og_ie17(); }; j_ie17.g(); note(c_ie17.f(1), c_ie17.n);
check("ie17", "2 2|");

interface I_ie18 { f: (a: number) => number } const i_ie18: I_ie18 = { f: a => a }; note(i_ie18.f === i_ie18.f); const g_ie18 = i_ie18.f; note(g_ie18 === i_ie18.f); i_ie18.f = a => a + 1; note(g_ie18 === i_ie18.f);
check("ie18", "true|true|false|");

interface I_ie19<T> { map: (a: T) => T } function twice_ie19<T>(i: I_ie19<T>) { const m = i.map; i.map = a => m(m(a)); } const s_ie19: I_ie19<string> = { map: a => a + "!" }; const n_ie19: I_ie19<number> = { map: a => a * 3 }; twice_ie19(s_ie19); twice_ie19(n_ie19); note(s_ie19.map("a"), n_ie19.map(2));
check("ie19", "a!! 18|");

interface I_ie20 { f: (a: number) => number } const is_ie20: I_ie20[] = []; for (let k_ie20 = 0; k_ie20 < 3; k_ie20++) is_ie20.push({ f: a => a + k_ie20 }); is_ie20.forEach(i_ie20 => { const o = i_ie20.f; i_ie20.f = a => o(a) * 2; }); let r_ie20 = 0; for (const i_ie20 of is_ie20) r_ie20 += i_ie20.f(1); note(r_ie20);
check("ie20", "12|");

interface I_ib2 { f: (a: number) => number } const i_ib2: I_ib2 = { f: a => a }; const k_ib2 = 4; i_ib2.f = a => a + k_ib2; note(i_ib2.f(2));
check("ib2", "6|");

interface I_ib3 { f: (a: number) => number } const i_ib3: I_ib3 = { f: a => a }; function one_ib3(a: number) { return a + 1; } i_ib3.f = one_ib3; note(i_ib3.f(2));
check("ib3", "3|");

interface I_ib4 { n: number; f: (a: number) => number; s: string } function mk_ib4(k: number): I_ib4 { return { n: k, f: a => a * k, s: "x" }; } const i_ib4 = mk_ib4(3); note(i_ib4.f(2)); const old_ib4 = i_ib4.f; i_ib4.f = a => old_ib4(a) + i_ib4.n; note(i_ib4.f(2), i_ib4.s);
check("ib4", "6|9 x|");

interface I_ib5 { f: (a: number) => number } function wrap_ib5(t: I_ib5) { const f = t.f; t.f = a => f(a) + 1; } const o_ib5 = { f: (a: number) => a, z: 1 }; wrap_ib5(o_ib5); wrap_ib5(o_ib5); note(o_ib5.f(1));
check("ib5", "3|");

interface I_ib7 { f: (a: number) => number } const is_ib7: I_ib7[] = [{ f: a => a }, { f: a => a * 2 }]; for (const i_ib7 of is_ib7) { const g = i_ib7.f; i_ib7.f = a => g(a) + 10; } note(is_ib7[0].f(1), is_ib7[1].f(1));
check("ib7", "11 12|");

interface I_ib8 { n: number; f: () => number } const i_ib8: I_ib8 = { n: 1, f: () => 1 }; i_ib8.f = () => i_ib8.n + 1; i_ib8.n = 5; note(i_ib8.f());
check("ib8", "6|");

interface I_ic1 { f: (a: number) => number } class C_ic1 { f: (a: number) => number = a => a; } function wrap_ic1(t: I_ic1) { const f = t.f; t.f = a => f(a) + 1; } const o_ic1 = new C_ic1(); wrap_ic1(o_ic1); note(o_ic1.f(1)); wrap_ic1(o_ic1); note(o_ic1.f(1));
check("ic1", "2|3|");

interface I_ic2 { f: (a: number) => number } class C_ic2 { f: (a: number) => number = a => a; } const i_ic2: I_ic2 = new C_ic2(); const old_ic2 = i_ic2.f; function two_ic2(a: number) { return a * 2; } i_ic2.f = two_ic2; note(old_ic2(3), i_ic2.f(3));
check("ic2", "3 6|");

interface I_ic3 { f: (a: number) => number } class C_ic3 { f: (a: number) => number = a => a; } const c_ic3 = new C_ic3(); const i_ic3: I_ic3 = c_ic3; const old_ic3 = i_ic3.f; c_ic3.f = a => a * 5; note(old_ic3(3), i_ic3.f(3));
check("ic3", "3 15|");

class C_ic4 { f: (a: number) => number = a => a; } const c_ic4 = new C_ic4(); const old_ic4 = c_ic4.f; c_ic4.f = a => old_ic4(a) + 1; note(c_ic4.f(3));
check("ic4", "4|");

type I_ic5 = { f: (a: number) => number }; const c_ic5 = { f: (a: number) => a }; const i_ic5: I_ic5 = c_ic5; const old_ic5 = i_ic5.f; i_ic5.f = a => old_ic5(a) + 1; note(i_ic5.f(3), c_ic5.f(3));
check("ic5", "4 4|");

interface I_ic6 { f: (a: number) => number } class C_ic6 { k = 2; f(a: number) { return a * this.k; } } const i_ic6: I_ic6 = new C_ic6(); const old_ic6 = i_ic6.f; note(old_ic6.call(new C_ic6(), 3));
check("ic6", "6|");

interface I_ic7 { f: (a: number) => number } const o_ic7 = { f: (a: number) => a }; const i_ic7: I_ic7 = o_ic7; const old_ic7 = i_ic7.f; o_ic7.f = a => a * 7; note(old_ic7(3), i_ic7.f(3));
check("ic7", "3 21|");

interface H_if4 { on?: (s: string) => void; n: number } class C_if4 implements H_if4 { on?: (s: string) => void; n = 0; } const c_if4 = new C_if4(); const h_if4: H_if4 = c_if4; let r_if4 = ""; h_if4.on = s => { r_if4 += s; }; h_if4.on("x"); c_if4.on!("y"); note(r_if4);
check("if4", "xy|");

interface H_if5 { on?: (s: string) => void } const h_if5: H_if5 = {}; let r_if5 = ""; h_if5.on = s => { r_if5 += s; }; h_if5.on("x"); if (h_if5.on) h_if5.on("y"); h_if5.on?.("z"); note(r_if5);
check("if5", "xyz|");

interface H_if6 { on?: () => void } function fire_if6(h: H_if6) { h_if6.on?.(); } const h_if6: H_if6 = {}; fire_if6(h_if6); let n_if6 = 0; h_if6.on = () => { n_if6++; }; fire_if6(h_if6); fire_if6(h_if6); h_if6.on = undefined; fire_if6(h_if6); note(n_if6);
check("if6", "2|");

interface H_if7 { on?: () => void; off?: () => void } const h_if7: H_if7 = { on: () => {} }; let n_if7 = ""; h_if7.on = () => { n_if7 += "on"; }; h_if7.off = () => { n_if7 += "off"; }; h_if7.on(); h_if7.off(); note(n_if7);
check("if7", "onoff|");

interface H_ig1 { on?: () => void } function fire_ig1(h: H_ig1) { h_ig1.on?.(); } const h_ig1: H_ig1 = {}; fire_ig1(h_ig1); note("ok"); let n_ig1 = 0; h_ig1.on = () => { n_ig1++; }; fire_ig1(h_ig1); note(n_ig1);
check("ig1", "ok|1|");

interface H_ig2 { on?: () => void } function fire_ig2(h: H_ig2) { h_ig2.on?.(); } const h_ig2: H_ig2 = {}; let n_ig2 = 0; h_ig2.on = () => { n_ig2++; }; fire_ig2(h_ig2); note(n_ig2); h_ig2.on = undefined; note("set"); note(h_ig2.on === undefined); fire_ig2(h_ig2); note(n_ig2);
check("ig2", "1|set|true|1|");

interface H_ig3 { on?: () => void } const h_ig3: H_ig3 = { on: () => { note("first"); } }; h_ig3.on!(); h_ig3.on = () => { note("second"); }; h_ig3.on!();
check("ig3", "first|second|");

interface H_ig5 { on?: () => void } const h_ig5: H_ig5 = {}; h_ig5.on = undefined; note(h_ig5.on === undefined); h_ig5.on = () => { note("x"); }; h_ig5.on();
check("ig5", "true|x|");

interface H_ig7 { on?: (s: string) => string } class K_ig7 { p = "k"; m(s: string) { return this.p + s; } } const k_ig7 = new K_ig7(); const h_ig7: H_ig7 = { on: s => k_ig7.m(s) }; const old_ig7 = h_ig7.on; h_ig7.on = s => old_ig7!(s) + "+"; k_ig7.p = "z"; note(h_ig7.on("1")); const { on } = h_ig7; h_ig7.on = undefined; note(on!("2"), h_ig7.on === undefined, h_ig7.on?.("3") === undefined);
check("ig7", "z1+|z2+ true true|");

interface H_ig8 { a?: () => number; b: () => number } class C_ig8 implements H_ig8 { a?: () => number; b: () => number = () => 1; } function all_ig8(hs: H_ig8[]) { let t = 0; for (const h of hs) { t += h.b(); if (h.a) t += h.a(); h.a = () => 10; h.b = () => 100; } for (const h of hs) { t += h.b() + h.a!(); } return t; } note(all_ig8([new C_ig8(), { b: () => 2 }, { a: () => 3, b: () => 4 }]));
check("ig8", "340|");

interface H_ig9 { f?: (a: number) => number } const o_ig9 = { f: (a: number) => a + 1 }; const h_ig9: H_ig9 = o_ig9; note(h_ig9.f!(1)); let r_ig9 = "set"; h_ig9.f = a => a * 7; note(o_ig9.f(2), h_ig9.f(2), r_ig9);
check("ig9", "2|14 14 set|");

interface H_ig10 { f?(a: number): number; g?: () => void } const h_ig10: H_ig10 = { f(a) { return a + 1; } }; let n_ig10 = 0; h_ig10.g = () => { n_ig10++; }; h_ig10.g(); note(h_ig10.f!(1), n_ig10);
check("ig10", "2 1|");

interface I_ia2 { f: (x: number) => number } const o_ia2: I_ia2 = { f: (x) => x }; function set_ia2(i: I_ia2, k: number) { i.f = (x) => x * k; } set_ia2(o_ia2, 4); note(o_ia2.f(2));
check("ia2", "8|");

interface I_ia5 { f?: (n: number) => void } class A_ia5 { f?: (n: number) => void; } const i_ia5: I_ia5 = new A_ia5(); let s_ia5 = 0; i_ia5.f = (n) => { s_ia5 += n; }; i_ia5.f?.(5); note(s_ia5);
check("ia5", "5|");

print("done.");
