// ...those -mm=own refuses: a variable, a field, an element or a result whose type a plain function gave holds a closure (#2945)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const os_fp7 = [{ h: (a: number) => a + 1 }]; function set_fp7(k: number) { os_fp7.push({ h: (a: number) => a * k }); os_fp7[0].h = (a: number) => a - k; } set_fp7(5); note(os_fp7[0].h(3), os_fp7[1].h(3));
check("fp7", "-2 15|");

function base_fp10(a: number) { return a + 1; } function f_fp10(k: number) { let p = base_fp10; p = (a: number) => a * k; const ps = [base_fp10, base_fp10]; ps[1] = p; return p(3) + ps[1](3); } note(f_fp10(5));
check("fp10", "30|");

const hs_fp13: { [k: string]: number } = {}; let fs_fp13 = [() => 0]; function add_fp13(k: number) { fs_fp13 = [...fs_fp13, () => k]; } add_fp13(3); add_fp13(4); let s_fp13 = 0; for (const f_fp13 of fs_fp13) s_fp13 = s_fp13 * 10 + f_fp13(); note(s_fp13);
check("fp13", "34|");

let p_fp15 = function (a: number) { return a + 1; }; for (let i_fp15 = 2; i_fp15 < 4; i_fp15++) { const was = p_fp15; p_fp15 = function (a: number) { return was(a) * i_fp15; }; } note(p_fp15(1));
check("fp15", "12|");

function pick_fp25(i: number) { const a = [() => "x", () => "y"]; return a[i]; } note(pick_fp25(1)(), pick_fp25(0)());
check("fp25", "y x|");

const [f1, f2] = [(a: number) => a + 1, (a: number) => a + 2]; note(f1(1), f2(1)); let [g1] = [(a: number) => a + 1]; function s2_fp28(k: number) { g1 = (a: number) => a * k; } s2_fp28(4); note(g1(5));
check("fp28", "2 3|20|");

let { h } = { h: (a: number) => a + 1 }; function set_fp29(k: number) { h = (a: number) => a * k; } set_fp29(4); note(h(5));
check("fp29", "20|");

let a1_fp31: any = () => 1; function set_fp31(k: number) { a1_fp31 = () => k; } set_fp31(9); note(a1_fp31());
check("fp31", "9|");

class R_fp33 { items = [{ name: "a", run: (n: number) => n + 1 }]; add(k: number) { this.items.push({ name: "b", run: (n: number) => n * k }); } all(n: number) { let s = ""; for (const i of this.items) s += i.name + i.run(n) + ";"; return s; } } const r_fp33 = new R_fp33(); r_fp33.add(6); note(r_fp33.all(2));
check("fp33", "a3;b12;|");

class T_fp34 { static items = [{ run: (n: number) => n + 1 }]; static one = { run: (n: number) => n }; } function add_fp34(k: number) { T_fp34.items.push({ run: (n: number) => n * k }); T_fp34.one.run = (n: number) => n - k; } add_fp34(6); note(T_fp34.items[1].run(2), T_fp34.one.run(2), T_fp34.items[0].run(2));
check("fp34", "12 -4 3|");

const cfg_fp35 = { on: { click: (n: number) => n + 1 }, list: [{ f: () => 1 }] }; function set_fp35(k: number) { cfg_fp35.on.click = (n: number) => n * k; cfg_fp35.list[0].f = () => k; cfg_fp35.list.push({ f: () => k + 1 }); } set_fp35(4); note(cfg_fp35.on.click(5), cfg_fp35.list[0].f(), cfg_fp35.list[1].f());
check("fp35", "20 4 5|");

interface Cmd_fp37 { name: string; run: (n: number) => number; } const cs_fp37 = [{ name: "x", run: (n: number) => n + 1 }]; function use_fp37(l: Cmd_fp37[]) { return l[0].run(3); } note(use_fp37(cs_fp37));
check("fp37", "4|");

function mk_cf10(a: number) { return (b: number) => a + b; } function mk2_cf10(k: string) { return (b: number) => k.length + b; } function f_cf10() { let g = mk_cf10; g = (x: number) => mk2_cf10("abc" + x); return g(1)(1); } note(f_cf10());
check("cf10", "5|");

function two_cf15<T>(a: T, b: T) { return [a, b]; } function f_cf15(k: number) { const r = two_cf15((a: number) => (b: number) => a + b, (a: number) => (b: number) => a * b * k); return r[0](2)(3) + r[1](2)(3); } note(f_cf15(2));
check("cf15", "17|");

print("done.");
