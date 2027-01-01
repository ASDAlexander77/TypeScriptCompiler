// a callback whose parameter is wider than what it is given: a union, `object`, a base class or an interface (#2950, #2956)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const v_ob1: number | object = { a: 1 }; note(typeof v_ob1);
check("ob1", "object|");

const k_ob3 = (v: number | string | object): string => typeof v; function each_ob3<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_ob3([5.5, "s", {}], k_ob3);
check("ob3", "number|string|object|");

const k_ob4 = (v: number | string | boolean): string => typeof v; function each_ob4<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_ob4([5.5, "s"], k_ob4);
check("ob4", "number|string|");

const k_ob6 = (v: object): string => typeof v; function each_ob6<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_ob6([{ a: 1 }], k_ob6);
check("ob6", "object|");

const k_ob7 = (v: number | object): string => typeof v; function one_ob7<T>(x: T, f: (x: T) => string) { note(f(x)); } one_ob7(5.5, k_ob7); one_ob7({ a: 1 }, k_ob7); class C_ob7 { n = 1; } one_ob7(new C_ob7(), k_ob7);
check("ob7", "number|object|object|");

const k_ob8 = (v: number | string | undefined): string => typeof v; function each_ob8<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_ob8([5.5, "s"], k_ob8); each_ob8([1, 2], k_ob8);
check("ob8", "number|string|number|number|");

class A_ob11 { n = 1; } class B_ob11 extends A_ob11 { m = 2; } const k_ob11 = (v: A_ob11): number => v.n; function each_ob11<T>(xs: T[], f: (x: T) => number) { for (const x of xs) note(f(x)); } each_ob11([new B_ob11(), new B_ob11()], k_ob11);
check("ob11", "1|1|");

const k_ob12 = (v: number | string | object, w: number): string => typeof v + w; function each_ob12<T>(xs: T[], f: (x: T, i: number) => string) { let i = 0; for (const x of xs) note(f(x, i++)); } each_ob12([5.5, "s", {}], k_ob12);
check("ob12", "number0|string1|object2|");

class A_oc1 { n = 1; } class B_oc1 extends A_oc1 { m = 2; } const k_oc1 = (v: A_oc1): number => v.n; const f_oc1: (b: B_oc1) => number = k_oc1; note(f_oc1(new B_oc1()));
check("oc1", "1|");

const k_oc2 = (v: number | string | object): string => typeof v; const f_oc2: (b: number | string) => string = k_oc2; note(f_oc2(1), f_oc2("s"));
check("oc2", "number string|");

const k_oc3 = (v: number | string | object): string => typeof v; const f_oc3: (b: number | string | { a: number }) => string = k_oc3; note(f_oc3(1), f_oc3({ a: 1 }));
check("oc3", "number object|");

const k_oc4 = (v: object): string => typeof v; const f_oc4: (b: { a: number }) => string = k_oc4; note(f_oc4({ a: 1 }));
check("oc4", "object|");

const k_oc5 = (v: number | (() => void)): string => typeof v; const f_oc5: (b: (() => void)) => string = k_oc5; note(f_oc5(() => {}));
check("oc5", "function|");

interface I_oc6 { n: number } class B_oc6 { n: number = 3; m = 2; } const k_oc6 = (v: I_oc6): number => v.n; const f_oc6: (b: B_oc6) => number = k_oc6; note(f_oc6(new B_oc6()));
check("oc6", "3|");

interface I_oc7 { n: number } class B_oc7 { n: number = 3; m = 2; } const k_oc7 = (v: I_oc7): number => v.n; function each_oc7<T>(xs: T[], f: (x: T) => number) { for (const x of xs) note(f(x)); } each_oc7([new B_oc7()], k_oc7);
check("oc7", "3|");

class A_oc9 { n = 1; } class B_oc9 extends A_oc9 { m = 2; } class C_oc9 extends A_oc9 { k = 3; } function each_oc9<T>(xs: T[], f: (x: T) => number) { for (const x of xs) note(f(x)); } each_oc9([new B_oc9(), new C_oc9()], (a: A_oc9) => a.n);
check("oc9", "1|1|");

class A_oc10 { n = 1; } class B_oc10 extends A_oc10 { m = 2; } function map2_oc10<T, R>(xs: T[], f: (x: T) => R): R[] { const r: R[] = []; for (const x of xs) r.push(f(x)); return r; } note(map2_oc10([new B_oc10()], (a: A_oc10) => a.n + 1)[0]);
check("oc10", "2|");

class A_oc11 { n = 1; } class B_oc11 extends A_oc11 { m = 2; } class L_oc11<T> { xs: T[] = []; each(f: (x: T) => number) { for (const x of this.xs) note(f(x)); } } const l_oc11 = new L_oc11<B_oc11>(); l_oc11.xs.push(new B_oc11()); l_oc11.each((a: A_oc11) => a.n);
check("oc11", "1|");

class A_oc12 { n = 1; } class B_oc12 extends A_oc12 { m = 2; } function pair_oc12<T>(a: T, b: T, f: (x: T, y: T) => number) { return f(a, b); } note(pair_oc12(new B_oc12(), new A_oc12(), (x, y) => x.n + y.n)); note(pair_oc12(new A_oc12(), new B_oc12(), (x: A_oc12, y: A_oc12) => x.n + y.n));
check("oc12", "2|2|");

function each_oc13<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_oc13([1, 2], (v: number | string) => "v" + v); each_oc13(["a"], (v: number | string) => "v" + v);
check("oc13", "v1|v2|va|");

function each_oc14<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_oc14([1, 2], (v?: number) => "v" + v); each_oc14([1], (v: number | null) => "v" + v);
check("oc14", "v1|v2|v1|");

class A_oc15 { n = 1; } class B_oc15 extends A_oc15 { m = 2; } function each_oc15<T>(f: (x: T) => number, xs: T[]) { for (const x of xs) note(f(x)); } each_oc15((a: A_oc15) => a.n, [new B_oc15()]); each_oc15((v: number | string) => 5, [1, 2]);
check("oc15", "1|5|5|");

function fold_oc16<T>(xs: T[], f: (a: T, b: T) => T): T { let r = xs[0]; for (let i = 1; i < xs.length; i++) r = f(r, xs[i]); return r; } note(fold_oc16([1, 2, 4], (a: number, b: number) => a / 2 + b)); note(fold_oc16([1, 2], (a: number | string, b: number | string) => "" + a + b));
check("oc16", "5.25|12|");

function use_oc17<T>(make: () => T, f: (x: T) => string) { note(f(make())); } use_oc17(() => 3, (v: number | string) => "v" + v); use_oc17(() => "a", (v: string | undefined) => "v" + v);
check("oc17", "v3|va|");

function outer_oc18<T>(xs: T[], f: (x: T) => number): number { let s = 0; for (const x of xs) s += f(x); return s; } note(outer_oc18([1, 2], (v: number | string) => outer_oc18(["a", "b"], (w: number | string) => 1)));
check("oc18", "4|");

function each_oc19<T>(xs: T[], f: (x: T) => number) { let s = 0; for (const x of xs) s += f(x); note(s); } each_oc19([[1, 2], [3]], (v: number[] | string) => v.length);
check("oc19", "3|");

class A_oc21 { n = 1; } class B_oc21 extends A_oc21 { m = 2; } class C_oc21 extends A_oc21 { k = 3; } const f_oc21: (x: B_oc21 | C_oc21) => number = (a: A_oc21) => a.n; note(f_oc21(new C_oc21()));
check("oc21", "1|");

function each_od1<T>(xs: T[], f: (x: T) => number) { let s = 0; for (const x of xs) s += f(x); note(s); } each_od1([[1, 2], [3]], (v: number[] | string) => v.length);
check("od1", "3|");

function each_od2<T>(xs: T[], f: (x: T) => number) { let s = 0; for (const x of xs) s += f(x); note(s); } each_od2([[1, 2], [3]], (v) => v.length);
check("od2", "3|");

const k_od3 = (v: number[] | string): number => v.length; note(k_od3([1, 2]), k_od3("abc"));
check("od3", "2 3|");

const k_od4 = (v: number[] | string): number => v.length; const a_od4 = [[1, 2], [3]]; for (const x_od4 of a_od4) note(k_od4(x_od4));
check("od4", "2|1|");

const k_od5 = (v: number[] | string): number => v.length; const f_od5: (x: number[]) => number = k_od5; note(f_od5([1, 2]));
check("od5", "2|");

const k_od6 = (v: number[] | string): number => v.length; const f_od6: (x: string) => number = k_od6; note(f_od6("abc"));
check("od6", "3|");

function k_od7(v: number[] | string): number { return v.length; } const a_od7 = [1, 2]; note(k_od7(a_od7));
check("od7", "2|");

print("done.");
