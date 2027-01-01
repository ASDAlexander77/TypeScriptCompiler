// programs that were run against Node, each cut to what went wrong (#2989-#3019, #3021, #3022)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type Pay_r05 = { g: number };
const ps_r05: Pay_r05[] = [{ g: 1.5 }, { g: 2.25 }];
const t_r05 = ps_r05.reduce((a, p) => ({ g: a.g + p.g }), { g: 0 });
note(t_r05.g);
check("repfix05", "3.75|");

function f_r11(k: "a" | "b") { return k + "!"; } for (const k of ["a", "b"] as const) note(f_r11(k));
check("repfix11", "a!|b!|");

interface R_r22<T> { get(): T } class Ob_r22<T> implements R_r22<T> { constructor(private v: T) {} get(): T { return this.v; } }
function comp_r22<A, B, C>(a: R_r22<A>, b: R_r22<B>, f: (a: A, b: B) => C): C { return f(a.get(), b.get()); }
note(comp_r22(new Ob_r22(20), new Ob_r22(1.5), (p, q) => p * q));
check("repfix22", "30|");

type R_r40 = { a: { r: number }; b: { r: string } }; const h_r40: { [K in keyof R_r40]: () => R_r40[K]["r"] } = { a: () => 1, b: () => "x" }; function call_r40<K extends keyof R_r40>(k: K): R_r40[K]["r"] { return (h_r40[k] as () => R_r40[K]["r"])(); } note(call_r40("a"), call_r40("b"));
check("repfix40", "1 x|");

interface R_rv22<T> { get(): T } class Ob_rv22<T> implements R_rv22<T> { constructor(private v: T) {} get(): T { return this.v; } } function one_rv22<A>(a: R_rv22<A>): A { return a.get(); } note(one_rv22(new Ob_rv22("x")), one_rv22(new Ob_rv22(1.5)));
check("repfixv22", "x 1.5|");

type F_rv36 = number | ((a: F_rv36) => F_rv36); const inc_rv36: F_rv36 = (a: F_rv36) => (typeof a === "number" ? a + 1 : 0); note(typeof inc_rv36 === "function" ? inc_rv36(1) : 0);
check("repfixv36", "2|");

print("done.");
