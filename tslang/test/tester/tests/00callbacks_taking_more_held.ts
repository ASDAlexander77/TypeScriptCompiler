// ...those -mm=own refuses: a callback whose parameter is wider than what it is given: a union, `object`, a base class or an interface (#2950, #2956)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const k_ob5 = (v: number | string | (() => void)): string => typeof v; function each_ob5<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_ob5([5.5, "s", () => {}], k_ob5);
check("ob5", "number|string|function|");

const k_ob9 = (v: unknown): string => typeof v; function each_ob9<T>(xs: T[], f: (x: T) => string) { for (const x of xs) note(f(x)); } each_ob9([5.5, "s", {}], k_ob9);
check("ob9", "number|string|object|");

class A_oc8 { n = 1; } class B_oc8 extends A_oc8 { m = 2; } function keep_oc8<T>(xs: T[], f: (x: T) => boolean): T[] { const r: T[] = []; for (const x of xs) if (f(x)) r.push(x); return r; } const isA_oc8 = (a: A_oc8) => a.n == 1; note(keep_oc8([new B_oc8()], isA_oc8)[0].m); note(keep_oc8([new B_oc8()], (a: A_oc8) => a.n == 1)[0].m);
check("oc8", "2|2|");

print("done.");
