// ...and those -mm=own refuses (#2943)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_na7() {
    const add = (a: number) => (b: number) => (c: number) => (d: number) => a * 1000 + b * 100 + c * 10 + d; note(add(1)(2)(3)(4)); const p = add(9)(8); note(p(7)(6), p(1)(2));
}
in_na7();
check("na7", "1234|9876 9812|");

function in_na14() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } const r = m([3, 4], ([a, b]) => m({ c: 5, d: "q" }, ({ c, d }) => m(a * b, e => d + (e + c)))); note(r);
}
in_na14();
check("na14", "q17|");

function in_na20() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } const deep = m(1, a => () => m(2, b => () => m(3, c => () => a + b + c))); note(deep()()());
}
in_na20();
check("na20", "6|");

print("done.");
