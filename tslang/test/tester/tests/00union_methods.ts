// a method called through a union of classes, whose parameters differ (#2958)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class A_oh1 { m(x: number) { return x; } } class B_oh1 { z = ""; m(x: number, y?: number) { return y === undefined ? -x : y; } } function k_oh1(v: A_oh1 | B_oh1) { return v.m(3); } note(k_oh1(new A_oh1()), k_oh1(new B_oh1()));
check("oh1", "3 -3|");

class A_oh2 { m(x: number) { return x; } } class B_oh2 { m(x: number, y?: number) { return y === undefined ? -x : y; } } function k_oh2(v: A_oh2 | B_oh2) { return v.m(3); } note(k_oh2(new B_oh2()), k_oh2(new A_oh2()));
check("oh2", "-3 3|");

class A_oh3 { m(x: number) { return x; } } class B_oh3 { z = ""; m(x: number, y = 50) { return x + y; } } function k_oh3(v: A_oh3 | B_oh3) { return v.m(3); } note(k_oh3(new A_oh3()), k_oh3(new B_oh3()));
check("oh3", "3 53|");

class A_oh4 { m(x: number, y?: number) { return x; } } class B_oh4 { z = ""; m(x: number, y = 50) { return x + y; } } function k_oh4(v: A_oh4 | B_oh4) { return v.m(3, 4); } note(k_oh4(new A_oh4()), k_oh4(new B_oh4()));
check("oh4", "3 7|");

class A_oh5 { m(x: number, s: string) { return s + x; } } class B_oh5 { z = ""; m(x: number) { return "b" + x; } } function k_oh5(v: A_oh5 | B_oh5) { return v.m(3, "q"); } note(k_oh5(new A_oh5()), k_oh5(new B_oh5()));
check("oh5", "q3 b3|");

class A_oh6 { m(x: number | string) { return "a" + x; } } class B_oh6 { z = ""; m(x: number) { return "b" + x; } } function k_oh6(v: A_oh6 | B_oh6) { return v.m(3); } note(k_oh6(new A_oh6()), k_oh6(new B_oh6()));
check("oh6", "a3 b3|");

class A_oh7 { m(x: number) { return x; } } class B_oh7 { z = ""; m(...xs: number[]) { return xs.length * 100; } } function k_oh7(v: A_oh7 | B_oh7) { return v.m(3); } note(k_oh7(new A_oh7()), k_oh7(new B_oh7()));
check("oh7", "3 100|");

class A_oh8 { m(x?: number) { return x ?? -1; } } class B_oh8 { z = ""; m() { return 9; } } function k_oh8(v: A_oh8 | B_oh8) { return v.m(); } note(k_oh8(new A_oh8()), k_oh8(new B_oh8()));
check("oh8", "-1 9|");

class A_oh9 { m(x: number): number | undefined { return undefined; } } class B_oh9 { z = ""; m(x: number): number { return x; } } function k_oh9(v: A_oh9 | B_oh9) { return v.m(4) ?? "none"; } note(k_oh9(new A_oh9()), k_oh9(new B_oh9()));
check("oh9", "none 4|");

class A_oh10 { m(f: (x: number) => number) { return f(1); } } class B_oh10 { z = ""; m(f: (x: number) => number, k_oh10 = 3) { return f(k_oh10); } } function k_oh10(v: A_oh10 | B_oh10, t: number) { return v.m(x => x * 10 + t); } note(k_oh10(new A_oh10(), 1), k_oh10(new B_oh10(), 2));
check("oh10", "11 32|");

class A_oh11 { m(s: string) { return s; } } class B_oh11 { z = ""; m(s: string, ...r: string[]) { return s + r.length; } } function k_oh11(v: A_oh11 | B_oh11, t: string) { return v.m(t + "!", t + "?"); } for (let i_oh11 = 0; i_oh11 < 2; i_oh11++) note(k_oh11(new A_oh11(), "a" + i_oh11), k_oh11(new B_oh11(), "b" + i_oh11));
check("oh11", "a0! b0!1|a1! b1!1|");

class A_oh12 { c = 0; m(x: number) { this.c += x; } } class B_oh12 { z = ""; c = 1; m(x: number, y = 2) { this.c += x * y; return this.c; } } function k_oh12(v: A_oh12 | B_oh12) { v.m(5); note(v.c); } k_oh12(new A_oh12()); k_oh12(new B_oh12());
check("oh12", "5|11|");

class A_oh13 { m(x: number | undefined) { return x === undefined ? "u" : "n"; } } class B_oh13 { z = ""; m(x: number | null) { return x === null ? "null" : "v"; } } function k_oh13(v: A_oh13 | B_oh13) { return v.m(3); } note(k_oh13(new A_oh13()), k_oh13(new B_oh13()));
check("oh13", "n v|");

class A_oh14 { n = 1; m(x = 1) { return this.n + x; } } class B_oh14 extends A_oh14 { k = 5; m(x = 1, y = 2) { return this.k + x + y; } } function f_oh14(v: A_oh14 | B_oh14) { return v.m(); } note(f_oh14(new A_oh14()), f_oh14(new B_oh14()));
check("oh14", "2 8|");

class A_oh15 { m(x: number) { return x; } } class B_oh15 { z = ""; m(x: string) { return x; } } const v_oh15: A_oh15 | B_oh15 = new B_oh15(); note("compiles");
check("oh15", "compiles|");

print("done.");
