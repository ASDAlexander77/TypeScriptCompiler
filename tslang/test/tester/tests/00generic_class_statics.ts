// the static fields and blocks of a generic class: once, where the class is (#2961, #2968)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class B_ub1<T> { static f = (a: number) => a + 7; v: T; constructor(v: T) { this.v = v; } } note(B_ub1.f(3), new B_ub1("x").v);
check("ub1", "10 x|");

class B_ub2<T> { static f = (a: number) => a + 7; static n = 0; static inc = () => { B_ub2.n++; return B_ub2.n; }; v: T; constructor(v: T) { this.v = v; B_ub2.inc(); } } const q1_ub2 = new B_ub2("x"); const q2_ub2 = new B_ub2(3); note(B_ub2.f(3), q1_ub2.v, q2_ub2.v);
check("ub2", "10 x 3|");

class B_ub3<T> { static make = function (a: number) { return a * 2; }; w = (x: T) => x; v: T; constructor(v: T) { this.v = v; } } note(B_ub3.make(3), new B_ub3("x").w("q"), new B_ub3(1).w(5));
check("ub3", "6 q 5|");

class B_ub4<T> { static tab = [(a: number) => a + 1, (a: number) => a + 2]; v: T; constructor(v: T) { this.v = v; } go() { return B_ub4.tab[1](this.v as any as number); } } note(new B_ub4(5).go(), new B_ub4(6.5).go()); const s_ub4 = new B_ub4("s"); note(s_ub4.v);
check("ub4", "7 8.5|s|");

class B_ub5<T> { static o = { f: (a: number) => a + 1 }; v: T; constructor(v: T) { this.v = v; } } note(B_ub5.o.f(1), new B_ub5("s").v, new B_ub5(2).v);
check("ub5", "2 s 2|");

function mk_ub6(t: string) { note("init", t); return t + "!"; } class B_ub6<T> { static a = mk_ub6("a"); static b = [mk_ub6("b")]; v: T; constructor(v: T) { this.v = v; } } note(B_ub6.a); const x_ub6 = new B_ub6("x"); const y_ub6 = new B_ub6(3); note(x_ub6.v, y_ub6.v, B_ub6.b[0]);
check("ub6", "init a|init b|a!|x 3 b!|");

let n_ub7 = 0; class C_ub7<T> { static id = ++n_ub7; static next = () => ++n_ub7; v: T; constructor(v: T) { this.v = v; } } note(C_ub7.id, new C_ub7("s").v, new C_ub7(1).v, C_ub7.next(), C_ub7.id);
check("ub7", "1 s 1 2 1|");

class D_ub8<T> { static list: string[] = []; static reg = (s: string) => { D_ub8.list.push(s); return D_ub8.list.length; }; v: T; constructor(v: T) { this.v = v; D_ub8.reg("x"); } } note(D_ub8.reg("q")); const a_ub8 = new D_ub8("s"); const b_ub8 = new D_ub8(2); note(D_ub8.list.length, a_ub8.v, b_ub8.v);
check("ub8", "1|3 s 2|");

let n_ub9 = 5; class E_ub9<T> { static a = n_ub9; static { note("block", E_ub9.a, n_ub9); } static { E_ub9.a += 1; } v: T; constructor(v: T) { this.v = v; } } n_ub9 = 7; note(E_ub9.a, new E_ub9("s").v, new E_ub9(1).v, E_ub9.a);
check("ub9", "block 5 5|6 s 1 6|");

let k_ub11 = 2; namespace N_ub11 { export class G<T> { static q = k_ub11 * 10; static up = () => { k_ub11++; return G.q + k_ub11; }; v: T; constructor(v: T) { this.v = v; } } } k_ub11 = 4; note(N_ub11.G.q, N_ub11.G.up(), new N_ub11.G("z").v);
check("ub11", "20 25 z|");

const base_ub12 = ["a", "b"]; class H_ub12<T> { static names = base_ub12.length; static m = { s: base_ub12[1] }; v: T; constructor(v: T) { this.v = v; } size() { return H_ub12.names; } } note(new H_ub12(1).size(), H_ub12.m.s, new H_ub12("s").size());
check("ub12", "2 b 2|");

const cfg_ub13 = { n: 3 }; class Base_ub13 { static z = cfg_ub13.n; } class I_ub13<T> extends Base_ub13 { static y = cfg_ub13.n + Base_ub13.z; v: T; constructor(v: T) { super(); this.v = v; } } note(I_ub13.y, I_ub13.z, new I_ub13(true).v);
check("ub13", "6 3 true|");

print("done.");
