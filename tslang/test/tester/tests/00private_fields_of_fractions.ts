// a field named #c is made a number where a fraction is stored in it, as any other (#2971)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class T_vb1 { #c = 0; get f() { return this.#c; } set f(v: number) { this.#c = v / 2; } } const t_vb1 = new T_vb1(); t_vb1.f = 5; note(t_vb1.f);
check("vb1", "2.5|");

class T_vb2 { c = 0; get f() { return this.c; } set f(v: number) { this.c = v / 2; } } const t_vb2 = new T_vb2(); t_vb2.f = 5; note(t_vb2.f);
check("vb2", "2.5|");

class T_vb3 { #c = 0; put(v: number) { this.#c = v / 2; return this.#c; } } note(new T_vb3().put(5));
check("vb3", "2.5|");

class T_vb4 { static #c = 0; static put(v: number) { T_vb4.#c = v / 2; return T_vb4.#c; } } note(T_vb4.put(5));
check("vb4", "2.5|");

class T_vb5 { static c = 0; static put(v: number) { T_vb5.c = v / 2; return T_vb5.c; } } note(T_vb5.put(5));
check("vb5", "2.5|");

class T_vb6 { #c = 0; add(v: number) { this.#c += v; return this.#c; } } note(new T_vb6().add(2.5));
check("vb6", "2.5|");

class T_vb7 { private c = 0; put(v: number) { this.c = v / 2; return this.c; } } class U_vb7 extends T_vb7 { d = 1; go() { this.d = 0.5; return this.d; } } note(new U_vb7().put(5), new U_vb7().go());
check("vb7", "2.5 0.5|");

class T_vb8 { #l = [0]; put(v: number) { this.#l.push(v / 2); return this.#l[1]; } } note(new T_vb8().put(5));
check("vb8", "2.5|");

class T_vb9 { #o = { n: 0 }; put(v: number) { this.#o.n = v / 2; return this.#o.n; } } note(new T_vb9().put(5));
check("vb9", "2.5|");

const o_vb10 = { _v: 1, get v() { return this._v; }, set v(x: number) { this._v = x / 2; } }; o_vb10.v = 5; note(o_vb10.v);
check("vb10", "2.5|");

print("done.");
