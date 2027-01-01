// ...those -mm=own refuses: a field named #c is made a number where a fraction is stored in it, as any other (#2971)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class T_vb11 { #c; constructor() { this.#c = 0; } put(v: number) { this.#c = v / 2; return this.#c; } } note(new T_vb11().put(5));
check("vb11", "2.5|");

class T_vb12 { c; constructor() { this.c = 0; } put(v: number) { this.c = v / 2; return this.c; } } note(new T_vb12().put(5));
check("vb12", "2.5|");

print("done.");
