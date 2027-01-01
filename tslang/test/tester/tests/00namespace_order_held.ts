// ...those -mm=own refuses: the code of namespaces, and the static fields of their classes, run where they are written (#2948, #2960)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

namespace A_nv11 { export class K { static all: K[] = []; n: number; constructor(n: number) { this.n = n; K.all.push(this); } } export const one = new K(1); new K(2); } note(A_nv11.K.all.length, A_nv11.one.n);
check("nv11", "2 1|");

print("done.");
