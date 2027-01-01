// ...those -mm=own refuses: lists given the type of their place, folds from a literal (#2992-#2997, #3001)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type Tree_t2c1 = Nd_t2c1 | null; interface Nd_t2c1 { key: number; left: Tree_t2c1; right: Tree_t2c1 }
function a_t2c1(root: Tree_t2c1) { const q: Nd_t2c1[] = root ? [root] : []; return q.length; }
note(a_t2c1(null), a_t2c1({ key: 1, left: null, right: null }));
check("t2c1", "0 1|");

print("done.");
