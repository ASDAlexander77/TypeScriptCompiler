// ...those -mm=own refuses: a function giving a number, put where one giving an integer was, keeps its fraction (#2946)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function f_fr13(h: () => number) { let g = () => 1; g = h; return g(); } note(f_fr13(() => 2.5));
check("fr13", "2.5|");

function f_fr17(k: number, b: boolean) { let g = b ? () => 1 : () => 2; g = () => k; return g(); } note(f_fr17(2.5, true));
check("fr17", "2.5|");

print("done.");
