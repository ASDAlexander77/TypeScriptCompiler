// ...those -mm=own refuses: plain functions in the variables of a file that exports (#2955)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const ops_uc3 = [(x: number) => x + 1, (x: number) => x * 2]; let f_uc3 = ops_uc3[0]; export function use_uc3(i: number) { f_uc3 = ops_uc3[i]; return f_uc3(10); } note(use_uc3(0), use_uc3(1));
check("uc3", "11 20|");

print("done.");
