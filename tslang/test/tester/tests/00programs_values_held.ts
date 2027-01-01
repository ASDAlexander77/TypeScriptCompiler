// ...those -mm=own refuses: names of the library in a program, values of generators, values held as any (#3007, #3015, #3018)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const n_t7c1: any = []; n_t7c1[0] = "x"; note(n_t7c1.length, n_t7c1[0]);
check("t7c1", "1 x|");

const n_t7c2: any = ["a", "b"]; n_t7c2["1"] = "y"; note(n_t7c2["1"], n_t7c2.length, n_t7c2["0"], "1" in n_t7c2, n_t7c2["5"]);
check("t7c2", "y 2 a true undefined|");

print("done.");
