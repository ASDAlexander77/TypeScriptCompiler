// ...those -mm=own refuses: lists of object literals given to a generic whose constraint says `number` (#2963)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function id_pc1<T extends { id: number }>(xs: T[], n: number): T | undefined { for (const x of xs) if (x.id === n) return x; return undefined; } const us_pc1 = [{ id: 1, n: "a" }, { id: 2, n: "b" }]; const r_pc1 = id_pc1(us_pc1, 2); note(r_pc1 ? r_pc1.n : "-");
check("pc1", "b|");

function byId_pc2<T extends { id: number }>(xs: T[], n: number): T | undefined { for (const x of xs) if (x.id === n) return x; return undefined; } const us_pc2 = [{ id: 1, n: "a" }, { id: 2, n: "b" }]; const r_pc2 = byId_pc2(us_pc2, 2); note(r_pc2 ? r_pc2.n : "-");
check("pc2", "b|");

print("done.");
