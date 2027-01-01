// ...those -mm=own refuses: a field of a union of classes, shapes, text and arrays: its length, its elements, a function in it, written (#2957)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function k_of19(v: string | string[]) { const out: string[] = []; if (typeof v === "string") out.push(v); else for (const x of v) out.push(x); return out.length; } note(k_of19("ab"), k_of19(["xy", "z"]));
check("of19", "1 2|");

print("done.");
