// ...those -mm=own refuses: `[...] as const` made at run time, chosen by a condition and taken apart (#2973)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function f_ad4(n: number) { const t: [string, number] = ["a" + n, n]; const o = { p: t }; return o.p[0] + o.p[1]; } note(f_ad4(1));
check("ad4", "a11|");

function f_ae9(n: number, c: boolean) { return c ? ["a" + n, n] as const : ["b", 0] as const; } note(f_ae9(1, true)[0], f_ae9(1, false)[0]);
check("ae9", "a1 b|");

function f_ag5() { const item = { v: 3 }; const [key, value] = ["k" + 1, item] as [string, { v: number }]; note(key, value.v, item.v); } f_ag5();
check("ag5", "k1 3 3|");

print("done.");
