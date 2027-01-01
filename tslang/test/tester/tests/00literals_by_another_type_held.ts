// ...those -mm=own refuses: a literal with captures given where another literal gave the type (#2964)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function mk_oz7(k: string) { let p = (a: string) => ({ n: a, r: (b: string) => a + b }); p = (a: string) => ({ n: k, r: (b: string) => a + b + k }); const x = p("q" + k); return x.n + x.r("w"); } note(mk_oz7("k" + 1)); note(mk_oz7("k" + 2));
check("oz7", "k1qk1wk1|k2qk2wk2|");

function mk_oz11(k: string, n: number) { let p = (a: string) => ({ r: (b: string) => a + b + k }); p = (a: string) => ({ r: (b: string) => b + n }); const x = p("z" + n); return x.r("w"); } note(mk_oz11("k" + 1, 5)); note(mk_oz11("k" + 2, 6));
check("oz11", "w5|w6|");

function run_oz13(o: { f: (a: string) => string; g: () => void }) { o.g(); return o.f("v"); } function t_oz13(p: string) { let n = 0; const s = run_oz13({ f: a => p + a + n, g: () => { n = 5; } }); return s + n; } note(t_oz13("p" + 1));
check("oz13", "p1v55|");

const ms_oz14: { [k: string]: { go: (s: string) => string } }[] = []; function make_oz14(k: string) { return [{ go: (s: string) => s + k }, { go: (s: string) => k + k + s }]; } const l_oz14 = make_oz14("m" + 1); note(l_oz14[0].go("a") + l_oz14[1].go("b")); l_oz14[0] = { go: s => s }; note(l_oz14[0].go("c"));
check("oz14", "am1m1m1b|c|");

print("done.");
