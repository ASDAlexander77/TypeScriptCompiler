// a literal with captures given where another literal gave the type (#2964)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function f_oz1(k: number) { const p = (a: number) => ({ r: (b: number) => a * b * k }); return p(2).r(3); } note(f_oz1(2));
check("oz1", "12|");

function f_oz2(k: number) { const p = (a: number) => ({ r: (b: number) => a * b * k }); const o = p(2); return o.r(3) + o.r(1); } note(f_oz2(2)); note(f_oz2(3));
check("oz2", "16|24|");

function f_oz3(k: number) { let p = (a: number) => ({ r: (b: number) => a + b }); p = (a: number) => ({ r: (b: number) => a * b * k }); return p(2).r(3); } note(f_oz3(2));
check("oz3", "12|");

function f_oz4(k: number) { let p = (a: number) => ({ r: (b: number) => a + b + k }); const o = p(1); p = (a: number) => ({ r: (b: number) => a * b * k }); return p(2).r(3) + o.r(1); } note(f_oz4(2));
check("oz4", "16|");

function mk_oz5(k: number) { let p = (a: number) => ({ r: (b: number) => a + b }); p = (a: number) => { const o = { r: (b: number) => a * b * k }; return o; }; return p(2).r(3); } note(mk_oz5(2));
check("oz5", "12|");

function mk_oz6(k: number) { let o = { r: (b: number) => b + k }; const m = k * 2; o = { r: (b: number) => b * k * m }; return o.r(2); } note(mk_oz6(3));
check("oz6", "36|");

function f_oz8(c: boolean, k: number) { const g = c ? (a: number) => ({ r: (b: number) => a + b }) : (a: number) => ({ r: (b: number) => a * b * k }); return g(2).r(3); } note(f_oz8(true, 5), f_oz8(false, 5));
check("oz8", "5 30|");

function f_oz9(k: number) { const xs = [{ r: (b: number) => b + k }]; const m = k + 1; xs.push({ r: (b: number) => b * k * m }); let t = 0; for (const x of xs) t += x.r(2); return t; } note(f_oz9(3));
check("oz9", "29|");

function mk_oz10(k: string, n: number) { let p = (a: number) => ({ r: (b: number) => "" + (a + b) }); p = (a: number) => ({ r: (b: number) => k + a + b }); const x = p(n); return x.r(1) + x.r(2); } note(mk_oz10("k" + 1, 5)); note(mk_oz10("k" + 2, 6));
check("oz10", "k151k152|k261k262|");

class H_oz12 { o = { f: (a: string) => a }; set(p: string) { this.o = { f: a => p + a }; } } const h_oz12 = new H_oz12(); note(h_oz12.o.f("1")); h_oz12.set("x" + 1); note(h_oz12.o.f("2")); h_oz12.set("y" + 1); note(h_oz12.o.f("3"));
check("oz12", "1|x12|y13|");

function run_oz13(o: { f: (a: string) => string; g: () => void }) { o.g(); return o.f("v"); } function t_oz13(p: string) { let n = 0; const s = run_oz13({ f: a => p + a + n, g: () => { n = 5; } }); return s + n; } note(t_oz13("p" + 1));
check("oz13", "p1v55|");

function pick_oz15(c: boolean, k: string, n: number) { const o = c ? { v: n, f: (s: string) => s + k } : { v: 0, f: (s: string) => s + n }; return o.f("s") + o.v; } note(pick_oz15(true, "k" + 1, 4), pick_oz15(false, "k" + 1, 4));
check("oz15", "sk14 s40|");

print("done.");
