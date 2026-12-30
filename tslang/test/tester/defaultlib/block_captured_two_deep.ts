// A block's variable of the module read by a callback in a callback (#2746)
let got = "";
function put(text: string) { got += text + ";"; }

if (true) { const names = ["a", "b"]; const m = names.map((n, i) => names.filter((q) => q != n).map((q) => q + n + i).join("")); put(`${m.join(",")}`); }
{ let t = ""; const add = (s: string) => { t += s; }; ["x", "y"].forEach(a => ["1", "2"].forEach(b => add(a + b))); put(`${t}`); }
{ const k = 2; function* g() { yield* [1, 2].map(x => [x].map(y => y * k)[0]); } for (const x of g()) put(`${x}`); }
{ const k = 2; function* g() { for (const x of [1, 2]) yield [x].map(y => y * k)[0]; } for (const x of g()) put(`${x}`); }
assert(got == "ba0,ab1;x1x2y1y2;2;4;2;4;", got);
print("done.");
