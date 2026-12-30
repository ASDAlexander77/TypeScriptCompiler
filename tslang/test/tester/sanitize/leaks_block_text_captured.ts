// A text or an object made in a block of the file, captured there by a closure or a class (#2762: each turn's leaked)
function r(n: number) { return n; }
let n = 0;
for (let i = 0; i < 5; i++) { const k = "c" + r(i); const f = () => k; n += f().length; }
for (let i = 0; i < 5; i++) { const k = { a: "x" + r(i) }; const f = () => k; n += f().a.length; }
for (let i = 0; i < 5; i++) { const k = "d" + r(i); class C { h() { return k; } } n += new C().h().length; }
assert(n == 30);
print("done.");
