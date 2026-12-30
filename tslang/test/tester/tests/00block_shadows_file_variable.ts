// A block's variable of the name of one of the file: each function reads its own (#2758, #2760)
let got = "";
function put(text: any) { got += `${text};`; }

const h = 1;
{ const h = "s"; put(h); { const h = 2.5; const f = () => h + 1; put(f()); } const g = () => h + "x"; put(g()); }
function readsH() { return h + 1; }
put(readsH());

let i = "file";
for (let i = 0; i < 2; i++) { const t = () => i + 1; put(t()); }
function readsI() { return i + "!"; }
put(readsI());

const x = [1, 2];
for (const x of ["a", "b"]) { put(x); }
function readsX() { return x.length; }
put(readsX());

const e = 5;
try { throw 1; } catch (e) { put("c"); }
function readsE() { return e + 1; }
put(readsE());

function readsLater() { return later + 1; }
{ const later = "l"; put(later); }
const later = 7;
put(readsLater());

const call = () => 1;
for (const x of [1]) { const call = (a: number) => a + 5; put(call(x)); }
function calls() { return call(); }
put(calls());

const make = () => ({ f: () => 1 });
{ const make = () => ({ f: () => "t" }); put(make().f()); }
{ const make = () => ({ g: () => 3 }); put(make().g()); }
class Reads { m() { return make().f(); } }
put(new Reads().m());

{ const same = <T>(v: T) => v; put("n" + same(5) + same("t")); }
{ const same = <T>(v: T) => [v]; put("n" + same(5).length); }
assert(got == "s;3.5;sx;2;1;2;file!;a;b;2;c;6;l;8;6;1;t;3;1;n5t;n1;", got);
print("done.");
