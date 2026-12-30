// A block's variable of the module read by a function in a function (#2746)
let got = "";
function put(text: string) { got += text + ";"; }

function w(n: number, f: (r: number) => number): number { return f(n); }
for (let i = 0; i < 2; i++) { put(`${w(1, r => w(2, q => w(3, z => r + q + z + i)))}`); }
{ const k = 10; const o = { m(a: number) { return w(a, x => x + k); }, f: (a: number) => w(a, x => x * k) }; put(`${o.m(1)} ${o.f(2)}`); }
{ let c = 0; const run = (g: () => void) => { g(); }; run(() => { function h() { c++; } h(); run(() => { h(); c += 10; }); }); put(`${c}`); }
{ const k = 7; const run = <T>(g: () => T) => g(); put(`${run(() => { class P { v = k; get() { return this.v; } } return run(() => new P().get()); })}`); }
{ let c = 0; w(1, () => { function h() { c++; } h(); return w(2, () => { h(); return 0; }); }); put(`${c}`); }
{ const k = 5; w(1, () => { function h() { put(`${k}`); } h(); return 0; }); }
{ const k = 2; function* g() { for (const x of [1, 2]) yield w(x, y => y * k); } for (const x of g()) put(`${x}`); }
try { const k = 3; put(`${w(1, function (r) { return w(2, function (q) { return r + q + k; }); })}`); } catch (e) { }
switch (1 as number) { case 1: const k = 4; put(`${w(1, r => w(2, q => r + q + k))}`); }
// ...and what a function or a class of the block returns holds the variables: a generator, an object, a closure
{ const k = 2; function* g() { yield k; } for (const x of g()) put(`${x}`); }
{ const k = "a"; const o = { *g() { yield k; } }; for (const x of o.g()) put(x); }
{ const k = 3; function h() { return { f() { return k; } }; } put(`${h().f()}`); }
{ const k = "s"; const h = () => ({ f: () => k }); put(h().f()); }
for (let i = 0; i < 2; i++) { const h = function () { return { f() { return i; } }; }; put(`${h().f()}`); }
{ const k = 4; class C { *g() { yield k; } } for (const x of new C().g()) put(`${x}`); }
{ const k = 5; class C { h() { return { f() { return k; } }; } } put(`${new C().h().f()}`); }
{ const k = "c" + got.length; class C { h() { return () => k; } get p() { return () => k; } } const c = new C(); put(c.h()()); put(c.p()); }
assert(got == "6;7;11 20;12;7;2;5;2;4;6;7;2;a;3;s;0;1;4;5;c43;c43;", got);
print("done.");
