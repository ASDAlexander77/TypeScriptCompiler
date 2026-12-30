// a closure given as another function type stays the closure it was (#2715): under -mm=own it was changed where it was made, so that
// a later call of it gave nothing, and giving it as a third type was refused
let made = 0;
type V = () => void; type U = () => number | string;
function run(f: V) { f(); }
function twice(f: V, g: V) { f(); g(); }
function get(f: U) { return `${f()}`; }
function withArg(f: (a: number, b: number) => void) { f(1, 2); }
function same(a: V, b: V) { return a === b; }
function a1() { let k = 1; const cap = () => k++; run(cap); check("a1", [`${cap() + 1}`], "3"); }
function a2() { let k = 1; const cap = () => k++; const u: U = cap; check("a2", [`${u()}`, `${k}`], "1 2"); }
function a3() { let k = 1; const cap = () => k++; check("a3", [`${get(cap)}`, `${get(cap)}`, `${cap()}`], "1 2 3"); }
function a4() { let k = 1; const cap = () => k++; twice(cap, cap); check("a4", [`${k}`], "3"); }
function a5() { let k = 1; const cap = () => ++k; withArg(cap); check("a5", [`${cap()}`], "3"); }
function a6() { let k = 1; const cap = () => ++k; check("a6", [`${same(cap, cap)}`], "true"); }
function a7() { const t = "te" + "xt"; const cap = () => t + "!"; run(cap); check("a7", [`${cap()}`], "text!"); }
function a8() { let k = 0; const cap = () => k++; for (let i = 0; i < 3; i++) run(cap); check("a8", [`${cap()}`], "3"); }
function a9() { let k = 0; const cap = () => k++; if (made === 0) run(cap); else withArg(cap); check("a9", [`${cap()}`], "1"); }
function a10() { const d = "a" + "b"; const cap = (x: string) => d + x; check("a10", [`${cap("z")}`], "abz"); }
function check(name: string, values: string[], expected: string) { let s = ""; for (const v of values) s += (s ? " " : "") + v; if (s !== expected) print(name, s); assert(s === expected, name); }
function main() { a1(); a2(); a3(); a4(); a5(); a6(); a7(); a8(); a9(); a10(); print("done."); }
