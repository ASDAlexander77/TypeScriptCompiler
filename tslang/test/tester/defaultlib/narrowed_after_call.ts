// A place a test narrowed holds a value of another type after a call: a TypeError where it is read as the type it had (#2678)
class D { v = 1; text = "d"; }
class E { w = 2; }
class Derived extends D { more = "more"; }
type Shape = { kind: "a", a: string } | { kind: "b", b: number };
function one(): number { return 1; }
class O {
    p: D | null = new D();
    u: D | undefined = new D();
    q: number | string = "s";
    r?: number = 1;
    n: string | null = "text";
    s: Shape = { kind: "a", a: "x" };
    any: any = "any";
    anyClass: any = new D();
    c: D | E | string = new D();
    base: D = new Derived();
    list: number[] | string = [1, 2];
    f: (() => number) | string = one;
    three: number | string | null = 3;
    get clears(): number { this.p = null; return 1; }
    set clearsToo(value: number) { this.p = null; }
}
function change(o: O) {
    o.p = null; o.u = undefined; o.q = 7; o.r = undefined; o.n = null; o.s = { kind: "b", b: 5 }; o.any = 6; o.anyClass = new E();
    o.c = new E(); o.base = new D(); o.list = "text"; o.f = "text"; o.three = "three";
}
function test(name: string, run: (o: O) => void) {
    try { run(new O()); console.log(name, "wrong"); }
    catch (e) { console.log(name, e instanceof TypeError); }
}
test("null", o => { if (o.p !== null) { change(o); console.log(o.p.v); } });
test("truth", o => { if (o.p) { change(o); console.log(o.p.text); } });
test("undefined", o => { if (o.u !== undefined) { change(o); console.log(o.u.v); } });
test("union", o => { if (typeof o.q === "string") { change(o); console.log(o.q.length); } });
test("optional", o => { if (o.r !== undefined) { change(o); console.log(o.r + 1); } });
test("string", o => { if (o.n !== null) { change(o); console.log(o.n.length); } });
test("shape", o => { if (o.s.kind === "a") { change(o); console.log(o.s.a); } });
test("any", o => { if (typeof o.any === "string") { change(o); console.log(o.any.length); } });
test("any class", o => { if (o.anyClass instanceof D) { change(o); console.log(o.anyClass.v); } });
test("classes", o => { if (o.c instanceof D) { change(o); console.log(o.c.v); } });
test("derived", o => { if (o.base instanceof Derived) { change(o); console.log(o.base.more); } });
test("array", o => { if (Array.isArray(o.list)) { change(o); console.log(o.list.length); } });
test("function", o => { if (typeof o.f === "function") { change(o); console.log(o.f()); } });
test("else", o => { if (typeof o.three === "string" || o.three === null) { return; } change(o); console.log(o.three + 1); });
test("getter", o => { if (o.p !== null) { const one = o.clears; console.log(o.p.v + one); } });
test("setter", o => { if (o.p !== null) { o.clearsToo = 1; console.log(o.p.v); } });
test("loop", o => { if (o.p !== null) { for (let i = 0; i < 3; i++) { const v = o.p.v; if (i == 1) change(o); if (i == 2) console.log(v); } } });
test("getter in a loop", o => { if (o.p !== null) { let sum = 0; for (let i = 0; i < 2; i++) { sum += o.p.v; sum += o.clears; } console.log(sum); } });
test("while", o => { if (o.p !== null) { let i = 0; while (i < 2) { i += o.p.v; change(o); } console.log(i); } });
test("operand", o => { if (typeof o.q === "string") { const f = () => { change(o); return "x"; }; console.log(f() + o.q.length); } });
test("write", o => { if (o.p !== null) { change(o); o.p.v = 5; } });
test("destructured", o => { if (o.p !== null) { change(o); const { p } = o; console.log(p.v); } });
test("closure", o => { if (o.p !== null) { const f = () => o.p.v; change(o); console.log(f()); } });
test("local", o => { let d: D | null = new D(); const clear = () => { d = null; }; if (d !== null) { clear(); console.log(d.v); } });
test("local class", o => { let d: D | E = new D(); const swap = () => { d = new E(); }; if (d instanceof D) { swap(); console.log(d.text); } });
function textOfLocal() { let q: number | string = "text"; const set = () => { q = 5; }; if (typeof q === "string") { set(); console.log(q.toString(), q + "!", String(q)); } }
textOfLocal();
let caught = 0;
for (let i = 0; i < 100; i++) {
    const o = new O();
    try { if (typeof o.q === "string") { const text = "text" + i; change(o); console.log(text + o.q.length); } } catch (e) { caught++; }
}
console.log(caught);
async function waits(o: O) {
    if (o.p !== null) { await null; change(o); await null; console.log(o.p.v); }
}
waits(new O()).catch(e => { console.log("await", e instanceof TypeError); console.log("done."); });
