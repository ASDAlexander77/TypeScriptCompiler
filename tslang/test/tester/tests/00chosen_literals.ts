// A literal chosen by `?:`, `??` or `||` is made for the place it is given to, as one written there is: pushed into a list it was
// read as another object (#2900). Holding functions it crashed at every place of an interface type, and an arrow in a literal given to
// `new` in a function, or returned by choice, took an any (#2901). Each answer is Node's.

interface T { run: (a: number) => number; k: number }

let at = 0;
const expected = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.5, 3.0, -2.0, 3.0, 1.0, 3.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 5.0, 5.0, 1.0, 7.0, 7.0, 11.0, 3.0, 3.0, 3.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 9.0, 18.0, 17.0, 2.0, 3.0, 29.0, 19.0, 19.0, 2.0, 3.0];
function out(v: number) {
    assert(v == expected[at], "answer " + at);
    at++;
}

class H0 { constructor(public o: T) {} } function g0(i: number) { const h = new H0(i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }); out(h.o.run(2)); } g0(1);
class H1 { constructor(public o: T) {} } function g1(i: number) { out(new H1(i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }).o.run(2)); } g1(1);
class H2 { constructor(public o: T) {} } function g2(i: number) { const h = new H2({ run: (a) => a + 1, k: i }); out(h.o.run(2)); } g2(1);
class H3 { constructor(public o: T) {} } const j3 = 1; const h3 = new H3(j3 % 2 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }); out(h3.o.run(2));
class H4 { constructor(public o: T[]) {} } function g4(i: number) { const h = new H4([{ run: (a) => a + 1, k: i }]); out(h.o[0].run(2)); } g4(1);
function w5<U>(u: U, o: T) { out(o.run(2)); } function g5(i: number) { w5("a", i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }); } g5(1);
function g6(i: number): (a: number) => number { return i % 2 ? (a) => a + i : (a) => a * 0.5; } out(g6(1)(2) + g6(2)(3));
function g7(i: number): T[] { return i % 2 ? [{ run: (a) => a + 1, k: i }] : []; } out(g7(1)[0].run(2));
function g8(i: number): T { return i % 2 ? { run: (a) => a + 1, k: i } : i > 5 ? { run: (a) => a, k: i } : { run: (a) => -a, k: i }; } out(g8(4).run(2));
const g9 = (n?: T): T => n ?? { run: (a) => a + 1, k: 2 }; out(g9().run(2));
function g10(i: number): T | null { return i > 2 ? null : i > 1 ? { run: (a) => a + 1, k: i } : { run: (a) => a - 1, k: i }; } out(g10(1)!.run(2));
function g11(i: number): T | undefined { return i > 2 ? undefined : { run: (a) => a + 1, k: i }; } out(g11(1)!.run(2));
function g12(i: number): number { return (i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a + 1, k: 2 } }).r.k; } out(g12(1));
function g13(i: number): T { return (i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }).r; } out(g13(1).k);
function g14(i: number): { run: (a: number) => number }[] { return [i % 2 ? { run: (a) => a + 1 } : { run: (a) => a }]; } out(g14(1)[0].run(2));
class C15 { t: T; constructor(i: number) { this.t = i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; } } out(new C15(1).t.run(2));
class C16 { t: T = 1 > 0 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }; } out(new C16().t.run(2));
class C17 { get t(): T { return this.k > 0 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }; } k = 1; } out(new C17().t.run(2));
function f18(o: T = 1 > 0 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }) { out(o.run(2)); } f18();
class H19 { constructor(public o: T) {} } function g19(i: number) { const h = new H19({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } g19(1);
class H20 { constructor(public o: T) {} } function g20() { const h = new H20({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } g20();
class H21 { constructor(public o: T) {} } function g21() { new H21({ run: (a) => a + 1, k: 1 }); out(3); } g21();
class H22 { o: T; constructor(o: T) { this.o = o; } } function g22() { const h = new H22({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } g22();
class H23 { o: number; constructor(o: T) { this.o = o.run(2); } } function g23() { const h = new H23({ run: (a) => a + 1, k: 1 }); out(h.o); } g23();
class H24 { constructor(public o: T) {} } class J24 { m() { const h = new H24({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } } new J24().m();
class H25 { constructor(public o: T) {} } function g25() { const h = new H25({ run: (a) => a, k: 1 }); out(h.o.run(2)); } g25();
class H26 { constructor(public o: T) {} } function g26() { const h = new H26({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } function z26() { g26(); } z26();
class H27 { constructor(public f: (a: number) => number) {} } function g27() { const h = new H27((a) => a + 1); out(h.f(2)); } g27();
function g28() { const h = new H28({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } class H28 { constructor(public o: T) {} } g28();
function f29(o: T = { run: (a) => a + 1, k: 1 }) { out(o.run(2)); } f29();
function f30(o: T = 1 > 0 ? { run: (a: number): number => a + 1, k: 1 } : { run: (a: number): number => a, k: 2 }) { out(o.run(2)); } f30();
function f31(o: { k: number } = 1 > 0 ? { k: 1 } : { k: 2 }) { out(o.k); } f31();
interface K32 { k: number; j?: number } function f32(o: K32 = 1 > 0 ? { k: 1 } : { k: 2, j: 3 }) { out(o.k); } f32();
interface K33 { k: number; j?: number } function f33(i: number, o: K33 = i > 0 ? { k: 1 } : { k: 2, j: 3 }) { out(o.k + (o.j ?? 0)); } f33(0);
function g34(i: number) { const r = (i % 2 ? { r: { k: 1 } } : { r: { k: 2 } }).r; out(r.k); } g34(1);
function g35(i: number) { const r = (i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }).r; out(r.k); } g35(1);
function g36(i: number) { const q = i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }; out(q.r.k); } g36(1);
function g37(i: number) { const q = i % 2 ? { run: (a: number) => a, k: 1 } : { run: (a: number) => a + 1, k: 2 }; out(q.k + q.run(4)); } g37(1);
function g38(i: number) { const q = i % 2 ? { run: (a: number) => a, k: 1 } : { run: (a: number) => a + 1, k: 2 }; const t: T = q; out(t.k + t.run(4)); } g38(1);
function g39(i: number) { const q = i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }; const t: T = q.r; out(t.k); } g39(1);
function g40(i: number) { const q = i % 2 ? { run: (a: number) => a, k: 1 } : { run: (a: number) => a + 1, k: 2, z: "s" }; const t: T = q; out(t.k + t.run(4)); } g40(2);
function g41(i: number) { const q = i % 2 ? { run: (a: number) => a + i, k: 1 } : { k: i, run: (a: number) => a + 1 }; const t: T = q; out(t.k + t.run(4)); } g41(2);
function f42(t: T) { return t.k + t.run(4); } function g42(i: number) { const q = i % 2 ? { run: (a: number) => a + i, k: 1 } : { run: (a: number) => a - i, k: 9 }; out(f42(q)); } g42(2);
function g43(i: number) { const q = i % 2 ? { run: (a: number) => a + i, k: 1 } : { run: (a: number) => a - i, k: 9 }; const l: T[] = [q, q]; out(l[1].run(5)); } g43(2);
function g44(i: number) { const o: T = i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; out(o.run(2)); } g44(1);
function g45(i: number) { const o: T = i % 2 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }; out(o.run(2)); } g45(1); g45(2);
function g46(i: number) { let o: T = { run: (a) => a, k: 1 }; o = i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; out(o.run(2)); } g46(1);
function g47(i: number) { let o: T = { run: (a) => a, k: 1 }; o = { run: (a) => a + 1, k: i }; out(o.run(2)); } g47(1);
function g48(i: number) { const a: T[] = []; a.push(i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }); out(a[0].run(2)); } g48(1);
function g49(i: number) { const a: T[] = []; a.push({ run: (a) => a + 1, k: i }); out(a[0].run(2)); } g49(1);
function g50(i: number): T { return i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; } out(g50(1).run(2));
function g51(i: number): T { return { run: (a) => a + 1, k: i }; } out(g51(1).run(2));
function g52(i: number): T { return i % 2 ? { run: (a) => a + i, k: i } : { run: (a) => a - i, k: i }; } out(g52(1).run(2));

type Rec = { x?: number; k: number };
interface Opt { run?: (a: number) => number; k: number }
function pushed(i: number) {
    const a: Rec[] = [];
    a.push(i % 2 ? { x: 7, k: i } : { k: i });
    a.unshift({ k: 0.5 }, i % 2 ? { x: 8, k: i } : { k: i });
    a.splice(0, 1, i % 2 ? { k: i } : { x: 9, k: i });
    for (const o of a) out((o.x === undefined ? -1 : o.x) + o.k * 10);
    const b: Opt[] = [];
    b.push(i % 2 ? { run: (v) => v + i, k: i } : { k: i });
    b.push(i > 9 ? b[0] : { k: 3 });
    for (const o of b) out(o.run ? o.run(1) : o.k);
}
pushed(1);
pushed(2);

assert(at == expected.length);
print("done.");
