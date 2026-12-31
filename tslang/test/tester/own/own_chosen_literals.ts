// -mm=own: an object made by a branch of `?:` for the interface it is given as is handed out, not freed in its branch (#2901)

interface T { run: (a: number) => number; k: number }

let at = 0;
const expected = [3.0, 3.0, 3.0, 3.0, 3.0, 4.5, 3.0, -2.0, 1.0, 3.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 5.0, 5.0, 1.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 3.0];
function out(v: number) {
    assert(v == expected[at], "answer " + at);
    at++;
}

class H0 { constructor(public o: T) {} } function g0(i: number) { const h = new H0(i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }); out(h.o.run(2)); } g0(1);
class H1 { constructor(public o: T) {} } function g1(i: number) { out(new H1(i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }).o.run(2)); } g1(1);
class H2 { constructor(public o: T) {} } function g2(i: number) { const h = new H2({ run: (a) => a + 1, k: i }); out(h.o.run(2)); } g2(1);
class H4 { constructor(public o: T[]) {} } function g4(i: number) { const h = new H4([{ run: (a) => a + 1, k: i }]); out(h.o[0].run(2)); } g4(1);
function w5<U>(u: U, o: T) { out(o.run(2)); } function g5(i: number) { w5("a", i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }); } g5(1);
function g6(i: number): (a: number) => number { return i % 2 ? (a) => a + i : (a) => a * 0.5; } out(g6(1)(2) + g6(2)(3));
function g7(i: number): T[] { return i % 2 ? [{ run: (a) => a + 1, k: i }] : []; } out(g7(1)[0].run(2));
function g8(i: number): T { return i % 2 ? { run: (a) => a + 1, k: i } : i > 5 ? { run: (a) => a, k: i } : { run: (a) => -a, k: i }; } out(g8(4).run(2));
function g9(i: number): T | null { return i > 2 ? null : i > 1 ? { run: (a) => a + 1, k: i } : { run: (a) => a - 1, k: i }; } out(g9(1)!.run(2));
function g10(i: number): T | undefined { return i > 2 ? undefined : { run: (a) => a + 1, k: i }; } out(g10(1)!.run(2));
function g11(i: number): number { return (i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a + 1, k: 2 } }).r.k; } out(g11(1));
function g12(i: number): T { return (i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }).r; } out(g12(1).k);
function g13(i: number): { run: (a: number) => number }[] { return [i % 2 ? { run: (a) => a + 1 } : { run: (a) => a }]; } out(g13(1)[0].run(2));
class C14 { t: T; constructor(i: number) { this.t = i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; } } out(new C14(1).t.run(2));
class C15 { t: T = 1 > 0 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }; } out(new C15().t.run(2));
class C16 { get t(): T { return this.k > 0 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }; } k = 1; } out(new C16().t.run(2));
function f17(o: T = 1 > 0 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }) { out(o.run(2)); } f17();
class H18 { constructor(public o: T) {} } function g18(i: number) { const h = new H18({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } g18(1);
class H19 { constructor(public o: T) {} } function g19() { const h = new H19({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } g19();
class H20 { constructor(public o: T) {} } function g20() { new H20({ run: (a) => a + 1, k: 1 }); out(3); } g20();
class H21 { o: T; constructor(o: T) { this.o = o; } } function g21() { const h = new H21({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } g21();
class H22 { o: number; constructor(o: T) { this.o = o.run(2); } } function g22() { const h = new H22({ run: (a) => a + 1, k: 1 }); out(h.o); } g22();
class H23 { constructor(public o: T) {} } class J23 { m() { const h = new H23({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } } new J23().m();
class H24 { constructor(public o: T) {} } function g24() { const h = new H24({ run: (a) => a, k: 1 }); out(h.o.run(2)); } g24();
class H25 { constructor(public o: T) {} } function g25() { const h = new H25({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } function z25() { g25(); } z25();
class H26 { constructor(public f: (a: number) => number) {} } function g26() { const h = new H26((a) => a + 1); out(h.f(2)); } g26();
function g27() { const h = new H27({ run: (a) => a + 1, k: 1 }); out(h.o.run(2)); } class H27 { constructor(public o: T) {} } g27();
function f28(o: T = 1 > 0 ? { run: (a: number): number => a + 1, k: 1 } : { run: (a: number): number => a, k: 2 }) { out(o.run(2)); } f28();
function f29(o: { k: number } = 1 > 0 ? { k: 1 } : { k: 2 }) { out(o.k); } f29();
interface K30 { k: number; j?: number } function f30(o: K30 = 1 > 0 ? { k: 1 } : { k: 2, j: 3 }) { out(o.k); } f30();
interface K31 { k: number; j?: number } function f31(i: number, o: K31 = i > 0 ? { k: 1 } : { k: 2, j: 3 }) { out(o.k + (o.j ?? 0)); } f31(0);
function g32(i: number) { const r = (i % 2 ? { r: { k: 1 } } : { r: { k: 2 } }).r; out(r.k); } g32(1);
function g33(i: number) { const r = (i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }).r; out(r.k); } g33(1);
function g34(i: number) { const q = i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }; out(q.r.k); } g34(1);
function g35(i: number) { const q = i % 2 ? { run: (a: number) => a, k: 1 } : { run: (a: number) => a + 1, k: 2 }; out(q.k + q.run(4)); } g35(1);
function g36(i: number) { const q = i % 2 ? { run: (a: number) => a, k: 1 } : { run: (a: number) => a + 1, k: 2 }; const t: T = q; out(t.k + t.run(4)); } g36(1);
function g37(i: number) { const q = i % 2 ? { r: { run: (a: number) => a, k: 1 } } : { r: { run: (a: number) => a, k: 2 } }; const t: T = q.r; out(t.k); } g37(1);
function g42(i: number) { const o: T = i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; out(o.run(2)); } g42(1);
function g45(i: number) { let o: T = { run: (a) => a, k: 1 }; o = { run: (a) => a + 1, k: i }; out(o.run(2)); } g45(1);
function g46(i: number) { const a: T[] = []; a.push(i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }); out(a[0].run(2)); } g46(1);
function g47(i: number) { const a: T[] = []; a.push({ run: (a) => a + 1, k: i }); out(a[0].run(2)); } g47(1);
function g48(i: number): T { return i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; } out(g48(1).run(2));
function g49(i: number): T { return { run: (a) => a + 1, k: i }; } out(g49(1).run(2));
function g50(i: number): T { return i % 2 ? { run: (a) => a + i, k: i } : { run: (a) => a - i, k: i }; } out(g50(1).run(2));
function g43(i: number) { const o: T = i % 2 ? { run: (a) => a + 1, k: 1 } : { run: (a) => a, k: 2 }; out(o.run(2)); } g43(1); g43(2);
function g44(i: number) { let o: T = { run: (a) => a, k: 1 }; o = i % 2 ? { run: (a) => a + 1, k: i } : { run: (a) => a, k: i }; out(o.run(2)); } g44(1);

assert(at == expected.length);
print("done.");
