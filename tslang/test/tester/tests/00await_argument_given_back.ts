// What the expression of an `await` holds is given back where the call it waits for throws: it runs in a coroutine of its own,
// which nothing gave back (#2694). Run by the address sanitizer too, under rc and own
class D { v = 1; t = "t" + 1; }
class K { n: string; constructor(n: string) { this.n = n; } async m(o: D) { await null; throw 1; } }
class Fail { message: string; constructor(message: string) { this.message = message; } }
let n0 = 1; let c = 0;
function mk(n: number): string { return "made" + n; }
function mayThrow() { if (n0 > 0) throw new Fail("x"); }
async function w0(o: D) { throw 1; }
async function w1(o: D) { await null; throw 1; }
async function w2(o: D) { await null; await null; throw 1; }
async function w3(o: D) { await null; mayThrow(); }
async function w4(o: D) { mayThrow(); }
async function w5(s: string) { await null; throw 1; }
async function w6(s: string[]) { await null; throw 1; }
async function w7(s: { x: string }) { await null; throw 1; }
async function w8(n: number) { const o = new D(); await null; mayThrow(); print(o.v); }
async function w9(n: number) { const s = mk(n); await null; mayThrow(); print(s); }
async function w10(n: number) { let s = mk(n); await null; s = s + "x"; mayThrow(); print(s); }
async function w11(o: D) { await null; o.v = 2; throw 1; }
async function w12(o: D) { await null; mayThrow(); print(o.t); }
async function w13(o: D) { await null; throw o; }
async function w14(o: D) { await null; throw new Fail(o.t); }
async function w15(o: D) { const f = () => o.v; await null; throw 1; }
const w16 = async (o: D) => { await null; throw 1; };
async function b18(o: D) { await null; throw 1; } async function w18(o: D) { await b18(o); }
async function b19() { await null; return new D(); } async function w19(o: D) { const d = await b19(); mayThrow(); print(d.v + o.v); }
async function w20(o: D) { try { await null; throw 1; } finally { o.v++; } }
async function w21(o: D) { for (let i = 0; i < 3; i++) { const s = mk(i); await null; if (i == 2) mayThrow(); if (s.length == 0) print(o.v); } }
async function w22(o: D) { await null; return o.v; }
async function w23(o: D) { await null; return o.t; }
async function w24(o: D = new D()) { await null; throw 1; }
async function w25(...o: D[]) { await null; throw 1; }
async function w26(o: D, s: string) { await null; throw 1; }
async function all() {
    for (let i = 0; i < 3; i++) {
        try { await w0(new D()); } catch (e) { c++; }
        try { await w1(new D()); } catch (e) { c++; }
        try { await w2(new D()); } catch (e) { c++; }
        try { await w3(new D()); } catch (e) { c++; }
        try { await w4(new D()); } catch (e) { c++; }
        try { await w5(mk(1)); } catch (e) { c++; }
        try { await w6([mk(1), mk(2)]); } catch (e) { c++; }
        try { await w7({ x: mk(1) }); } catch (e) { c++; }
        try { await w8(1); } catch (e) { c++; }
        try { await w9(1); } catch (e) { c++; }
        try { await w10(1); } catch (e) { c++; }
        try { await w11(new D()); } catch (e) { c++; }
        try { await w12(new D()); } catch (e) { c++; }
        try { await w13(new D()); } catch (e) { c++; }
        try { await w14(new D()); } catch (e) { c++; }
        try { await w15(new D()); } catch (e) { c++; }
        try { await w16(new D()); } catch (e) { c++; }
        try { await new K(mk(3)).m(new D()); } catch (e) { c++; }
        try { await w18(new D()); } catch (e) { c++; }
        try { await w19(new D()); } catch (e) { c++; }
        try { await w20(new D()); } catch (e) { c++; }
        try { await w21(new D()); } catch (e) { c++; }
        try { await w22(new D()); } catch (e) { c++; }
        try { await w23(new D()); } catch (e) { c++; }
        try { await w24(); } catch (e) { c++; }
        try { await w25(new D(), new D()); } catch (e) { c++; }
        try { await w26(new D(), mk(2)); } catch (e) { c++; }
    }
}
function main() {
    all();
    assert(c == 75, "each threw");
    print("done.");
}
