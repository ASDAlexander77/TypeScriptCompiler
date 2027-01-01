// An interface's field a class fills with accessors, which throw: what the function holds there is given back, and so is the value a
// setter was given (#2982). And a `const` only read before the call that throws (#2983), written to a setter and read after (#2984)
class Fail { constructor(public where: string) {} }
class Other { constructor(public n: number) {} }
class Node1 { constructor(public name: string) {} }
function boom(i: number): number { if (i % 2 == 0) throw new Fail("f" + i); return i; }
interface Named { name: string; num: number; }
class Box implements Named { private n = "box"; private m = 1; get name() { if (this.n == "bad") throw new Fail("get"); return this.n; } set name(v: string) { if (v.length > 5) throw new Fail("set" + v); this.n = v; } get num() { if (this.m % 3 == 0) throw new Fail("num"); return this.m; } set num(v: number) { if (v % 2 == 0) throw new Fail("setnum"); this.m = v; } }
function g(x: string) { if (x.length > 5) throw new Fail("g"); return x.length; }

function a2_put(b: Named, i: number) { const s = "v" + i; b.name = s + i + i; return s.length; }
function a2(i: number) { let r = 0; const b: Named = new Box(); try { r += a2_put(b, i); } catch (e: Fail) { r += e.where.length; } return r; }
function a3_put(b: Named, i: number) { const o = new Node1("o" + i); b.num = i; return o.name.length; }
function a3(i: number) { let r = 0; const b: Named = new Box(); try { r += a3_put(b, i); } catch (e: Fail) { r += e.where.length; } return r; }
function a4_put(b: Named, i: number) { const o = new Node1("o" + i); const t = b.num + 1; return o.name.length + t; }
function a4(i: number) { let r = 0; const b: Named = new Box(); b.num = i * 2 + 1; try { r += a4_put(b, i); } catch (e: Fail) { r += e.where.length; } return r; }
function a5(i: number) { let r = 0; const b: Named = new Box(); try { const s = "k" + i; try { b.name = s + "long" + i; } finally { r += s.length; } } catch (e: Fail) { r += e.where.length; } return r; }
function a9(i: number) { let r = 0; const b: Named = new Box(); try { boom(i); } catch (e: Fail) { const s = "c" + i; try { b.name = s + s + s; } catch (e2: Fail) { r += s.length + e2.where.length; } } return r; }
function a10_put(b: Named, i: number) { try { boom(i); } catch (e: Fail) { const s = "c" + i; b.name = s + s + s; return s.length; } return 1; }
function a10(i: number) { let r = 0; const b: Named = new Box(); try { r += a10_put(b, i); } catch (e: Fail) { r += e.where.length; } return r; }
function a11_put(b: Named, i: number) { let t = 0; for (let k = 0; k < 4; k++) { const s = "v" + i + k; b.num = k * 2 + (i % 3); t += s.length; } return t; }
function a11(i: number) { let r = 0; const b: Named = new Box(); try { r += a11_put(b, i); } catch (e: Fail) { r += e.where.length; } return r; }
function a12_put(b: Named, i: number) { const s = "v" + i; try { b.name = s; b.name = s + s + s; } catch (e: Other) { return 9; } return s.length; }
function a12(i: number) { let r = 0; const b: Named = new Box(); try { r += a12_put(b, i); } catch (e: Fail) { r += e.where.length; } return r; }
function a13_see(a: string, n: number) { return a.length + n; }
function a13_put(b: Named, i: number) { return a13_see("t" + i, b.num); }
function a13(i: number) { let r = 0; const b: Named = new Box(); b.num = i * 2 + 1; try { r += a13_put(b, i); } catch (e: Fail) { r += e.where.length; } return r; }
function a14(i: number) { let r = 0; const b: Named = new Box(); const s = "s" + i + "longer"; try { b.name = s; } catch (e: Fail) { r += s.length; } return r + s.length; }
function a15_put(b: Named, s: string) { b.name = s; }
function a15(i: number) { let r = 0; const b: Named = new Box(); const s = "s" + i + (i % 2 == 0 ? "longer" : ""); try { a15_put(b, s); r += 1; } catch (e: Fail) { r += s.length; } return r + s.length; }
function a17_put(i: number) { try { boom(i); } catch (e: Fail) { const s = "c" + i; g(s + s + s); return s.length; } return 1; }
function a17(i: number) { let r = 0; try { r += a17_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function a18_put(i: number) { const s = "v" + i; try { g(s); g(s + s + s); } catch (e: Other) { return 9; } return s.length; }
function a18(i: number) { let r = 0; try { r += a18_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function a19(i: number) { let r = 0; try { const s = "k" + i; try { g(s + "long" + i); } finally { r += s.length; } } catch (e: Fail) { r += e.where.length; } return r; }
function a20_put(i: number) { const s = "v" + i; g(s + s + s); return s.length; }
function a20(i: number) { let r = 0; try { r += a20_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function a21(i: number) { let r = 0; const s = "v" + i; try { g(s + s + s); } catch (e: Fail) { r += 2; } return r + s.length; }
function a22_put(i: number) { const s = "v" + i; const u = s + s; try { g(u); g(u + s); } finally { boom(1); } return s.length; }
function a22(i: number) { let r = 0; try { r += a22_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b1_put(i: number) { const s = "1" + i; const n = parseInt(s); g("longer" + n); return s.length; }
function b1(i: number) { let r = 0; try { r += b1_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b2_put(i: number) { const s = "1" + i; const n = parseFloat(s); g("longer" + n); return s.length; }
function b2(i: number) { let r = 0; try { r += b2_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b3_put(i: number) { const s = "1" + i; let t = "a"; t += s; t += s; g(t + "xxxxx"); return s.length; }
function b3(i: number) { let r = 0; try { r += b3_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b4_put(i: number) { const s = "1" + i; const a: any = s; g(typeof a + "xx" + i); return s.length; }
function b4(i: number) { let r = 0; try { r += b4_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b5_put(i: number) { const s = "1" + i; assert(s.length > 0, s); g("longer" + i); return s.length; }
function b5(i: number) { let r = 0; try { r += b5_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b6_put(i: number) { const s = "1" + i; const c = s[0]; g("longer" + c); return s.length; }
function b6(i: number) { let r = 0; try { r += b6_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b7_put(i: number) { const s = "1" + i; let n = 0; for (const c of s) n++; g("longer" + n); return s.length; }
function b7(i: number) { let r = 0; try { r += b7_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b8_put(i: number) { const s = "1" + i; const u = `${s}:${s}:${i}`; g(u + "longer"); g(u); return s.length; }
function b8(i: number) { let r = 0; try { r += b8_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b9_put(i: number) { const s = "1" + i; if (s == "zz") return 1; g("longer" + (s < "5" ? "a" : "b")); return s.length; }
function b9(i: number) { let r = 0; try { r += b9_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b10_put(i: number) { const s = "1" + i; if (i < 0) print(s); g("longer" + i); return s.length; }
function b10(i: number) { let r = 0; try { r += b10_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b11_put(i: number) { const s = "1" + i; const a = [s, s]; g("longer" + a.length); return s.length; }
function b11(i: number) { let r = 0; try { r += b11_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b12_put(i: number) { const s = "1" + i; const o = { s, n: i }; g("longer" + o.s + o.n); return s.length; }
function b12(i: number) { let r = 0; try { r += b12_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b13_put(i: number) { const s = "1" + i; const f = () => s + i + "longer"; g(f()); return s.length; }
function b13(i: number) { let r = 0; try { r += b13_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b14_put(i: number) { const s = "1" + i; const u: string | number = i % 2 == 0 ? s : i; g("longer" + i + typeof u); return s.length; }
function b14(i: number) { let r = 0; try { r += b14_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b15_put(i: number) { const s = "1" + i; const n = +s; g("longer" + n); return s.length; }
function b15(i: number) { let r = 0; try { r += b15_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b16_put(i: number) { const s = "1" + i; const o = new Node1(s); const q = o; g("longer" + q.name + o.name); return s.length; }
function b16(i: number) { let r = 0; try { r += b16_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b18_put(i: number) { const s = "1" + i; const x = s ? s : "none"; g("longer" + x + i); return s.length; }
function b18(i: number) { let r = 0; try { r += b18_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b19_put(i: number) { const s = "1" + i; const x = s || "none"; const y = s ?? "q"; g("longer" + x + y); return s.length; }
function b19(i: number) { let r = 0; try { r += b19_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function b20_put(i: number) { const s = "1" + i; switch (s) { case "10": g("xx"); break; default: g("longer" + i); } return s.length; }
function b20(i: number) { let r = 0; try { r += b20_put(i); } catch (e: Fail) { r += e.where.length; } return r; }
function a23(i: number) { const b: Named = new Box(); const s = "s" + i; let r = 0; try { b.name = s; b.num = 1; } catch (e: Fail) { r = 1; } return r + s.length; }

function main() {
    let t = 0;
    t = 0; for (let i = 0; i < 60; i++) t += a2(i);
    assert(t == 520, "a2");
    t = 0; for (let i = 0; i < 60; i++) t += a3(i);
    assert(t == 265, "a3");
    t = 0; for (let i = 0; i < 60; i++) t += a4(i);
    assert(t == 2613, "a4");
    t = 0; for (let i = 0; i < 60; i++) t += a5(i);
    assert(t == 870, "a5");
    t = 0; for (let i = 0; i < 60; i++) t += a9(i);
    assert(t == 430, "a9");
    t = 0; for (let i = 0; i < 60; i++) t += a10(i);
    assert(t == 375, "a10");
    t = 0; for (let i = 0; i < 60; i++) t += a11(i);
    assert(t == 548, "a11");
    t = 0; for (let i = 0; i < 60; i++) t += a12(i);
    assert(t == 690, "a12");
    t = 0; for (let i = 0; i < 60; i++) t += a13(i);
    assert(t == 2573, "a13");
    t = 0; for (let i = 0; i < 60; i++) t += a14(i);
    assert(t == 1060, "a14");
    t = 0; for (let i = 0; i < 60; i++) t += a15(i);
    assert(t == 645, "a15");
    t = 0; for (let i = 0; i < 60; i++) t += a17(i);
    assert(t == 60, "a17");
    t = 0; for (let i = 0; i < 60; i++) t += a18(i);
    assert(t == 60, "a18");
    t = 0; for (let i = 0; i < 60; i++) t += a19(i);
    assert(t == 230, "a19");
    t = 0; for (let i = 0; i < 60; i++) t += a20(i);
    assert(t == 60, "a20");
    t = 0; for (let i = 0; i < 60; i++) t += a21(i);
    assert(t == 290, "a21");
    t = 0; for (let i = 0; i < 60; i++) t += a22(i);
    assert(t == 60, "a22");
    t = 0; for (let i = 0; i < 60; i++) t += b1(i);
    assert(t == 60, "b1");
    t = 0; for (let i = 0; i < 60; i++) t += b2(i);
    assert(t == 60, "b2");
    t = 0; for (let i = 0; i < 60; i++) t += b3(i);
    assert(t == 60, "b3");
    t = 0; for (let i = 0; i < 60; i++) t += b4(i);
    assert(t == 60, "b4");
    t = 0; for (let i = 0; i < 60; i++) t += b5(i);
    assert(t == 60, "b5");
    t = 0; for (let i = 0; i < 60; i++) t += b6(i);
    assert(t == 60, "b6");
    t = 0; for (let i = 0; i < 60; i++) t += b7(i);
    assert(t == 60, "b7");
    t = 0; for (let i = 0; i < 60; i++) t += b8(i);
    assert(t == 60, "b8");
    t = 0; for (let i = 0; i < 60; i++) t += b9(i);
    assert(t == 60, "b9");
    t = 0; for (let i = 0; i < 60; i++) t += b10(i);
    assert(t == 60, "b10");
    t = 0; for (let i = 0; i < 60; i++) t += b11(i);
    assert(t == 60, "b11");
    t = 0; for (let i = 0; i < 60; i++) t += b12(i);
    assert(t == 60, "b12");
    t = 0; for (let i = 0; i < 60; i++) t += b13(i);
    assert(t == 60, "b13");
    t = 0; for (let i = 0; i < 60; i++) t += b14(i);
    assert(t == 60, "b14");
    t = 0; for (let i = 0; i < 60; i++) t += b15(i);
    assert(t == 60, "b15");
    t = 0; for (let i = 0; i < 60; i++) t += b16(i);
    assert(t == 60, "b16");
    t = 0; for (let i = 0; i < 60; i++) t += b18(i);
    assert(t == 60, "b18");
    t = 0; for (let i = 0; i < 60; i++) t += b19(i);
    assert(t == 60, "b19");
    t = 0; for (let i = 0; i < 60; i++) t += b20(i);
    assert(t == 61, "b20");
    t = 0; for (let i = 0; i < 60; i++) t += a23(i);
    assert(t == 170, "a23");
    print("done.");
}
