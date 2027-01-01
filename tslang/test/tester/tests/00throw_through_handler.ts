// A handler that does not take the exception lets it through to one around it in the same function: what the function holds there is given
// back once - not by the way into the handler and again on the way out (#2979; in Linux's layout the second way is a throw of its own)
class Fail { constructor(public where: string) {} }
class Other { constructor(public n: number) {} }
class Node1 { constructor(public name: string) {} }
function boom(i: number): number { if (i % 2 == 0) throw new Fail("f" + i); return i; }
function boom2(i: number): number { if (i % 3 == 0) throw new Other(i); return i; }
function see(s: string): number { return s.length; }
interface Named { name: string; }
class Box implements Named { private n = "box"; get name() { if (this.n == "bad") throw new Fail("get"); return this.n; } set name(v: string) { if (v.length > 5) throw new Fail("set" + v); this.n = v; } }

function h1(i: number) { let r = 0; try { const s = "a" + i; try { boom(i); r += s.length; } catch (e: Other) { r += 100; } r += s.length; } catch (e: Fail) { r += e.where.length; } return r; }
function h2(i: number) { let r = 0; try { const s = "a" + i; try { boom(i); } catch (e: Other) { r += s.length; } r += s.length; } catch (e: Fail) { r += e.where.length; } return r; }
function h3(i: number) { let r = 0; const o = new Node1("n" + i); try { const s = "a" + i; try { boom(i); boom2(i); } catch (e: Other) { r += s.length + o.name.length; } r += s.length; } catch (e: Fail) { r += e.where.length; } return r + o.name.length; }
function h4(i: number) { let r = 0; try { const o = new Node1("n" + i); try { boom(i); boom2(i); r += see(o.name); } catch (e: Other) { r += e.n; } r += o.name.length; } catch (e: Fail) { r += e.where.length; } return r; }
function h5(i: number) { let r = 0; try { try { boom(i); } catch (e: Fail) { const s = "z" + i; if (s.length > 2) boom(i); r += s.length; } } catch (e: Fail) { r += e.where.length; } return r; }
function h6(i: number) { let r = 0; try { try { boom(i); } catch (e: Fail) { const s = "z" + i; try { boom(i); } finally { r += s.length; } } } catch (e: Fail) { r += e.where.length; } return r; }
function h7(i: number) { let r = 0; try { const a = ["x" + i, "y"]; try { try { boom(i); boom2(i); } catch (e: Other) { r += a[0].length; } } catch (e: Other) { r += a.length; } r += a.length; } catch (e: Fail) { r += e.where.length; } return r; }
function h8(i: number) { let r = 0; try { const s = "q" + i; try { boom(i); } catch (e: Fail) { if (i % 4 == 0) throw new Other(i); r += 1; } r += s.length; } catch (e: Other) { r += e.n; } return r; }
function h9(i: number) { let r = 0; try { const s = "q" + i; try { boom(i); } catch (e: Fail) { if (i % 4 == 0) throw new Other(s.length); r += s.length; } r += s.length; } catch (e: Other) { r += e.n; } return r; }
function h12(i: number) { let w = ""; try { const s = "value" + i; const b: Named = new Box(); try { b.name = s; } catch (e: Other) { w = s; } w += s; } catch (e: Fail) { w = e.where; } return w.length; }
function h13(i: number) { let r = 0; for (let k = 0; k < 3; k++) { try { const s = "q" + i + k; try { boom(i + k); if (s.length > 2) throw new Other(k); } catch (e: Fail) { r += 1; } r += s.length; } catch (e: Other) { r += e.n; continue; } } return r; }
function h15(i: number) { let r = 0; try { try { const s = "q" + i; try { boom(i); } catch (e: Other) { r += 1; } r += s.length; } catch (e: Other) { r += 7; } } catch (e: Fail) { r += e.where.length; } return r; }
function h16(i: number) { let r = 0; try { const s = "q" + i; try { boom(i); } catch (e: Other) { r += 1; } finally { r += s.length; } r += s.length; } catch (e: Fail) { r += e.where.length; } return r; }
function h17(i: number) { let r = 0; try { const s = "q" + i; try { if (i % 2 == 0) throw new Fail("x" + i); r += s.length; } catch (e: Other) { r += 1; } r += s.length; } catch (e: Fail) { r += e.where.length; } return r; }

function main() {
    let t = 0;
    t = 0; for (let i = 0; i < 60; i++) t += h1(i);
    assert(t == 255, "h1");
    t = 0; for (let i = 0; i < 60; i++) t += h2(i);
    assert(t == 170, "h2");
    t = 0; for (let i = 0; i < 60; i++) t += h3(i);
    assert(t == 396, "h3");
    t = 0; for (let i = 0; i < 60; i++) t += h4(i);
    assert(t == 527, "h4");
    t = 0; for (let i = 0; i < 60; i++) t += h5(i);
    assert(t == 85, "h5");
    t = 0; for (let i = 0; i < 60; i++) t += h6(i);
    assert(t == 170, "h6");
    t = 0; for (let i = 0; i < 60; i++) t += h7(i);
    assert(t == 173, "h7");
    t = 0; for (let i = 0; i < 60; i++) t += h8(i);
    assert(t == 563, "h8");
    t = 0; for (let i = 0; i < 60; i++) t += h9(i);
    assert(t == 213, "h9");
    t = 0; for (let i = 0; i < 60; i++) t += h12(i);
    assert(t == 590, "h12");
    t = 0; for (let i = 0; i < 60; i++) t += h13(i);
    assert(t == 525, "h13");
    t = 0; for (let i = 0; i < 60; i++) t += h15(i);
    assert(t == 170, "h15");
    t = 0; for (let i = 0; i < 60; i++) t += h16(i);
    assert(t == 340, "h16");
    t = 0; for (let i = 0; i < 60; i++) t += h17(i);
    assert(t == 255, "h17");
    print("done.");
}
