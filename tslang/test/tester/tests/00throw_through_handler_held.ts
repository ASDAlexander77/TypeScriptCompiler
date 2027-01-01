// ...those -mm=own refuses, and an interface's field whose getter throws: the value it was to give is not there (#2979); and a setter that throws
class Fail { constructor(public where: string) {} }
class Other { constructor(public n: number) {} }
class Node1 { constructor(public name: string) {} }
function boom(i: number): number { if (i % 2 == 0) throw new Fail("f" + i); return i; }
function boom2(i: number): number { if (i % 3 == 0) throw new Other(i); return i; }
function see(s: string): number { return s.length; }
interface Named { name: string; }
class Box implements Named { private n = "box"; get name() { if (this.n == "bad") throw new Fail("get"); return this.n; } set name(v: string) { if (v.length > 5) throw new Fail("set" + v); this.n = v; } }

function h10(i: number) { let r = 0; const b: Named = new Box(); let w = ""; try { b.name = "v" + i + i + i; w = b.name; } catch (e: Fail) { w = e.where; } return r + w.length; }
function h11(i: number) { let w = ""; try { const b: Named = new Box(); const s = "k" + i; try { b.name = i % 2 == 0 ? "bad" : "ok" + i; w = b.name; } catch (e: Other) { w = "other" + s; } w += s; } catch (e: Fail) { w = e.where; } return w.length; }
function h12(i: number) { let w = ""; try { const s = "value" + i; const b: Named = new Box(); try { b.name = s; } catch (e: Other) { w = s; } w += s; } catch (e: Fail) { w = e.where; } return w.length; }
function h14(i: number) { let r = 0; const all: Node1[] = []; try { const o = new Node1("n" + i); try { boom(i); all.push(o); } catch (e: Other) { r += 1; } r += 2; } catch (e: Fail) { r += e.where.length; } return r + all.length; }
function h18(i: number) { let r = 0; try { const s = "q" + i; const u = s + "u"; try { if (i % 2 == 0) throw new Fail(s); r += u.length; } catch (e: Other) { r += u.length; } r += s.length; } catch (e: Fail) { r += e.where.length; } return r; }

function main() {
    let t = 0;
    t = 0; for (let i = 0; i < 60; i++) t += h10(i);
    assert(t == 540, "h10");
    t = 0; for (let i = 0; i < 60; i++) t += h11(i);
    assert(t == 290, "h11");
    t = 0; for (let i = 0; i < 60; i++) t += h12(i);
    assert(t == 590, "h12");
    t = 0; for (let i = 0; i < 60; i++) t += h14(i);
    assert(t == 175, "h14");
    t = 0; for (let i = 0; i < 60; i++) t += h18(i);
    assert(t == 285, "h18");
    print("done.");
}
