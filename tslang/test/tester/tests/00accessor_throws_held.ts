// ...those -mm=own refuses: a getter's value kept, or a field it lends (#2982)
class Fail { constructor(public where: string) {} }
class Other { constructor(public n: number) {} }
class Node1 { constructor(public name: string) {} }
function boom(i: number): number { if (i % 2 == 0) throw new Fail("f" + i); return i; }
interface Named { name: string; num: number; }
class Box implements Named { private n = "box"; private m = 1; get name() { if (this.n == "bad") throw new Fail("get"); return this.n; } set name(v: string) { if (v.length > 5) throw new Fail("set" + v); this.n = v; } get num() { if (this.m % 3 == 0) throw new Fail("num"); return this.m; } set num(v: number) { if (v % 2 == 0) throw new Fail("setnum"); this.m = v; } }
interface Held { item: Node1; list: number[]; }
class Shelf implements Held { private i: Node1 = new Node1("first"); private l: number[] = [1]; get item() { return this.i; } set item(v: Node1) { if (v.name.length > 3) throw new Fail("item"); this.i = v; } get list() { return this.l; } set list(v: number[]) { if (v.length > 2) throw new Fail("list"); this.l = v; } }
function g(x: string) { if (x.length > 5) throw new Fail("g"); return x.length; }

function a1(i: number) { let w = ""; const b: Named = new Box(); try { b.name = "v" + i + i + i; w = b.name; } catch (e: Fail) { w = e.where; } return w.length; }
function a6(i: number) { let r = 0; const h: Held = new Shelf(); try { h.item = new Node1("n" + i * 7); r += h.item.name.length; } catch (e: Fail) { r += 100; } return r; }
function a7(i: number) { let r = 0; const h: Held = new Shelf(); try { h.list = i % 2 == 0 ? [i, i, i] : [i]; r += h.list.length; } catch (e: Fail) { r += 100; } return r; }
function a8_put(h: Held, i: number) { const a = ["q" + i]; h.item = new Node1("nn" + i * 7); return a[0].length; }
function a8(i: number) { let r = 0; const h: Held = new Shelf(); try { r += a8_put(h, i); } catch (e: Fail) { r += 100; } return r; }
function a16(i: number) { let r = 0; const h: Held = new Shelf(); const o = new Node1("n" + i * 7); try { h.item = o; } catch (e: Fail) { r += o.name.length; } return r + 1; }

function main() {
    let t = 0;
    t = 0; for (let i = 0; i < 60; i++) t += a1(i);
    assert(t == 540, "a1");
    t = 0; for (let i = 0; i < 60; i++) t += a6(i);
    assert(t == 4543, "a6");
    t = 0; for (let i = 0; i < 60; i++) t += a7(i);
    assert(t == 3030, "a7");
    t = 0; for (let i = 0; i < 60; i++) t += a8(i);
    assert(t == 5804, "a8");
    t = 0; for (let i = 0; i < 60; i++) t += a16(i);
    assert(t == 240, "a16");
    print("done.");
}
