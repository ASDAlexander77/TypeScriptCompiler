// -mm=own --own-fallback=count (#1201): a `let` declared from a result a call lends and given such results again inside
// a `try`. Each lent result is given rc's count right after its call (a call in the `try` too, at its normal way on), and
// the `let`'s releases give them back: past a `catch` that ends (once1), a rethrow from it (once2), and where the lending
// call itself throws (once3). Looped with large nodes and throws, so a missing release leaks and an extra one frees what
// the array still holds.
class Node { pad: number[] = []; constructor(public x: number) { for (let k = 0; k < 300; k++) this.pad.push(k); } }
class H { f: Node = new Node(1); g: Node | null = new Node(2); arr: Node[] = []; }
function nn(n: Node | null): Node { return n!; }
function id(n: Node): Node { return n; }
@noinline function boom(r: number): Node { if (r % 7 == 0) throw r; return new Node(r); }
@noinline function nnt(n: Node | null, r: number): Node { if (r % 5 == 0) throw "t"; return n!; }
function once1(r: number): number {
    let s: number = 0; const h = new H(); let e = id(h.f);
    try { e = nn(h.g); h.arr.push(e); boom(r); } catch { s += 1; }
    h.g = null; return s + e.x + e.pad.length;
}
function once2(r: number): number {
    let s: number = 0; const h = new H(); let e = id(h.f);
    try { e = nn(h.g); h.arr.push(e); boom(r); } catch (x) { if (r % 2 == 0) throw x; s += 1; }
    h.g = null; return s + e.x;
}
function once3(r: number): number {
    let s: number = 0; const h = new H(); let e = id(h.f);
    try { e = nnt(h.g, r); h.arr.push(e); } catch { s += 1; }
    h.g = null; return s + e.x + e.pad.length;
}
function main() {
    let sum: number = 0;
    for (let r = 0; r < 10000; r++) {
        sum += once1(r);
        try { sum += once2(r); } catch (e) { sum += 3; }
        sum += once3(r);
    }
    print(sum);
}
