// -mm=own --own-fallback=count: an exported module global's value given to the constructor of a borrowing object made
// here and kept nowhere (`const k = new K(Surfaces.shiny)`), the global then given a new value: own's error stays. The
// object leaves its field to its owner, so a count given to its constructor would never be given back.
class C { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 300; k++) this.a.push(k); } }
class K { constructor(public c: C) {} }
module Surfaces { export let shiny = new C(1); }
function look(i: number): number {
    const k = new K(Surfaces.shiny);
    Surfaces.shiny = new C(i);
    return k.c.x;
}
function main() { let t = 0; for (let i = 0; i < 300; i++) t += look(i); print(t); }
