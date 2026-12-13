// -mm=own (#1328): an object literal given for an interface (`h2({ v: mv(2), items: [mv(6)] })`) is copied into a block
// made for the interface (castTupleToInterface). Under own the interface is a view of an object of fields, and nothing
// owned that block: each call leaked it and what it held. The block is now owned as a boxed literal's is. The literal as
// an argument (A), a local (B), a returned value (C), a field kept and replaced (D), an array element (E), a literal of
// numbers and a global's (F), a `let` given new literals in a loop (G); looped, the same output as rc and flat.
class V { x: number; pad: number[] = []; constructor(x: number) { this.x = x; for (let k = 0; k < 200; k++) this.pad.push(k); } }
interface IY { v: V; items: V[]; }
interface IP { x: number; y: number; }
@noinline function mv(i: number): V { return new V(i); }
function h2(p4: IY): number { return p4.v.x + p4.items.length; }
function hp(p: IP): number { return p.x * p.y; }
function mkY(i: number): IY { return { v: mv(i), items: [mv(i + 1)] }; }
class Holder { y: IY = { v: mv(0), items: [mv(9)] }; set(y: IY): void { this.y = y; } }
const GY: IY = { v: mv(42), items: [mv(43)] };
function runA(i: number): number { return h2({ v: mv(i), items: [mv(6)] }); }
function runB(i: number): number { const y: IY = { v: mv(i), items: [mv(6)] }; return h2(y) + y.v.x; }
function runC(i: number): number { const y = mkY(i); return h2(y); }
function runD(i: number): number { const h = new Holder(); h.set({ v: mv(i), items: [mv(1)] }); h.set({ v: mv(i + 1), items: [mv(9)] }); return h.y.v.x; }
function runE(i: number): number { const ys: IY[] = []; ys.push({ v: mv(i), items: [mv(9)] }); ys.push(mkY(i)); return ys.length + ys[1].v.x; }
function runF(i: number): number { return hp({ x: i, y: 2 }) + h2(GY); }
function runG(i: number): number { let y: IY = { v: mv(1), items: [mv(9)] }; for (let k = 0; k < 3; k++) { y = { v: mv(i + k), items: [mv(k)] }; } return y.v.x; }
function main() {
    let t = 0;
    for (let i = 0; i < 2000; i++) {
        t += runA(i) + runB(i) + runC(i) + runD(i) + runE(i) + runF(i) + runG(i);
    }
    print(t);
}

