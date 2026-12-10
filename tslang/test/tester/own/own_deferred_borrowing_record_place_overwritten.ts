// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_borrowing_record_place_overwritten:
// the literal borrows the field `c.pos`, which is given a new value before the literal is read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class V {
    constructor(public x: number) {}
}
interface Ray { start: V; dir: V; }
function len(r: Ray) { return r.start.x + r.dir.x; }
class Cam {
    pos: V = new V(3);
}
function f(): number {
    const c = new Cam();
    const r: Ray = { start: c.pos, dir: new V(1) };
    c.pos = new V(9);
    churn();
    return len(r) * 10 + c.pos.x;
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += f();
    print(f(), t);
}
