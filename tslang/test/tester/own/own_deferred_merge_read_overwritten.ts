// -mm=own: accepted since deferred releases (TSLANG 247): the assignment's release of the field's old value,
// which a local still uses, is kept in a temporary and freed at the function's exit. Was own_err_merge_read_overwritten:
// `c` is `n.c` or `m.c` through a merge, and `n.c` is overwritten before the read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class C {
    v: number[] = [];
    constructor(public x: number) {}
}
class N {
    c: C | null = null;
}
function f(withN: boolean, withM: boolean): number {
    const n = new N();
    const m = new N();
    if (withN) n.c = new C(1);
    if (withM) m.c = new C(3);
    const c = n.c ?? m.c;
    n.c = new C(2);
    churn();
    return c ? c.x : -1;
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += f(true, false) + f(false, true) + f(false, false) + f(true, true);
    print(f(true, false), f(false, true), f(false, false), f(true, true), t);
}
