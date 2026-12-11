// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_field_alias:
// `a`'s array moved into `n.v`, and `n.v` overwritten before `a` is read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class N { v: number[] = []; }
function f(k: number): number {
    const a: number[] = [1, k];
    const n = new N();
    n.v = a;
    n.v = [2];
    churn();
    return a.length + a[1] + n.v[0];
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += f(i);
    print(f(5), t);
}
