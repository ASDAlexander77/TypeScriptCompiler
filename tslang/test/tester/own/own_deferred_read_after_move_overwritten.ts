// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_read_after_move_overwritten:
// `c` moved into `h.c`, which is overwritten on one path before `c` is read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class C { x: number = 5; }
class H { c: C | null = null; }
function f(k: number): number {
    const h = new H();
    const c = new C();
    c.x = k;
    h.c = c;
    if (c.x > 1) { h.c = null; }
    churn();
    return c.x + (h.c ? 100 : 0);
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += f(i & 3);
    print(f(0), f(3), t);
}
