// -mm=own: accepted since deferred releases (TSLANG 247): the assignment's release of the field's old value,
// which a local still uses, is kept in a temporary and freed at the function's exit. Was own_err_borrowed_result_outlives:
// `c` borrows what `firstOf(h)` returned, a field under `h`, which is overwritten before `c.x` is read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class C {
    constructor(public x: number) {}
}
class H {
    c: C = new C(0);
}
function firstOf(h: H) {
    return h.c;
}
function f(k: number): number {
    const h = new H();
    h.c = new C(k);
    const c = firstOf(h);
    h.c = new C(9);
    churn();
    return c.x * 10 + h.c.x;
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += f(i);
    print(f(4), t);
}
