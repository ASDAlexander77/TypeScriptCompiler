// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_union_moved:
// `c` moved into the nullable field, which is set to null before `c` is read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class C { x: number = 5; v: number[] = [1, 2]; }
class H { c: C | null = null; }
function f(): number {
    const h = new H();
    const c = new C();
    h.c = c;
    h.c = null;
    churn();
    return c.x + c.v[1];
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += f();
    print(f(), t);
}
