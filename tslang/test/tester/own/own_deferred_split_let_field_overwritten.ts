// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_split_let_field_overwritten:
// TSLANG_ISSUES 66: a `let` borrowing a field, given a fresh value on some paths only, the field overwritten.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

function rot(v: number[], a: number) {
    return [v[0] * a, v[1], v[2]];
}
class Cam {
    dir: number[] = [1.0, 0.0, 1.0];
    turn(c: boolean) {
        let dir = this.dir;
        if (c) {
            dir = rot(dir, 2.0);
        }
        this.dir = [5.0, 0.0, 0.0];
        churn();
        return dir[0];
    }
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) { const c = new Cam(); t += c.turn((i & 1) == 0) + c.turn(false); }
    const c = new Cam();
    print(c.turn(false), c.turn(true), t);
}
