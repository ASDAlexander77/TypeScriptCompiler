// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_moved_param_field_dropped:
// TSLANG_ISSUES 50: a value moved into a field of a parameter, the parameter given into a field that is then
// cleared; the value is read after.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class C { x: int = 5; }
class H { c: C | null = null; }
class K {
    h: H | null = null;
    run(h: H): int {
        const c = new C();
        h.c = c;
        this.h = h;
        this.h = null;
        churn();
        return c.x;
    }
}
function main() {
    let t: int = 0;
    for (let i: int = 0; i < 1000; i++) t += new K().run(new H());
    print(new K().run(new H()), t);
}
