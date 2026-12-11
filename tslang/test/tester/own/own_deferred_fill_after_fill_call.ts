// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_fill_after_fill_call:
// TSLANG_ISSUES 47: `fill` fills `cached` and returns it; `bad` then stores a new value over it and reads
// what `fill` returned.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class Q {
    constructor(public h: number) {}
}
class Dev {
    cached: Q | undefined;
    fill(): Q {
        if (!this.cached) this.cached = new Q(1);
        return this.cached;
    }
    bad(): number {
        if (!this.cached) {
            const x = this.fill();
            this.cached = new Q(2);
            churn();
            return x.h * 10 + this.cached.h;
        }
        return 0;
    }
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += new Dev().bad();
    const d = new Dev();
    print(d.bad(), d.bad(), t);
}
