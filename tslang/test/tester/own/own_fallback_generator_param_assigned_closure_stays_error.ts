// -mm=own --own-fallback=count still rejects (#1358): a generator that assigns its own parameter, which a closure in it
// also reads. The assignment in the generator's `next` would free the caller's value through the parameter's cell (it
// crashed). Plain own refuses the closure already; the flag counted it.
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
function* gen(c: S, i: number) {
    const g = () => c.v[0];
    yield g();
    c = new S(i + 1);
    yield g();
}
function main() {
    let total = 0;
    for (let i = 0; i < 3; i++) {
        const a = new S(i);
        for (const n of gen(a, i)) { total += n; }
        total += a.v[0];
    }
    print(total);
}
