// -mm=own --own-fallback=count still rejects (#1358): a closure in a generator that assigns the generator's parameter.
// The parameter's cell borrows the caller's value; the flag counted the cell as the generator's own, and the assignment
// freed the caller's value (it crashed).
class S { v: number[] = []; constructor(public x: number) { this.v.push(x); } }
function* gen(c: S, i: number) {
    const set = () => { c = new S(i + 1); };
    yield c.v[0];
    set();
    yield c.v[0];
}
function main() {
    let total = 0;
    for (let i = 0; i < 10; i++) {
        const a = new S(i % 5);
        for (const n of gen(a, i % 5)) { total += n; }
        total += a.v[0];
    }
    print(total);
}
