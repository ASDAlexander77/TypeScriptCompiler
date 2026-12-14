// -mm=own (#1427): a `const` that aliases a local a closure captures and only reads borrows the cell's value, as it
// borrows a local no closure captures; it was refused as a second reference ("'s' takes a second reference").
class B { v: number; constructor(v: number) { this.v = v; } }
function twice(f: () => number): number { return f() + f(); }

function numbers(): number {
    const xs: number[] = [];
    for (let i = 0; i < 8; i++) xs.push(i);
    const s = xs;
    return s[3] + s.length + twice(() => xs[2]);
}

function objects(round: number): number {
    const bs: B[] = [];
    for (let i = 0; i < 4; i++) bs.push(new B(i + round));
    const first = twice(() => bs[0].v);
    const s = bs;
    s.push(new B(100));
    let sum = first;
    for (const b of s) sum += b.v;
    return sum + twice(() => bs.length);
}

function main() {
    let total: number = 0;
    for (let round = 0; round < 1000; round++) total += numbers() + objects(round);
    print(total);
    assert(total == 3128000);
    print("done.");
}
