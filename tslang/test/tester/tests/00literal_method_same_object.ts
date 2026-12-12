// An object literal with methods, given for an object type: its integer fields are numbers (as TypeScript infers), and a
// method fits the type's whatever its `this`, so the parameter is the same object - the method reads its own fields, and
// a change through either is seen through the other (#1257: `y` an s32 in the literal and a number in the type made a
// copy in the type's layout, which `len` read with the literal's offsets)
function use(o: { x: number; y: number; len(): number }) { return o.len() + o.x; }

function sum(n: number) {
    let t: number = 0;
    for (let i = 0; i < n; i++) {
        const o = { x: i as number, y: i + 1, len(): number { return this.x + this.y; } };
        t += use(o);
    }
    return t;
}

function bump(c: { n: number; inc(): void }) {
    c.inc();
    c.n += 10;
}

function main() {
    assert(sum(100) == 14950, "sum(100)");
    assert(sum(1) == 1, "sum(1)");
    assert(sum(2) == 5, "sum(2)");

    const c = { n: 1, inc() { this.n++; } };
    bump(c);
    assert(c.n == 12, "the same object");
    c.inc();
    assert(c.n == 13, "its method");
    print("done.");
}
