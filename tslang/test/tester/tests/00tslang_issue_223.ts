// TSLANG 223: object literal spreads and casts of `any` (2026-11-28).
// - `{ ...src, k: 3 }`: a field named after a spread writes over the spread's (it read src's `k`, in every model).
// - -mm=own: a spread of a plain literal (`{ ...{ s: "q" + i }, k: i }`) is its fields: its new string was never given
//   back.
// - -mm=own: a cast of an `any` to a tuple of no heap values (`<{ code: number }>a`) reads it: twice was "a second
//   reference", and of a box holding `{ code: 7 }` (an s32 field, one cast for each layout) it threw.

class P {
    constructor(public n: number) {}
}

function overrides() {
    const src = { k: 1, j: 5 };
    const b = { ...src, k: 3 };
    assert(b.k == 3 && b.j == 5, "a field after a spread");
    const d = { k: 0, ...src };
    assert(d.k == 1, "a spread after a field");
    const e = { ...src, k: "s" + 1 };
    assert(e.k == "s1" && e.j == 5, "a field of another type");
    const f = { ...src, j: new P(9) };
    assert(f.j.n == 9 && f.k == 1, "an object over a number");
}

function nestedLiterals() {
    let n = 0;
    for (let i = 0; i < 1000; i++) {
        const u = { ...{ s: "q" + i }, k: i };
        n += u.s.length + u.k;
    }

    assert(n == 3890 + 499500, "a spread of a literal");
    const c = { x: 0, ...({ y: "w" }) };
    assert(c.x == 0 && c.y == "w", "a parenthesized literal spread");
}

function anyCasts() {
    const a: any = { code: 7.5 };
    const c = <{ code: number }>a;
    const d = <{ code: number }>a;
    assert(c.code + d.code == 15, "two casts of one any");

    const i: any = { code: 7 };
    const j = <{ code: number }>i;
    assert(j.code == 7, "a box holding an s32 field");

    let total: number = 0;
    for (let k = 0; k < 100; k++) {
        const b: any = { code: k, w: 1 };
        const x = <{ code: number; w: number }>b;
        const y = <{ code: number; w: number }>b;
        total += x.code - y.code + x.w;
    }

    assert(total == 100, "casts in a loop");
}

function main() {
    overrides();
    nestedLiterals();
    anyCasts();
    print("done.");
}
