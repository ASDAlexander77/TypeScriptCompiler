// An `any` local that only ever holds numbers (#2489): `let x: any = 0; for (...) x = x + 1; return <number>x;`. Each
// `+` made a box for its result and found what its operands are by their type names. The local is a `number` where
// nothing can tell; any other use of it leaves it an `any`.

export function carried(n: int): number { let x: any = 0; for (let i = 0; i < n; i++) x = x + 1; return <number>x; }

export function worked(): number {
    let x: any = 7;
    x += 2; x *= 3; x = x / 2; x -= 0.5; x++; x--; x = -x + 100; x %= 9; x **= 2;
    if (x > 3 && x != 5) x = x - 1;
    for (let k = 0; k < 3; x++) k++;
    return <number>x;
}

export function halved(): number { let x: any = 7; x = x / 2; return x as number; }
export function pastInt(): number { let x: any = 2147483647; x = x + 1; return <number>x; }
export function negative(): number { let x: any = -3; while (x < 2) x += (<number>x) * (<number>x) / 9 + 0.5; return <number>x; }

// stays an `any`: it is given to a template, becomes a string, is written by a function inside, gives its type to
// another, is given a boolean, is given to a call
export function shown(): string { let x: any = 1; x = x + 1; return `${x}`; }
export function texted(): string { let x: any = 1; x = "a" + x; return <string>x; }
export function captured(): number { let x: any = 1; const f = () => { x = x + 1; }; f(); return <number>x; }
export function typed(): any { let x: any = 1; x = x + 1; const y = x; return y; }
export function swapped(): string { let x: any = 1; x = x + 1; x = true; return <boolean>x ? "yes" : "no"; }
function typeName(v: any): string { return typeof v; }
export function given(): string { let x: any = 1; x = x + 1; return typeName(x); }
export function assigned(): number { let x: any = 1; let y: any = 0; y = (x = x + 4); return <number>y; }

function main() {
    assert(carried(3000) == 3000, "carried");
    assert(worked() == 38, "worked");
    assert(halved() == 3.5, "halved");
    assert(pastInt() == 2147483648, "past an int");
    assert(negative() == 2.1225247144322408, "negative");
    assert(shown() == "2", "shown");
    assert(texted() == "a1", "texted");
    assert(captured() == 2, "captured");
    assert(typed() == 2, "typed");
    assert(swapped() == "yes", "swapped");
    assert(given() == "number", "given");
    assert(assigned() == 5, "assigned");
    print("done.");
}
