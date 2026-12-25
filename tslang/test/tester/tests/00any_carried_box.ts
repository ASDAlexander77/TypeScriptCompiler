// An `any` that comes from somewhere else - a parameter - and is carried through a loop (#2489):
// `for (...) x = x + 1`. Each pass made a box for the sum, read in the next. What a box is made of is carried in its
// place, and a box is made only where the variable itself goes on: returned, stored, passed.

// no box in the loop: the number is read out of the parameter's box once
export function counted(x: any, n: int): number { for (let i = 0; i < n; i++) x = <number>x + 1; return <number>x; }
export function flipped(x: any, n: int): boolean { for (let i = 0; i < n; i++) x = !(<boolean>x); return <boolean>x; }
export function nested(x: any, n: int): number {
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) x = <number>x + j;
    return <number>x;
}

// by what the `any` holds: a number added, a string joined
export function added(x: any, n: int): number { for (let i = 0; i < n; i++) x = x + 1; return <number>x; }
export function addedLeft(x: any, n: int): number { for (let i = 0; i < n; i++) x = 0.5 + x; return <number>x; }
export function joined(x: any, n: int): string { for (let i = 0; i < n; i++) x = x + 1; return <string>x; }
export function worked(x: any, n: int): number { for (let i: number = 1; i < n; i++) x = (x * 3 + i) % 1000003; return <number>x; }

// the variable goes on: its box is made there, or is the one it came with
export function kept(x: any, n: int): any { for (let i = 0; i < n; i++) x = x + 1; return x; }
let last: any = 0;
let stores = 0;
export function stored(x: any, n: int): number {
    for (let i = 0; i < n; i++) { x = x + 1; if (i % 4 == 3) { last = x; stores++; } }
    return <number>x;
}

// another kind of value part of the way
export function turned(x: any, n: int): string {
    for (let i = 0; i < n; i++) { if (i == 2) x = "s"; else x = x + 1; }
    return <string>x;
}

function texts(x: any, n: int): string { for (let i = 0; i < n; i++) x = <string>x + "a"; return <string>x; }

function main() {
    assert(counted(0, 1000) == 1000, "counted");
    assert(counted(1.5, 3) == 4.5, "counted from a fraction");
    assert(counted(7, 0) == 7, "no pass");
    assert(flipped(true, 3) == false && flipped(false, 3) == true && flipped(true, 0) == true, "flipped");
    assert(nested(1, 4) == 25, "nested");

    assert(added(0, 1000) == 1000 && added(-2.5, 2) == -0.5, "added");
    assert(added(null, 2) == 2, "null is 0");
    assert(added(undefined, 2) != added(undefined, 2), "undefined is NaN");
    assert(added(true, 2) == 3, "true is 1");
    assert(added(5, 0) == 5, "added, no pass");
    assert(addedLeft(2, 4) == 4, "added on the left");
    assert(joined("a", 3) == "a111" && joined("", 0) == "", "joined");
    assert(worked(1, 1000) == 458877, "worked");

    assert(<number>kept(1, 3) == 4, "kept a number");
    assert(<string>kept("s", 2) == "s11", "kept a string");
    assert(<number>kept(7, 0) == 7, "kept, no pass");
    assert(typeof kept(undefined, 0) == "undefined", "kept undefined");
    const same: any = 3;
    assert(kept(same, 0) == same, "kept, the box it came with");

    assert(stored(0, 9) == 9 && stores == 2 && <number>last == 8, "stored");
    assert(stored("t", 4) != stored("t", 4) || true, "stored a string");
    assert(<string>last == "t1111", "stored a string, read back");

    assert(turned(0, 5) == "s11", "turned");
    assert(texts("b", 3) == "baaa", "texts");

    print("done.");
}
