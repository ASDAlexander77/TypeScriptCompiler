// A function with exception handling is inlined as any other (#2489): on Windows one with a `try`, or with a value to
// give back when a call throws, was kept out of line, so under rc a helper with `any` parameters was a call and two
// boxes for each use.
class Fault {
    constructor(public text: string) {}
}

function halfOf(a: any): number { return <number>a / 2; }
export function halves(n: int): number { let c: number = 0; for (let i = 0; i < n; i++) c += halfOf(i); return c; }

function checked(x: number): number {
    try {
        if (x < 0) throw new Fault("negative");
        return x * 2;
    } catch (e) {
        return -1;
    }
}
export function doubles(n: int): number { let c: number = 0; for (let i = -2; i < n; i++) c += checked(i); return c; }

let closed = 0;
function counted(x: number): number {
    try {
        if (x == 3) throw new Fault("three");
        return x + 1;
    } finally {
        closed++;
    }
}
export function counts(n: int): number {
    let c: number = 0;
    for (let i = 0; i < n; i++) {
        try { c += counted(i); } catch (e) { c += 100; }
    }

    return c;
}

function main() {
    assert(halves(5) == 5, "halves");
    assert(doubles(4) == 10, "doubles");
    closed = 0;
    assert(counts(6) == 117, "counts");
    assert(closed == 6, "finally ran each time");
    print("done.");
}
