// TSLANG 238: under -mm=own a closure given straight to a function that only calls it was taken to move a class
// instance it captures, held by a `const`: "'B' is used here after its value was moved" (in a loop: "moved inside a
// loop"). A closure that does not escape borrows what a named `const` owns, as it borrows a parameter.

type UVFn = (u: number, v: number) => number[];

@final class Back {
    k: number = 2.0;
    pt(x: number): number {
        return x * this.k;
    }
}

function surf(fn: UVFn, n: int): number[] {
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
        const r = fn(i / n, 0.5);
        out.push(r[0]);
    }

    return out;
}

function noLoop(): number {
    const B = new Back();
    const a = surf((u: number, v: number): number[] => [B.pt(u), v], 4);
    const churn = new Back();
    churn.k = 100.0;
    const b = surf((u: number, v: number): number[] => [B.pt(u), v], 4);
    return a[1] + b[2] + B.pt(1.0);
}

function inLoop(): number {
    const B = new Back();
    let s = 0.0;
    for (let i = 0; i < 3; i++) {
        const a = surf((u: number, v: number): number[] => [B.pt(u), v], 2);
        const churn = new Back();
        churn.k = 100.0;
        s += a[1];
    }

    return s + B.k;
}

function main() {
    const x = noLoop();
    const y = inLoop();
    print(x, y);
    assert(x == 3.5 && y == 5);
    print("done.");
}
