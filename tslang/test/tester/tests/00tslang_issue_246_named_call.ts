// TSLANG 246 (238's loop form): under -mm=own a closure given straight to a function that only calls it, inside a
// loop, was taken to move a class instance it captures when a `const` held it as a call's result (`const B =
// mk()`): "'B' is moved inside a loop but was made outside it". `new Back()` in its place was accepted. The
// canonicalizer, making the call direct, dropped what said a `const` holds the result as its value.

type UVFn = (u: number, v: number) => number[];

@final class Back {
    k: number = 2.0;
    xs: number[] = [];

    init(): void {
        this.xs.push(1.0);
    }

    pt(x: number): number {
        return x * this.k;
    }
}

function mk(): Back {
    const b = new Back();
    b.init();
    return b;
}

function surf(fn: UVFn, n: int): number[] {
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
        const r = fn(i / n, 0.5);
        out.push(r[0]);
    }

    return out;
}

function inLoop(): number {
    const B = mk();
    let t = 0.0;
    for (let f = 0; f < 3; f++) {
        const front = f === 0;
        const a = surf((u: number, v: number): number[] => [B.pt(u), front ? v : -v], 2);
        const churn = new Back();
        churn.k = 100.0;
        t += a[1];
    }

    return t + B.pt(1.0) + B.xs.length;
}

function main() {
    const x = inLoop();
    print(x);
    assert(x == 6);
    print("done.");
}
