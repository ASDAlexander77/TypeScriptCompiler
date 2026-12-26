// What a constructor left as a call stores in the fields of `this` is known to the code after the call (#2557):
// under rc and own the typed array's constructor is too long to be inlined, and a function that made an array of
// 32 tested each access against a count it had to read.
export function squares(): number {
    const h = new Int32Array(32);
    for (let i = 0; i < 32; i++) h[i] = i * i;
    let s: number = 0;
    for (let i = 0; i < 32; i++) s += h[i];
    return s;
}

export function ofLength(n: int): number {
    const h = new Float64Array(n);
    for (let i = 0; i < n; i++) h[i] = i * 0.5;
    let s: number = 0;
    for (let i = 0; i < n; i++) s += h[i];
    return s;
}

// what is known right after the call is not what holds later
function later(): number {
    let h = new Int32Array(8);
    for (let i = 0; i < 8; i++) h[i] = i + 1;
    const part = h.subarray(2, 6);
    let s: number = part.length * 1000;
    for (let i = 0; i < part.length; i++) s += part[i];
    h = new Int32Array(3);
    for (let i = 0; i < h.length; i++) s += h[i] + 1;
    return s + h.length;
}

function refused(n: int): string {
    try {
        const h = new Int32Array(n);
        return "made " + h.length;
    } catch (e: RangeError) {
        return "refused";
    }
}

class Counter {
    count: int;
    step: int;
    constructor(step: int) {
        this.count = 0;
        this.step = step;
        if (step > 100) this.count = 5;
    }
}

function counters(): number {
    const a = new Counter(3), b = new Counter(200);
    return a.count * 1000 + a.step * 100 + b.count * 10 + b.step;
}

function main() {
    assert(squares() == 10416, "squares");
    assert(ofLength(0) == 0 && ofLength(1) == 0 && ofLength(100) == 2475, "of a length");
    assert(later() == 4000 + 3 + 4 + 5 + 6 + 3 + 3, "later");
    assert(refused(4) == "made 4" && refused(0) == "made 0" && refused(-1) == "refused", "refused");
    assert(counters() == 550, "counters");
    print("done.");
}
