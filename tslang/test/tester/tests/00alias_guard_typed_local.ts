// A local Float32Array (TSLANG_ISSUES 270): under gc and none it lives on the stack, and its constructor is told
// it does not keep `this` (the borrow facts, as LLVM's captures(address)), so the loop reads the window's fields
// once and vectorizes. array-loop-vectorize-ir.cmake reads scaleLocalF32's optimized IR; main checks results,
// with the window's fields read again after the constructor and after a call that gets the array.

export function scaleLocalF32(n: number, reps: number): number {
    const a = new Float32Array(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < n; i++) a[i] = a[i] * 0.5 + 1;
    }

    return a[0] + a[n - 1];
}

function fill(a: Float32Array, v: number) {
    for (let i = 0; i < a.length; i++) a[i] = v;
}

// the array handed to a call that writes it: the loop after it sees what the call wrote
export function fillThenScale(n: int): number {
    const a = new Float32Array(n);
    fill(a, 4);
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        a[i] = a[i] * 0.5;
        s += a[i];
    }

    return s;
}

// arrays filled by a helper, then a loop over them bounded by the same count: the fill loops are inlined above
// the loop, which leaves its entry test (`0 < n`) theirs, and IRCE's split of the last fill loop puts a join
// between that test and the loop. The loop itself says it started below its bound (ArrayLoopEntryPass), so it
// loses its three window checks and is a vector; array-loop-vectorize-ir.cmake looks for its vector multiply
function filled(n: int, k: number): Float64Array {
    const a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = i + k;
    return a;
}

export function mulFilled(n: int, reps: int): number {
    const a = filled(n, 1), b = filled(n, 2), o = filled(n, 3);
    let c = 0.0;
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < n; i++) o[i] = a[i] * b[i];
        c += o[r];
    }

    return c;
}

// the bound above the arrays' length: the iterations past it read 0 and write nothing
export function mulFilledPast(n: int, more: int): number {
    const a = filled(n, 1), b = filled(n, 2), o = filled(n, 3);
    const m = n + more;
    let c = 0.0;
    for (let r = 0; r < 2; r++) {
        for (let i = 0; i < m; i++) o[i] = a[i] * b[i];
        c += o[n - 1] + o.length;
    }

    return c;
}

function main() {
    // 0 -> 1 -> 1.5
    assert(scaleLocalF32(8, 2) == 3, "scaleLocalF32");
    assert(scaleLocalF32(1000, 1) == 2, "scaleLocalF32, 1000");
    assert(fillThenScale(10) == 20, "fillThenScale");
    // o[r] = (r + 1) * (r + 2): 2 + 6 + 12
    assert(mulFilled(100, 3) == 20, "mulFilled");
    assert(mulFilled(1, 1) == 2, "mulFilled, one element");
    assert(mulFilled(0, 0) == 0, "mulFilled, none");
    // o[9] = 10 * 11, and the length stays 10
    assert(mulFilledPast(10, 7) == 2 * (110 + 10), "mulFilledPast");
    assert(mulFilledPast(10, 0) == 2 * (110 + 10), "mulFilledPast, the same bound");
    print("ALL DONE");
}
