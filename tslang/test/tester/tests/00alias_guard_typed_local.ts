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

function main() {
    // 0 -> 1 -> 1.5
    assert(scaleLocalF32(8, 2) == 3, "scaleLocalF32");
    assert(scaleLocalF32(1000, 1) == 2, "scaleLocalF32, 1000");
    assert(fillThenScale(10) == 20, "fillThenScale");
    print("ALL DONE");
}
