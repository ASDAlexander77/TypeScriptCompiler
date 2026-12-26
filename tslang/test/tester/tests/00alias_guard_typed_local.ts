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

// `a[i - 1]`: its test `i - 1 < count` is `i > count` by the time IRCE runs, the body on the branch's other side;
// ArrayRangeCheckFormPass writes it back, so the loop loses that check with the others and is a vector
// (the count is the module's, known only when the program runs)
let stencilCount0 = 64;
if (process.argv().length > 100) stencilCount0 = 3;
const stencilCount = stencilCount0;
export function stencilFilled(reps: int): number {
    const a = filled(stencilCount, 1), o = filled(stencilCount, 0);
    let c = 0.0;
    for (let r = 0; r < reps; r++) {
        for (let i = 1; i < stencilCount - 1; i++) o[i] = (a[i - 1] + a[i] + a[i + 1]) * 0.25;
        c += o[1] + o[stencilCount - 2];
    }

    return c;
}

// the same with the arrays and the count given: nothing above the loop says where the counter starts, and the
// three reads were threaded into paths with a step of the counter each, so the tests against 0 stayed and the
// loop was not split (#2514). CountedStepNoWrapPass says before that that the step does not wrap.
export function stencilOf(a: Float64Array, o: Float64Array, n: int): void {
    for (let i = 1; i < n - 1; i++) o[i] = (a[i - 1] + a[i] + a[i + 1]) * 0.25;
}

export function stencilOfLength(a: Float64Array, o: Float64Array): void {
    const n = a.length;
    for (let i = 1; i < n - 1; i++) o[i] = (a[i - 1] + a[i] + a[i + 1]) * 0.25;
}

// A counter that goes down (#2518): InstCombine writes the latch on the counter before its step, `i > 0`, where
// IRCE wants the loop's entry to say more than it does; ArrayRangeCheckFormPass writes it on the stepped counter.
export function stencilDown(a: Float64Array, o: Float64Array, n: int): void {
    for (let i = n - 2; i >= 1; i--) o[i] = (a[i - 1] + a[i + 1]) * 0.5;
}

export function halfDown(a: Float64Array, o: Float64Array, n: int): void {
    for (let i = n - 1; i >= 0; i--) o[i] = a[i] * 0.5;
}

// a loop with a `break`: IRCE takes each way out of a loop for as likely and expected too few checks to go;
// array-loop-vectorize-ir.cmake looks for the split (SPLIT_FUNCS)
export function sameBytes(a: Uint8Array, b: Uint8Array, n: int): boolean {
    let same = true;
    for (let i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            same = false;
            break;
        }
    }

    return same;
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
    // o[1] = (1 + 2 + 3) / 4, o[62] = (62 + 63 + 64) / 4
    assert(stencilFilled(2) == 2 * (1.5 + 47.25), "stencilFilled");
    const from = filled(40, 1), into = filled(40, 0);
    stencilOf(from, into, 40);
    assert(into[0] == 0 && into[1] == 1.5 && into[38] == 29.25 && into[39] == 39, "stencilOf");
    // a count past the arrays: what is read past the end is 0, what is written there is dropped
    stencilOf(from, into, 50);
    assert(into[0] == 0 && into[38] == 29.25 && into[39] == (39 + 40) * 0.25, "stencilOf, past the end");
    stencilOf(from, into, 2);
    stencilOf(from, into, -5);
    assert(into[1] == 1.5, "stencilOf, nothing to do");
    const short = filled(10, 0);
    stencilOfLength(from, short);
    assert(short[0] == 0 && short[1] == 1.5 && short[9] == (9 + 10 + 11) * 0.25, "stencilOfLength, a shorter target");
    stencilOfLength(short, into);
    assert(into[8] == (short[7] + short[8] + short[9]) * 0.25 && into[9] == 7.5, "stencilOfLength, a shorter source");
    const down = filled(40, 0);
    stencilDown(from, down, 40);
    assert(down[0] == 0 && down[1] == 2 && down[38] == 39 && down[39] == 39, "stencilDown");
    stencilDown(from, down, 50);
    assert(down[38] == 39 && down[39] == 19.5 && down[1] == 2, "stencilDown, past the end");
    stencilDown(from, down, 2);
    stencilDown(from, down, -5);
    assert(down[1] == 2 && down[0] == 0, "stencilDown, nothing to do");
    const few = filled(10, 0);
    halfDown(from, few, 40);
    assert(few[0] == 0.5 && few[9] == 5 && few.length == 10, "halfDown, a shorter target");
    halfDown(few, down, 40);
    assert(down[0] == 0.25 && down[9] == 2.5 && down[10] == 0 && down[39] == 0, "halfDown, a shorter source");
    halfDown(from, down, 0);
    assert(down[0] == 0.25, "halfDown, nothing to do");
    const x = new Uint8Array(40), y = new Uint8Array(40);
    for (let i = 0; i < 40; i++) { x[i] = i; y[i] = i; }
    assert(sameBytes(x, y, 40), "sameBytes");
    // past the end both read 0
    assert(sameBytes(x, y, 50), "sameBytes, past the end");
    y[39] = 7;
    assert(!sameBytes(x, y, 40) && sameBytes(x, y, 39) && sameBytes(x, y, 0), "sameBytes, the last one differs");
    const z = new Uint8Array(30);
    for (let i = 0; i < 30; i++) z[i] = i;
    assert(sameBytes(x, z, 30) && !sameBytes(x, z, 31) && !sameBytes(z, x, 40), "sameBytes, one array shorter");
    print("ALL DONE");
}
