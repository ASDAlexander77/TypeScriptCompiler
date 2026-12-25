// Array loops LLVM can vectorize, compiled with the default library (GitHub #1144 part b): its negative-index
// check throws a RangeError from a stack slot of its own. array-loop-vectorize-ir.cmake (DEFAULT_LIB) reads the
// optimized IR; main checks the results.

// a local array filled by push, scaled over a `number` bound, as the micro benchmark's number[] loop
export function scaleLocal(n: number, reps: number): number {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < n; i++) a[i] = a[i] * 0.5 + 1;
    }

    return a[0] + a[a.length - 1];
}

export function addLenDl(a: number[], b: number[], c: number[]) {
    for (let i = 0; i < a.length; i++) {
        a[i] = b[i] + c[i];
    }
}

// the length read once, before the loop (#2469)
export function scaleLenLocalDl(a: number[], k: number) {
    const n = a.length;
    for (let i = 0; i < n; i++) {
        a[i] = a[i] * k;
    }
}

// a loop inlined into a routine with an array to release: the growth unwinds to its cleanup (#2469: on Windows no
// such loop was copied)
function scaleBy(d: number[], k: number) { for (let i = 0; i < d.length; i++) d[i] = d[i] * k; }
function scaleByLocal(d: number[], k: number) { const n = d.length; for (let i = 0; i < n; i++) d[i] = d[i] * k; }
export function scaleHeld(d: number[], k: number): number {
    const held: number[] = [k, k + 1];
    scaleBy(d, k);
    return held[1];
}

export function scaleHeldLocal(d: number[], k: number): number {
    const held: number[] = [k, k + 1];
    scaleByLocal(d, k);
    return held[1];
}

function main() {
    const l: number[] = [];
    for (let i = 0; i < 37; i++) l.push(i);
    scaleLenLocalDl(l, 3);
    for (let i = 0; i < 37; i++) assert(l[i] == i * 3, "scaleLenLocalDl");
    assert(l.length == 37, "scaleLenLocalDl, as long");
    assert(scaleHeld(l, 2) == 3 && scaleHeldLocal(l, 0.5) == 1.5, "scaleHeld");
    for (let i = 0; i < 37; i++) assert(l[i] == i * 3, "scaleHeld, twice and back");
    assert(scaleLocal(4, 1) == 1 + 2.5, "scaleLocal");
    const a: number[] = [0, 0, 0];
    addLenDl(a, [1, 2, 3], [10, 20, 30]);
    assert(a[0] == 11 && a[2] == 33 && a.length == 3, "addLenDl");
    print("done.");
}
