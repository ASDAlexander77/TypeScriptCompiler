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

function main() {
    assert(scaleLocal(4, 1) == 1 + 2.5, "scaleLocal");
    const a: number[] = [0, 0, 0];
    addLenDl(a, [1, 2, 3], [10, 20, 30]);
    assert(a[0] == 11 && a[2] == 33 && a.length == 3, "addLenDl");
    print("done.");
}
