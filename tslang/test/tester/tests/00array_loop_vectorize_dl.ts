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

// A local array whose length the loop's test reads (#2487). A store may grow the array and move it, so the
// array is read again after each one, and the loop has its array - and with the library, its length - under two
// names. Each loop is copied, the copy with no growth for when the stores stay inside the array.
function filledDl(n: number): number[] {
    const d: number[] = [];
    for (let i = 0; i < n; i++) d.push(i);
    return d;
}

export function localLenDl(n: number, reps: number): number {
    const d = filledDl(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < d.length; i++) d[i] = d[i] * 2;
    }

    return d[1] + d[d.length - 1];
}

export function localWhileDl(n: number, reps: number): number {
    const d = filledDl(n);
    for (let r = 0; r < reps; r++) {
        let i = 0;
        while (i < d.length) {
            d[i] = d[i] * 2;
            i++;
        }
    }

    return d[1] + d[d.length - 1];
}

export function localCompoundDl(n: number, reps: number): number {
    const d = filledDl(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < d.length; i++) d[i] += 0.5;
    }

    return d[1] + d[d.length - 1];
}

export function localThreeDl(n: number, reps: number): number {
    const a = filledDl(n), b = filledDl(n), o = filledDl(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < o.length; i++) o[i] = a[i] + b[i] * 0.5;
    }

    return o[1] + o[o.length - 1];
}

// an index that goes down, and one that goes up by two: copied, the highest index held against the length
export function localDownDl(n: number, reps: number): number {
    const d = filledDl(n);
    for (let r = 0; r < reps; r++) {
        for (let i = d.length - 1; i >= 0; i--) d[i] = d[i] * 2;
    }

    return d[1] + d[d.length - 1];
}

export function localStep2Dl(n: number, reps: number): number {
    const d = filledDl(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < d.length; i += 2) d[i] = d[i] * 2;
    }

    return d[1] + d[2] + d[d.length - 1];
}

// (an index that starts from a `number` is a `number`: not copied)
export function paramDownDl(d: number[], from: int) {
    for (let i = from; i >= 0; i--) d[i] = i + 0.5;
}

export function paramStep3Dl(d: number[], n: number) {
    for (let i = 1; i < n; i += 3) d[i] = i + 0.25;
}

// (these leave the array: every store past its end grows it)
function growsDownDl(n: number): number {
    const d: number[] = [7, 7, 7];
    for (let i = n; i >= 0; i--) d[i] = i;
    return d.length * 1000 + d[n] + d[0] + d[1];
}

function growsStep2Dl(n: number): number {
    const d: number[] = [7, 7, 7];
    for (let i = 0; i < n; i += 2) d[i] = i + 1;
    return d.length * 1000 + d[0] * 100 + d[1] * 10 + d[2];
}

function growsWhileDl(n: number): number {
    const d: number[] = [7, 7, 7];
    let i = 0;
    while (i <= d.length && i < n) {
        d[i] = i;
        i++;
    }

    return d.length * 1000 + d[d.length - 1];
}

function localLoopsDl() {
    assert(localLenDl(37, 3) == 8 + 36 * 8, "localLen");
    assert(localLenDl(2, 1) == 4, "localLen, two");
    assert(localWhileDl(37, 2) == 4 + 36 * 4, "localWhile");
    assert(localCompoundDl(37, 4) == 3 + 38, "localCompound");
    assert(localThreeDl(37, 2) == 1.5 + 54, "localThree");
    assert(localDownDl(37, 3) == 8 + 36 * 8, "localDown");
    assert(localDownDl(2, 1) == 4, "localDown, two");
    assert(localStep2Dl(37, 3) == 1 + 16 + 36 * 8, "localStep2");
    assert(localStep2Dl(38, 1) == 1 + 4 + 37, "localStep2, the last one not written");

    const p: number[] = [9, 9, 9, 9, 9];
    paramDownDl(p, 3);
    assert(p[0] == 0.5 && p[3] == 3.5 && p[4] == 9 && p.length == 5, "paramDown inside");
    paramDownDl(p, 4);
    assert(p[4] == 4.5 && p.length == 5, "paramDown, from the last");
    paramDownDl(p, 6);
    assert(p[6] == 6.5 && p[5] == 5.5 && p.length == 7, "paramDown grows");
    paramDownDl(p, -1);
    assert(p[0] == 0.5 && p.length == 7, "paramDown, no round");

    const q: number[] = [9, 9, 9, 9, 9, 9, 9, 9];
    paramStep3Dl(q, 8);
    assert(q[1] == 1.25 && q[4] == 4.25 && q[7] == 7.25 && q[2] == 9 && q[0] == 9 && q.length == 8, "paramStep3 inside");
    paramStep3Dl(q, 12);
    assert(q[10] == 10.25 && q.length == 11, "paramStep3 grows");
    paramStep3Dl(q, 1);
    assert(q[1] == 1.25 && q.length == 11, "paramStep3, no round");

    assert(growsDownDl(5) == 6000 + 5 + 0 + 1, "growsDown");
    assert(growsDownDl(2) == 3000 + 2 + 0 + 1, "growsDown, inside");
    assert(growsStep2Dl(7) == 7000 + 100 + 70 + 3, "growsStep2");
    assert(growsStep2Dl(3) == 3000 + 100 + 70 + 3, "growsStep2, inside");
    assert(growsWhileDl(6) == 6000 + 5, "growsWhile");
    assert(growsWhileDl(2) == 3000 + 7, "growsWhile, inside");
}

function main() {
    localLoopsDl();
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
