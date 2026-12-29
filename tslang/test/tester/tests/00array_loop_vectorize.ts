// Array loops LLVM can vectorize (GitHub #1144 part b). array-loop-vectorize-ir.cmake reads the optimized IR:
// the element-wise kernels hold vector instructions, and the sums stay scalar - a floating-point sum keeps
// JavaScript's left-to-right order (user ruling 2026-12-08). main runs every kernel and checks its results.

// alias tags: with the length checked first and no growth inside, the data pointer is read once
export function scaleInside(a: number[], n: int) {
    if (n <= a.length) {
        for (let i = 0; i < n; i++) {
            __storeInside(a, i, __loadInside(a, i) * 0.5 + 1);
        }
    }
}

export function sumInside(a: number[], n: int): number {
    let s = 0.0;
    if (n <= a.length) {
        for (let i = 0; i < n; i++) {
            s += __loadInside(a, i);
        }
    }

    return s;
}

// a sum of products: with --fast-reductions the sum is reordered, and each product stays as it was
export function dotInside(a: number[], b: number[], n: int): number {
    let s = 0.0;
    if (n <= a.length && n <= b.length) {
        for (let i = 0; i < n; i++) {
            s += __loadInside(a, i) * __loadInside(b, i);
        }
    }

    return s;
}

// grow-check splitting: plain element writes, which grow the array past its end; a copy of the loop with no
// growth runs when the array is long enough
export function scaleNum(a: number[], n: int) {
    for (let i = 0; i < n; i++) {
        a[i] = a[i] * 0.5 + 1;
    }
}

export function addNum(a: number[], b: number[], c: number[], n: int) {
    for (let i = 0; i < n; i++) {
        a[i] = b[i] + c[i];
    }
}

export function addLen(a: number[], b: number[], c: number[]) {
    for (let i = 0; i < a.length; i++) {
        a[i] = b[i] + c[i];
    }
}

// IRCE: a window over an array, read and written behind its window checks as TypedArray.get/set do
class Win {
    data: f32[];
    first: int;
    count: int;

    constructor(n: int, first: int) {
        const d: f32[] = [];
        d.length = n;
        this.data = d;
        this.first = first;
        this.count = n - first;
    }

    get(i: int): f32 {
        if (i < 0 || i >= this.count) return 0;
        return __loadInside(this.data, this.first + i);
    }

    set(i: int, v: f32) {
        if (i < 0 || i >= this.count) return;
        __storeInside(this.data, this.first + i, v);
    }
}

export function stepWin(w: Win, n: int) {
    for (let i = 0; i < n; i++) {
        w.set(i, w.get(i) * 0.5 + 1);
    }
}

// integer bounds: `i < n` with `n: number` compares `(double)i`, which has no trip count; a copy comparing
// integers runs for every n where that says the same
// the length read once, before the loop (#2469): the index has fewer bits than the bound it is compared with
export function scaleLenLocal(a: number[], k: number) {
    const n = a.length;
    for (let i = 0; i < n; i++) {
        a[i] = a[i] * k;
    }
}

// (two past the end: it grows)
export function scaleLenPast(a: number[], k: number) {
    const n = a.length + 2;
    for (let i = 0; i < n; i++) {
        a[i] = i * k;
    }
}

export function scaleNumBound(a: number[], n: number) {
    for (let i = 0; i < n; i++) {
        a[i] = a[i] * 0.5 + 1;
    }
}

// `i <= n`: LLVM writes the latch as "leave on i > n"; the integer copy still runs
export function scaleNumUpTo(a: number[], n: number) {
    for (let i = 0; i <= n; i++) {
        a[i] = a[i] * 0.5 + 1;
    }
}

export function scaleWinBound(w: Win, n: number) {
    for (let i = 0; i < n; i++) {
        w.set(i, w.get(i) * 0.5 + 1);
    }
}

// two loops one after the other in another loop: each is split by itself, however many copies the loops
// before it made (TSLANG_ISSUES 273)
export function stencilTwice(a: number[], b: number[], rounds: int) {
    for (let r = 0; r < rounds; r++) {
        for (let i = 1; i < 63; i++) {
            b[i] = (a[i - 1] + 2.0 * a[i] + a[i + 1]) * 0.25;
        }
        for (let i = 1; i < 63; i++) {
            a[i] = (b[i - 1] + 2.0 * b[i] + b[i + 1]) * 0.25;
        }
    }
}

// the same loops from a kernel inlined twice, as the numeric benchmark's stencil is under own
function stencilStep(src: number[], dst: number[], n: int) {
    for (let i = 1; i < n - 1; i++) {
        dst[i] = (src[i - 1] + 2.0 * src[i] + src[i + 1]) * 0.25;
    }
}

export function stencilCalls(a: number[], b: number[], rounds: int) {
    for (let r = 0; r < rounds; r++) {
        stencilStep(a, b, 64);
        stencilStep(b, a, 64);
    }
}

export function sumWin(w: Win, n: int): number {
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        s += w.get(i);
    }

    return s;
}

// A local array whose length the loop's test reads (#2487). A store may grow the array and move it, so the
// array is read again after each one, and the loop has its array - and with the library, its length - under two
// names. Each loop is copied, the copy with no growth for when the stores stay inside the array.
function filled(n: number): number[] {
    const d: number[] = [];
    for (let i = 0; i < n; i++) d.push(i);
    return d;
}

export function localLen(n: number, reps: number): number {
    const d = filled(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < d.length; i++) d[i] = d[i] * 2;
    }

    return d[1] + d[d.length - 1];
}

export function localWhile(n: number, reps: number): number {
    const d = filled(n);
    for (let r = 0; r < reps; r++) {
        let i = 0;
        while (i < d.length) {
            d[i] = d[i] * 2;
            i++;
        }
    }

    return d[1] + d[d.length - 1];
}

export function localCompound(n: number, reps: number): number {
    const d = filled(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < d.length; i++) d[i] += 0.5;
    }

    return d[1] + d[d.length - 1];
}

export function localThree(n: number, reps: number): number {
    const a = filled(n), b = filled(n), o = filled(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < o.length; i++) o[i] = a[i] + b[i] * 0.5;
    }

    return o[1] + o[o.length - 1];
}

// an index that goes down, and one that goes up by two: copied, the highest index held against the length
export function localDown(n: number, reps: number): number {
    const d = filled(n);
    for (let r = 0; r < reps; r++) {
        for (let i = d.length - 1; i >= 0; i--) d[i] = d[i] * 2;
    }

    return d[1] + d[d.length - 1];
}

export function localStep2(n: number, reps: number): number {
    const d = filled(n);
    for (let r = 0; r < reps; r++) {
        for (let i = 0; i < d.length; i += 2) d[i] = d[i] * 2;
    }

    return d[1] + d[2] + d[d.length - 1];
}

// (an index that starts from a `number` is a `number`: not copied)
export function paramDown(d: number[], from: int) {
    for (let i = from; i >= 0; i--) d[i] = i + 0.5;
}

export function paramStep3(d: number[], n: number) {
    for (let i = 1; i < n; i += 3) d[i] = i + 0.25;
}

// (these leave the array: every store past its end grows it)
function growsDown(n: number): number {
    const d: number[] = [7, 7, 7];
    for (let i = n; i >= 0; i--) d[i] = i;
    return d.length * 1000 + d[n] + d[0] + d[1];
}

function growsStep2(n: number): number {
    const d: number[] = [7, 7, 7];
    for (let i = 0; i < n; i += 2) d[i] = i + 1;
    return d.length * 1000 + d[0] * 100 + d[1] * 10 + d[2];
}

function growsWhile(n: number): number {
    const d: number[] = [7, 7, 7];
    let i = 0;
    while (i <= d.length && i < n) {
        d[i] = i;
        i++;
    }

    return d.length * 1000 + d[d.length - 1];
}

function localLoops() {
    assert(localLen(37, 3) == 8 + 36 * 8, "localLen");
    assert(localLen(2, 1) == 4, "localLen, two");
    assert(localWhile(37, 2) == 4 + 36 * 4, "localWhile");
    assert(localCompound(37, 4) == 3 + 38, "localCompound");
    assert(localThree(37, 2) == 1.5 + 54, "localThree");
    assert(localDown(37, 3) == 8 + 36 * 8, "localDown");
    assert(localDown(2, 1) == 4, "localDown, two");
    assert(localStep2(37, 3) == 1 + 16 + 36 * 8, "localStep2");
    assert(localStep2(38, 1) == 1 + 4 + 37, "localStep2, the last one not written");

    const p: number[] = [9, 9, 9, 9, 9];
    paramDown(p, 3);
    assert(p[0] == 0.5 && p[3] == 3.5 && p[4] == 9 && p.length == 5, "paramDown inside");
    paramDown(p, 4);
    assert(p[4] == 4.5 && p.length == 5, "paramDown, from the last");
    paramDown(p, 6);
    assert(p[6] == 6.5 && p[5] == 5.5 && p.length == 7, "paramDown grows");
    paramDown(p, -1);
    assert(p[0] == 0.5 && p.length == 7, "paramDown, no round");

    const q: number[] = [9, 9, 9, 9, 9, 9, 9, 9];
    paramStep3(q, 8);
    assert(q[1] == 1.25 && q[4] == 4.25 && q[7] == 7.25 && q[2] == 9 && q[0] == 9 && q.length == 8, "paramStep3 inside");
    paramStep3(q, 12);
    assert(q[10] == 10.25 && q.length == 11, "paramStep3 grows");
    paramStep3(q, 1);
    assert(q[1] == 1.25 && q.length == 11, "paramStep3, no round");

    assert(growsDown(5) == 6000 + 5 + 0 + 1, "growsDown");
    assert(growsDown(2) == 3000 + 2 + 0 + 1, "growsDown, inside");
    assert(growsStep2(7) == 7000 + 100 + 70 + 3, "growsStep2");
    assert(growsStep2(3) == 3000 + 100 + 70 + 3, "growsStep2, inside");
    assert(growsWhile(6) == 6000 + 5, "growsWhile");
    assert(growsWhile(2) == 3000 + 7, "growsWhile, inside");
}

function main() {
    localLoops();
    // 2 elements before the window; n past the window's end reads 0 and writes nothing there
    const w = new Win(66, 2);
    stepWin(w, 70);
    assert(w.get(0) == 1 && w.get(63) == 1 && w.get(64) == 0, "stepWin");
    assert(w.data[0] == 0 && w.data[2] == 1, "stepWin left the elements before the window");
    assert(sumWin(w, 70) == 64, "sumWin");

    const a: number[] = [];
    for (let i = 0; i < 100; i++) {
        a.push(i);
    }

    scaleInside(a, 100);
    assert(a[0] == 1 && a[99] == 50.5, "scaleInside");
    assert(sumInside(a, 100) == 2575, "sumInside");
    assert(dotInside(a, a, 4) == 13.5, "dotInside");

    const x: number[] = [2, 4];
    scaleNum(x, 4);
    // (x[2] and x[3] were read before anything was written there: any number)
    assert(x.length == 4 && x[0] == 2 && x[1] == 3, "scaleNum grows past the end");
    x[3] = 1;
    const y: number[] = [1, 2, 3];
    const z: number[] = [10, 20, 30];
    addNum(x, y, z, 3);
    assert(x[0] == 11 && x[2] == 33 && x[3] == 1, "addNum");
    addLen(y, y, z);
    assert(y[0] == 11 && y[2] == 33 && y.length == 3, "addLen, a written array also read");

    const v: number[] = [2, 4, 6, 8];
    scaleNumBound(v, 2.5);
    assert(v[0] == 2 && v[2] == 4 && v[3] == 8 && v.length == 4, "scaleNumBound, 3 iterations");
    scaleNumBound(v, 5);
    assert(v[0] == 2 && v[3] == 5 && v.length == 5, "scaleNumBound grows past the end");
    scaleNumBound(v, NaN);
    assert(v[0] == 2 && v.length == 5, "scaleNumBound, NaN: none");

    const l: number[] = [];
    scaleLenLocal(l, 3);
    assert(l.length == 0, "scaleLenLocal, none");
    for (let i = 0; i < 37; i++) l.push(i);
    scaleLenLocal(l, 3);
    for (let i = 0; i < 37; i++) assert(l[i] == i * 3, "scaleLenLocal");
    assert(l.length == 37, "scaleLenLocal, as long");
    scaleLenPast(l, 2);
    for (let i = 0; i < 39; i++) assert(l[i] == i * 2, "scaleLenPast");
    assert(l.length == 39, "scaleLenPast grows past the end");
    const e: number[] = [];
    scaleLenPast(e, 5);
    assert(e.length == 2 && e[1] == 5, "scaleLenPast of none");

    const t: number[] = [2, 4, 6, 8];
    scaleNumUpTo(t, 1.5);
    assert(t[0] == 2 && t[1] == 3 && t[2] == 6 && t.length == 4, "scaleNumUpTo, 2 iterations");

    const u = new Win(10, 2);
    scaleWinBound(u, 3.5);
    assert(u.get(3) == 1 && u.get(4) == 0, "scaleWinBound, 4 iterations");

    const sa: number[] = [];
    const sb: number[] = [];
    const ca: number[] = [];
    const cb: number[] = [];
    for (let i = 0; i < 64; i++) {
        sa.push(i % 2 == 0 ? 4 : 0);
        sb.push(0);
        ca.push(i % 2 == 0 ? 4 : 0);
        cb.push(0);
    }

    // one round: b is 2 inside, then a is 2 inside but next to the ends, 1.5 there
    stencilTwice(sa, sb, 1);
    assert(sb[0] == 0 && sb[1] == 2 && sb[62] == 2 && sb[63] == 0, "stencilTwice, b");
    assert(sa[0] == 4 && sa[1] == 1.5 && sa[2] == 2 && sa[61] == 2 && sa[62] == 1.5 && sa[63] == 0 && sa.length == 64,
           "stencilTwice, a");
    stencilCalls(ca, cb, 1);
    assert(cb[1] == 2 && cb[62] == 2 && ca[1] == 1.5 && ca[2] == 2 && ca[62] == 1.5 && ca.length == 64, "stencilCalls");

    print("done.");
}
