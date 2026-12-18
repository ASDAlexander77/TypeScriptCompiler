// Loop-nest guard (GitHub #1845): a nest whose arrays do not overlap runs a copy in which each array's accesses are
// known apart from the others' (so matmul keeps c's row in registers across k); when the same array is passed twice,
// the nest as it was runs, and the results are those of the program as written. Each case is compared with the same
// arithmetic done in one flat loop, which is no nest.

const M: int = 64;

function matmul(a: number[], b: number[], c: number[], m: int) {
    for (let i = 0; i < m; i++) {
        for (let k = 0; k < m; k++) {
            const aik = a[i * m + k];
            for (let j = 0; j < m; j++) {
                c[i * m + j] += aik * b[k * m + j];
            }
        }
    }
}

// the same, in the same order, as one loop (a[i][k] read once, before its row is written)
function matmulFlat(a: number[], b: number[], c: number[], m: int) {
    let aik = 0.0;
    for (let t: int = 0; t < m * m * m; t++) {
        const j: int = t % m;
        const k: int = (t - j) / m % m;
        const i: int = (t - j - k * m) / (m * m);
        if (j == 0) {
            aik = a[i * m + k];
        }

        c[i * m + j] += aik * b[k * m + j];
    }
}

function scale(x: number[], y: number[], n: int) {
    for (let r = 0; r < 3; r++) {
        for (let i = 0; i < n; i++) {
            y[i] = y[i] * 0.5 + 1.5 * x[i];
        }
    }
}

function scaleFlat(x: number[], y: number[], n: int) {
    for (let t: int = 0; t < 3 * n; t++) {
        const i: int = t % n;
        y[i] = y[i] * 0.5 + 1.5 * x[i];
    }
}

function make(n: int, seed: int): number[] {
    const r: number[] = [];
    r.length = n;
    for (let i = 0; i < n; i++) {
        r[i] = (((i * seed) % 7) - 3) / 64;
    }

    return r;
}

function same(x: number[], y: number[], what: string) {
    assert(x.length == y.length, what + ": length");
    for (let i = 0; i < x.length; i++) {
        // a NaN on both sides is the same result
        assert(x[i] === y[i] || (x[i] != x[i] && y[i] != y[i]), what + ": element");
    }
}

function main() {
    // apart: the copy runs
    const a = make(M * M, 3), b = make(M * M, 5), c = make(M * M, 2);
    const fa = make(M * M, 3), fb = make(M * M, 5), fc = make(M * M, 2);
    for (let r = 0; r < 2; r++) {
        matmul(a, b, c, M);
        matmulFlat(fa, fb, fc, M);
    }
    same(c, fc, "apart");

    // c is a: the row written is read as a's row
    const a2 = make(M * M, 3), b2 = make(M * M, 5);
    const fa2 = make(M * M, 3), fb2 = make(M * M, 5);
    matmul(a2, b2, a2, M);
    matmulFlat(fa2, fb2, fa2, M);
    same(a2, fa2, "c is a");

    // c is b: the row written is read as b's rows
    const a3 = make(M * M, 3), b3 = make(M * M, 5);
    const fa3 = make(M * M, 3), fb3 = make(M * M, 5);
    matmul(a3, b3, b3, M);
    matmulFlat(fa3, fb3, fb3, M);
    same(b3, fb3, "c is b");

    // all three the same array
    const a4 = make(M * M, 3);
    const fa4 = make(M * M, 3);
    matmul(a4, a4, a4, M);
    matmulFlat(fa4, fa4, fa4, M);
    same(a4, fa4, "all the same");

    const x = make(1000, 3), y = make(1000, 5);
    const fx = make(1000, 3), fy = make(1000, 5);
    scale(x, y, 1000);
    scaleFlat(fx, fy, 1000);
    same(y, fy, "scale apart");

    const x2 = make(1000, 3);
    const fx2 = make(1000, 3);
    scale(x2, x2, 1000);
    scaleFlat(fx2, fx2, 1000);
    same(x2, fx2, "scale onto itself");

    print("done.");
}
