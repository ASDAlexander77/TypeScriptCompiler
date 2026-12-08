// Alias-tag guard (GitHub #1144 part b), with the default library: two subarray views of one
// Float32Array written in one loop, and a Float16Array written and read. alias-guards-defaultlib.cmake
// runs it in every memory model.

function overlap(lo: Float32Array, hi: Float32Array, n: int) {
    for (let i = 0; i < n; i++) {
        lo[i] = i;
        hi[i] = hi[i] + 1;
    }
}

function halves(h: Float16Array, n: int): number {
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        h[i] = i + 0.5;
        s += h[i];
    }

    return s;
}

function main() {
    const f = new Float32Array(8);
    overlap(f.subarray(0, 6), f.subarray(2, 8), 6);
    const expected = [0, 1, 2, 3, 4, 5, 1, 1];
    for (let i = 0; i < 8; i++) {
        assert(f[i] == expected[i], "overlapping views written in order");
    }

    const h = new Float16Array(4);
    assert(halves(h, 4) == 8, "0.5 + 1.5 + 2.5 + 3.5");
    assert(h[3] == 3.5, "kept");

    print("ALL DONE");
}
