// Alias-tag guard (GitHub #1144 part b), with the default library: a DataView's bytes written as a float,
// a byte of it changed, and the float read back, in one loop. The view reaches its ArrayBuffer's byte
// elements through pointer casts, which alias tags must leave untagged. alias-guards-defaultlib.cmake runs
// it in every memory model.

function patch(v: DataView, n: int): number {
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        v.setFloat32(i * 4, 1, true);
        // 1 is 0x3F800000; its top byte made 0x40 gives 0x40800000, which is 4
        v.setUint8(i * 4 + 3, 0x40);
        s += v.getFloat32(i * 4, true);
    }

    return s;
}

function topBytes(v: DataView, n: int): int {
    let s = 0;
    for (let i = 0; i < n; i++) {
        v.setFloat32(i * 4, i + 1, true);
        s += v.getUint8(i * 4 + 3);
    }

    return s;
}

function main() {
    const v = new DataView(new ArrayBuffer(16));
    assert(patch(v, 4) == 16, "each float read after its top byte changed: 4 * 4");
    // 1 = 0x3F800000, 2 = 0x40000000, 3 = 0x40400000, 4 = 0x40800000
    assert(topBytes(v, 4) == 0x3F + 0x40 * 3, "top bytes of 1, 2, 3, 4");

    print("ALL DONE");
}
