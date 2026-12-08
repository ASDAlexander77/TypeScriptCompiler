// Alias-tag guard (GitHub #1144 part b): array element memory reached through a reference as well as by
// index, in one loop. Alias tags must leave every reference access untagged, so the element store and
// the read through the pointer cast stay in order.

// a number element's high 32 bits read through a Reference<i32> cast, as the default library's hash does
function highWords(a: number[], hi: int[], n: int) {
    for (let i = 0; i < n; i++) {
        a[i] = i + 1;
        const r = <Reference<i32>>ReferenceOf(a[i]);
        hi[i] = Deref(r[1]);
    }
}

// an element written through a reference, then read by index
function doubleThroughRef(a: number[], n: int): number {
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        const before = a[i];
        atomicstore(ReferenceOf(a[i]), before * 2, 7);
        s += a[i];
    }

    return s;
}

function main() {
    const a: number[] = [0, 0, 0];
    const hi: int[] = [0, 0, 0];
    highWords(a, hi, 3);
    assert(hi[0] == 0x3FF00000 && hi[1] == 0x40000000 && hi[2] == 0x40080000, "high words of 1, 2, 3");

    const b: number[] = [1, 2, 3, 4];
    assert(doubleThroughRef(b, 4) == 20, "sum of the doubled elements");
    assert(b[0] == 2 && b[3] == 8, "elements doubled in place");

    print("done.");
}
