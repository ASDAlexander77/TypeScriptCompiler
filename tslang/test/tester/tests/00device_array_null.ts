// A GpuArray or an NpuArray that may be null is compared with null as what it holds (#1659: it was never null). Nothing is made on a
// GPU here: test/gpu/compile/array_null.ts compiles the rest
class Holder {
    a: GpuArray<number> | null = null;
    n: NpuArray | null = null;
}

function isNull(g: GpuArray<number> | null) {
    return g === null;
}

function isNullNpu(g: NpuArray | null) {
    return g === null;
}

function main() {
    const h = new Holder();
    assert(h.a === null && !(h.a !== null) && h.a == null);
    assert(isNull(null) && isNull(h.a));
    assert(h.n === null && !(h.n !== null) && isNullNpu(h.n) && isNullNpu(null));
    let n = 0;
    if (h.a) n = 1;
    assert(n == 0 && !h.a);
    print("done.");
}

main();
