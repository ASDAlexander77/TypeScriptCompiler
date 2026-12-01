// Atomics on a plain array (number[], float[], int[], u32[]), the compiler's own (docs/gpu.md), here on the CPU:
// each returns the value the element had before, as JavaScript's Atomics do on a TypedArray (store returns the
// value stored). The element's type picks the instruction: a float add for number[], an integer one for int[].
// min and max are not JavaScript's. A kernel's run on the GPU is in test/gpu/gpu_atomics.ts.

function main() {
    const n: number[] = [1.5, 10, 0, 0];
    assert(Atomics.add(n, 0, 0.25) == 1.5 && n[0] == 1.75, "add on number[]");
    assert(Atomics.sub(n, 1, 2.5) == 10 && n[1] == 7.5, "sub on number[]");
    assert(Atomics.max(n, 2, -3) == 0 && n[2] == 0, "max keeps the larger");
    assert(Atomics.min(n, 2, -3) == 0 && n[2] == -3, "min takes the smaller");
    assert(Atomics.exchange(n, 3, 42.5) == 0 && n[3] == 42.5, "exchange on number[]");
    assert(Atomics.load(n, 3) == 42.5, "load on number[]");
    assert(Atomics.store(n, 3, 1.25) == 1.25 && n[3] == 1.25, "store returns the value stored");

    const f: float[] = [0.5, 8];
    assert(Atomics.add(f, 0, 0.25) == 0.5 && f[0] == 0.75, "add on float[]");
    assert(Atomics.max(f, 1, 9) == 8 && f[1] == 9, "max on float[]");

    const a: int[] = [5, 10, 6, 0, -4];
    assert(Atomics.add(a, 0, 3) == 5 && a[0] == 8, "add on int[]");
    assert(Atomics.sub(a, 1, 4) == 10 && a[1] == 6, "sub on int[]");
    assert(Atomics.and(a, 1, 3) == 6 && a[1] == 2, "and");
    assert(Atomics.or(a, 1, 5) == 2 && a[1] == 7, "or");
    assert(Atomics.xor(a, 1, 1) == 7 && a[1] == 6, "xor");
    assert(Atomics.compareExchange(a, 2, 6, 60) == 6 && a[2] == 60, "compareExchange swaps the expected value");
    assert(Atomics.compareExchange(a, 2, 6, 70) == 60 && a[2] == 60, "and leaves another as it is");
    assert(Atomics.max(a, 4, -9) == -4 && a[4] == -4, "max is signed on int[]");
    assert(Atomics.min(a, 4, -9) == -4 && a[4] == -9, "min is signed on int[]");

    // unsigned: 0xFFFFFFFF is the largest
    const u: u32[] = [1];
    Atomics.max(u, 0, 0xFFFFFFFF);
    assert(u[0] == 0xFFFFFFFF, "max is unsigned on u32[]");

    // an element given by an expression, and an array reached through an object, are evaluated once each
    let reads = 0;
    const holder = { values: [0, 0, 0] as int[] };
    const at = () => { reads++; return 2; };
    Atomics.add(holder.values, at(), 7);
    assert(reads == 1 && holder.values[2] == 7, "the index is evaluated once");

    print("done.");
}
