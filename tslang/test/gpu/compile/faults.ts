// every way a kernel writes an element is guarded and recorded, so no trap is left: a store, `+=`, an Atomics, a
// tuple's field, a whole element, a helper's write (a typed array's: faults/typed_array.ts)
function put(a: number[], at: int, v: number) {
    a[at] = v;
}

@kernel
function k(i: int, a: number[], counts: int[], ps: { x: number, y: number }[], ts: [number, int][]) {
    a[i + 1] = i;
    counts[i] += 2;
    Atomics.add(counts, i, 1);
    ps[i].y = 3;
    ts[i] = [i, i];
    put(a, i + 2, 1);
}

function main() {
    const a: number[] = [0];
    const counts: int[] = [0];
    const ps: { x: number, y: number }[] = [{ x: 0, y: 0 }];
    const ts: [number, int][] = [[0, 0]];
    gpuLaunch(k, 1, a, counts, ps, ts);
}
