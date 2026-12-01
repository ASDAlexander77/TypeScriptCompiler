// Atomics on plain arrays in a kernel (docs/gpu.md): every thread adds into the same few elements, and the result
// is checked against the same kernel run on the CPU. The values are whole numbers, so a float sum is exact in any
// order. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles it).
//
//   tslang --emit=exe gpu_atomics.ts -o gpu_atomics.exe     (or tslang --emit=jit gpu_atomics.ts)

@kernel
function combine(i: int, histogram: int[], bits: int[], extremes: int[], unsignedMax: u32[], sums: number[],
                 floatSums: float[], floatExtremes: float[], values: number[]) {
    // a histogram: 16 bins
    Atomics.add(histogram, i % 16, 1);
    Atomics.sub(histogram, 16, 1);

    Atomics.or(bits, 0, 1 << (i % 31));
    Atomics.and(bits, 1, ~(1 << (i % 31)));
    Atomics.xor(bits, 2, i);

    Atomics.max(extremes, 0, i * 7 % 1000 - 500);
    Atomics.min(extremes, 1, i * 7 % 1000 - 500);
    Atomics.max(unsignedMax, 0, i);

    // the sum of the values and of their squares
    const v = values[i];
    Atomics.add(sums, 0, v);
    Atomics.add(sums, 1, v * v);
    Atomics.max(sums, 2, v);
    Atomics.min(sums, 3, v);

    Atomics.add(floatSums, 0, 1);
    Atomics.max(floatExtremes, 0, i % 100);
    Atomics.min(floatExtremes, 1, i % 100);
}

// one thread wins: the first to swap 0 for its index + 1
@kernel
function race(i: int, flag: int[], winners: int[], slots: int[]) {
    if (Atomics.compareExchange(flag, 0, 0, i + 1) == 0) {
        Atomics.add(winners, 0, 1);
    }

    Atomics.exchange(flag, 1, i);
    Atomics.store(slots, i, Atomics.load(slots, i) + i);
}

function run(n: int, onGpu: boolean) {
    const histogram: int[] = [];
    for (let b = 0; b < 17; b++) histogram.push(0);
    const bits: int[] = [0, -1, 0];
    const extremes: int[] = [-1000000, 1000000];
    const unsignedMax: u32[] = [0];
    const sums: number[] = [0, 0, -1000000, 1000000];
    const floatSums: float[] = [0];
    const floatExtremes: float[] = [-1, 1000];
    const values: number[] = [];
    for (let i = 0; i < n; i++) values.push(i % 1000 - 300);

    if (onGpu) {
        gpuLaunch(combine, n, histogram, bits, extremes, unsignedMax, sums, floatSums, floatExtremes, values);
    } else {
        for (let i = 0; i < n; i++) combine(i, histogram, bits, extremes, unsignedMax, sums, floatSums, floatExtremes, values);
    }

    let text = "";
    for (let b = 0; b < 17; b++) text += histogram[b] + " ";
    text += "| " + bits[0] + " " + bits[1] + " " + bits[2] + " | " + extremes[0] + " " + extremes[1] + " " + unsignedMax[0];
    text += " | " + sums[0] + " " + sums[1] + " " + sums[2] + " " + sums[3];
    text += " | " + floatSums[0] + " " + floatExtremes[0] + " " + floatExtremes[1];
    return text;
}

function main() {
    const n = 1000000;
    const gpu = run(n, true);
    const cpu = run(n, false);
    print("gpu:", gpu);
    print("cpu:", cpu);
    assert(gpu == cpu);

    const m = 100000;
    const flag: int[] = [0, -1];
    const winners: int[] = [0];
    const slots: int[] = [];
    for (let i = 0; i < m; i++) slots.push(1);
    gpuLaunch(race, m, flag, winners, slots);

    let slotsRight = true;
    for (let i = 0; i < m; i++) if (slots[i] != i + 1) slotsRight = false;
    print("winners =", winners[0], "first =", flag[0] > 0 && flag[0] <= m, "last =", flag[1] >= 0 && flag[1] < m,
          "slots =", slotsRight);
    assert(winners[0] == 1 && flag[0] > 0 && flag[0] <= m && flag[1] >= 0 && flag[1] < m && slotsRight);
    print("atomics: ok");
}
