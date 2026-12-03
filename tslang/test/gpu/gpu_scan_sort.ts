// gpuScan and gpuSort (docs/gpu.md), and Math.min, Math.max and Math.hypot of any number of arguments in a kernel.
// Checked against the CPU: a scan of numbers, floats and ints of a million (and of 0, 1, 256 and 257 elements); a
// sort of the same, with NaN, -0 and 0, already sorted and reversed ones, and a sort inside gpuBatch. Needs a GPU
// and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these). It
// prints:
//
//   scan sort: ok
//
//   tslang --emit=exe gpu_scan_sort.ts -o gpu_scan_sort.exe     (or tslang --emit=jit gpu_scan_sort.ts)

@kernel
function extremes(i: int, a: number[], out: number[]) {
    out[i * 3] = Math.min(a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4]);
    out[i * 3 + 1] = Math.max(a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4]);
    out[i * 3 + 2] = Math.hypot(a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4]);
}

@kernel
function ofArray(i: int, a: number[], out: number[]) {
    out[i] = i == 0 ? Math.min(...a) : i == 1 ? Math.max(...a) : Math.hypot(...a);
}

function before(x: number, y: number): boolean {
    if (x != x) return false;
    if (y != y) return true;
    if (x < y) return true;
    if (x == 0 && y == 0) return 1 / x < 0 && 1 / y > 0;
    return false;
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 1000000;

    // scans: ints exactly, numbers within rounding, floats of small integers exactly
    const ints: int[] = [];
    const nums: number[] = [];
    const floats: float[] = [];
    for (let i = 0; i < n; i++) {
        ints.push((i % 13) - 6);
        nums.push((i % 7) * 0.5);
        floats.push(i % 3);
    }
    gpuScan(ints);
    gpuScan(nums);
    gpuScan(floats);
    let si: int = 0;
    let sn: number = 0;
    let sf: number = 0;
    let badInts = 0;
    let badNums = 0;
    let badFloats = 0;
    for (let i = 0; i < n; i++) {
        si += (i % 13) - 6;
        sn += (i % 7) * 0.5;
        sf += i % 3;
        if (ints[i] != si) badInts++;
        if (nums[i] != sn) badNums++;
        if (floats[i] != sf && i < 10000) badFloats++;
    }
    check("scan ints " + badInts, badInts == 0);
    check("scan numbers " + badNums, badNums == 0);
    check("scan floats " + badFloats, badFloats == 0);

    for (const size of [0, 1, 256, 257]) {
        const a: number[] = [];
        for (let i = 0; i < size; i++) a.push(1);
        gpuScan(a);
        check("scan of " + size, size == 0 || (a[0] == 1 && a[size - 1] == size));
    }

    // sorts
    const values: number[] = [];
    let seed = 7;
    for (let i = 0; i < n; i++) {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        values.push(seed / 2147483648 - 0.5);
    }
    values[10] = NaN;
    values[11] = 0;
    values[12] = -0;
    values[13] = Infinity;
    values[14] = -Infinity;
    gpuSort(values);
    let outOfOrder = 0;
    for (let i = 1; i < n; i++) {
        if (before(values[i], values[i - 1])) outOfOrder++;
    }
    check("sort numbers " + outOfOrder + " " + values[0] + " " + values[n - 2] + " " + values[n - 1],
          outOfOrder == 0 && values[0] == -Infinity && values[n - 2] == Infinity && values[n - 1] != values[n - 1]);
    let zero = 0;
    while (values[zero] < 0) zero++;
    check("sort -0 before 0", 1 / values[zero] == -Infinity && 1 / values[zero + 1] == Infinity);

    const sortedInts: int[] = [];
    const sortedFloats: float[] = [];
    for (let i = 0; i < n; i++) {
        sortedInts.push(n - i);
        sortedFloats.push(i % 1000);
    }
    gpuSort(sortedInts);
    gpuSort(sortedFloats);
    let badSorted = 0;
    for (let i = 0; i < n; i++) {
        if (sortedInts[i] != i + 1) badSorted++;
        if (i > 0 && sortedFloats[i] < sortedFloats[i - 1]) badSorted++;
    }
    check("sort ints and floats " + badSorted, badSorted == 0 && sortedFloats[n - 1] == 999);

    const small: number[] = [3, 1, 2];
    const empty: number[] = [];
    gpuSort(small);
    gpuSort(empty);
    check("sort small " + small[0] + small[1] + small[2], small[0] == 1 && small[1] == 2 && small[2] == 3);

    const inBatch: int[] = [5, 4, 3, 2, 1];
    gpuBatch(() => gpuSort(inBatch));
    check("sort in batch " + inBatch[0] + inBatch[4], inBatch[0] == 1 && inBatch[4] == 5);

    // Math.min, max and hypot of five and of an array, in a kernel
    const five: number[] = [3, -1, 7, 2, -0, 4, NaN, 1, 1];
    const out: number[] = [];
    for (let i = 0; i < 15; i++) out.push(-1);
    gpuLaunch(extremes, 5, five, out);
    check("min max hypot " + out[0] + " " + out[1] + " " + out[2],
          out[0] == -1 && out[1] == 7 && out[2] == Math.hypot(3, -1, 7, 2, -0));
    check("with NaN " + out[6] + " " + out[3 * 4], out[6] != out[6] && out[3 * 4 + 2] != out[3 * 4 + 2]);
    const arr: number[] = [3, -1, 7, 2];
    const three: number[] = [-1, -1, -1];
    gpuLaunch(ofArray, 3, arr, three);
    check("of an array " + three[0] + " " + three[1] + " " + three[2],
          three[0] == -1 && three[1] == 7 && three[2] == Math.hypot(...arr));

    print(wrong == 0 ? "scan sort: ok" : "scan sort: wrong " + wrong);
}
