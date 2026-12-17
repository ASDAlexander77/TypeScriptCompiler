// gpuWrite of a part (docs/gpu.md): gpuWrite(d, a, at[, from[, count]]) against the same copies of CPU arrays, between
// launches, for elements of several sizes (numbers, floats, ints, bytes, tuples), small parts and parts of many MB
// (the runtime copies those in pieces), inside a gpuBatch (of arrays the batch holds as well, #1726), right after a launch that is not waited for. Needs a GPU
// and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles one).
//
//   tslang --emit=exe gpu_array_write.ts -o gpu_array_write.exe     (with -mm=rc and -mm=own too)

@kernel
function addOne(i: int, a: number[]) {
    a[i] = a[i] + 1;
}

@kernel
function twice(i: int, a: float[]) {
    a[i] = a[i] * 2;
}

@kernel
function next(i: int, a: int[]) {
    a[i] = a[i] + 1;
}

@kernel
function flip(i: int, a: u8[]) {
    a[i] = 255 - a[i];
}

@kernel
function swapped(i: int, a: [number, int][]) {
    a[i][0] = a[i][0] + a[i][1];
}

let failed = 0;
function check(what: string, wrong: int) {
    if (wrong != 0) {
        failed++;
        print("WRONG", what, wrong);
    }
}

function numbers() {
    const n = 1000;
    const host: number[] = [];
    for (let i = 0; i < n; i++) host.push(i * 0.5);
    const d = gpuArray(host);
    for (let round = 0; round < 40; round++) {
        const source: number[] = [];
        for (let i = 0; i < 1 + round * 20; i++) source.push(round * 1000 + i);
        const from: int = (round * 7) % source.length, at: int = (round * 173) % n;
        let count: int = source.length - from;
        if (count > n - at) count = n - at;
        // (the launch before is not waited for by the program: the write waits)
        gpuLaunch(addOne, n, d);
        gpuWrite(d, source, at, from, count);
        for (let i = 0; i < n; i++) host[i] = host[i] + 1;
        for (let i = 0; i < count; i++) host[at + i] = source[from + i];
    }
    const few: number[] = [1, 2, 3, 4, 5];
    const place: number = 50;
    gpuWrite(d, few, place);
    gpuWrite(d, few, 100, 3);
    gpuWrite(d, few, n - 5);
    gpuWrite(d, few, n, 5);
    gpuWrite(d, few, 0, 0, 0);
    for (let i = 0; i < 5; i++) {
        host[50 + i] = few[i];
        host[n - 5 + i] = few[i];
    }
    host[100] = 4;
    host[101] = 5;
    const got = gpuRead(d);
    let wrong = 0;
    for (let i = 0; i < n; i++) if (got[i] != host[i]) wrong++;
    check("numbers", wrong);
}

function floats() {
    // 24 MB, a part of 16 MB at an odd place
    const n = 6000000, at = 1234567, from = 7, count = 4000000;
    const source: float[] = [];
    for (let i = 0; i < count + from; i++) source.push(i % 4096);
    const d = gpuArray<float>(n);
    gpuWrite(d, source, at, from, count);
    gpuLaunch(twice, n, d);
    const got = gpuRead(d);
    let wrong = 0;
    for (let i = 0; i < n; i++) {
        const wanted = i >= at && i < at + count ? ((i - at + from) % 4096) * 2 : 0;
        if (got[i] != wanted) wrong++;
    }
    check("floats", wrong);
}

function others() {
    const ints: int[] = [10, 20, 30, 40];
    const di = gpuArray<int>(9);
    gpuWrite(di, ints, 3, 1, 2);
    gpuLaunch(next, 9, di);
    const gi = gpuRead(di);
    check("ints", gi[2] == 1 && gi[3] == 21 && gi[4] == 31 && gi[5] == 1 ? 0 : 1);

    const bytes: u8[] = [1, 2, 3, 4, 5];
    const db = gpuArray<u8>(11);
    gpuWrite(db, bytes, 5, 2);
    gpuLaunch(flip, 11, db);
    const gb = gpuRead(db);
    check("bytes", gb[4] == 255 && gb[5] == 252 && gb[6] == 251 && gb[7] == 250 && gb[8] == 255 ? 0 : 1);

    const pairs: [number, int][] = [[1.5, 1], [2.5, 2], [3.5, 3]];
    const dp = gpuArray(pairs);
    gpuWrite(dp, pairs, 0, 1, 2);
    gpuLaunch(swapped, 3, dp);
    const gp = gpuRead(dp);
    check("tuples", gp[0][0] == 4.5 && gp[1][0] == 6.5 && gp[2][0] == 6.5 && gp[0][1] == 2 ? 0 : 1);
}

function batch() {
    const n = 64;
    const d = gpuArray<number>(n);
    const some: number[] = [100, 200, 300];
    gpuBatch(() => {
        gpuLaunch(addOne, n, d);
        gpuWrite(d, some, 10);
        gpuLaunch(addOne, n, d);
    });
    const got = gpuRead(d);
    check("batch", got[9] == 2 && got[10] == 101 && got[12] == 301 && got[13] == 2 ? 0 : 1);

    // arrays the batch holds (#1726): copied from and to as the launches before left them
    const a: number[] = [1, 2, 3, 4], b: number[] = [1, 2, 3, 4], nine: number[] = [9, 9, 9, 9];
    const whole = gpuArray<number>(4), part = gpuArray<number>(4), nines = gpuArray(nine);
    gpuBatch(() => {
        gpuLaunch(addOne, 4, a);
        gpuWrite(whole, a);
        gpuLaunch(addOne, 4, a);
        gpuWrite(part, a, 2, 1, 2);
        gpuLaunch(addOne, 4, a);
        const made = gpuArray(a);
        gpuLaunch(addOne, 4, made);
        check("gpuArray in a batch", gpuRead(made)[0] == 5 ? 0 : 1);
        gpuLaunch(addOne, 4, b);
        gpuRead(nines, b);
        gpuLaunch(addOne, 4, b);
    });
    const gw = gpuRead(whole), gp = gpuRead(part);
    check("gpuWrite in a batch", gw[0] == 2 && gw[3] == 5 && gp[1] == 0 && gp[2] == 4 && gp[3] == 5 ? 0 : 1);
    check("gpuRead in a batch", b[0] == 10 && b[3] == 10 && a[0] == 4 && a[3] == 7 ? 0 : 1);
}

function main() {
    numbers();
    floats();
    others();
    batch();
    print(failed == 0 ? "gpu array write: ok" : "FAILED");
    assert(failed == 0);
}
