// gpu_array.ts under -mm=own (docs/gpu.md's own section): the same GpuArrays, kernels and checks, written as own's
// code is - a field's GpuArray exchanged with destructuring, the global given an array of its own, not one a field owns.
//
// GpuArray (docs/gpu.md): arrays that live on the GPU across launches, with no copy at each one: made by
// gpuArray(), given to gpuLaunch / gpuReduce / an @gpu call where the kernel has an array, read back by gpuRead.
// The same results as the same kernels on the CPU. Kept in a global, a class's field, a closure, passed to and
// returned from functions, and inside gpuBatch beside plain arrays. Needs a GPU and its driver, so it is not part
// of the test suite (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe -mm=own gpu_array_own.ts -o gpu_array_own.exe
//   TSLANG_GPU_PROFILE=1 shows the launches copying nothing in or out

@kernel
function step(i: int, src: number[], dst: number[]) {
    dst[i] = src[i] * 0.5 + i;
}

@kernel
function scaleFloats(i: int, data: float[], by: float) {
    data[i] = data[i] * by;
}

@kernel
function square(i: int, a: number[]): number {
    return a[i] * a[i];
}

@kernel
function fill(x: int, y: int, w: int, out: number[]) {
    out[y * w + x] = x * 1000 + y;
}

@gpu
function addTo(i: int, from: number[], to: number[]) {
    to[i] = to[i] + from[i];
}

const n = 5000;
// a global one
let shared: GpuArray<number> | undefined;

class Simulation {
    constructor(public state: GpuArray<number>, public next: GpuArray<number>) {}

    run(steps: int) {
        for (let s = 0; s < steps; s++) {
            gpuLaunch(step, n, this.state, this.next);
            [this.state, this.next] = [this.next, this.state];
        }
    }
}

function upload(values: number[]): GpuArray<number> {
    return gpuArray(values);
}

function readBack(d: GpuArray<number>, length: int): number[] {
    const out: number[] = [];
    for (let i = 0; i < length; i++) out.push(0);
    gpuRead(d, out);
    return out;
}

function main() {
    const start: number[] = [];
    for (let i = 0; i < n; i++) start.push((i % 97) * 0.25);

    // the CPU's answer: 40 steps, ping-pong
    let a = start.slice();
    let b = start.slice();
    for (let s = 0; s < 40; s++) {
        for (let i = 0; i < n; i++) step(i, a, b);
        // two locals exchanged with a temp (a destructuring exchange of locals is refused today: #1455)
        const t = a;
        a = b;
        b = t;
    }

    // a class's fields, made by a function
    const sim = new Simulation(upload(start), gpuArray<number>(n));
    sim.run(40);
    const got = readBack(sim.state, n);
    let wrong = 0;
    for (let i = 0; i < n; i++) if (got[i] != a[i]) wrong++;
    print("class fields wrong =", wrong);
    assert(wrong == 0);

    // gpuReduce of one, a global
    // the global owns an array of its own: a field's is not given a second owner
    shared = upload(got);
    let sum: number = 0;
    for (let i = 0; i < n; i++) sum += a[i] * a[i];
    const gpuSum = gpuReduce(square, n, shared!);
    print("reduce:", Math.abs(gpuSum - sum) <= 1e-9 * sum);
    assert(Math.abs(gpuSum - sum) <= 1e-9 * sum);

    // a closure's, inside gpuBatch beside a plain array, through an @gpu call
    const extra: number[] = [];
    for (let i = 0; i < n; i++) extra.push(i);
    const total = gpuArray<number>(n);
    const addAll = () => {
        addTo(n, extra, total);
        addTo(n, extra, total);
    };
    gpuBatch(addAll);
    const totals: number[] = [];
    for (let i = 0; i < n; i++) totals.push(-1);
    gpuRead(total, totals);
    wrong = 0;
    for (let i = 0; i < n; i++) if (totals[i] != 2 * i) wrong++;
    print("closure in a batch wrong =", wrong);
    assert(wrong == 0);

    // gpuWrite: new values for the same one
    for (let i = 0; i < n; i++) totals[i] = 7;
    gpuWrite(total, totals);
    addTo(n, extra, total);
    gpuRead(total, totals);
    assert(totals[10] == 17 && totals[n - 1] == 7 + n - 1);

    // floats, and a grid
    const f: float[] = [1, 2, 3, 4];
    const df = gpuArray(f);
    gpuLaunch(scaleFloats, 4, df, <float>2.5);
    gpuLaunch(scaleFloats, 4, df, <float>2);
    gpuRead(df, f);
    print("floats:", f[0], f[3]);
    assert(f[0] == 5 && f[3] == 20);

    const w = 64;
    const h = 48;
    const image = gpuArray<number>(w * h);
    gpuLaunch(fill, [w, h], w, image);
    const pixels = readBack(image, w * h);
    assert(pixels[0] == 0 && pixels[w * h - 1] == (w - 1) * 1000 + h - 1 && pixels[w + 3] == 3001);

    gpuFree(sim.state);
    gpuFree(sim.next);
    gpuFree(total);
    gpuFree(df);
    gpuFree(image);
    print("gpu array: ok");
}
