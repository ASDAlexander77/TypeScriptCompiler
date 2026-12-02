// Calling a @gpu function launches it (docs/gpu.md): add(n, a, b, c) is gpuLaunch(add, n, a, b, c), and
// blur([w, h], ...) a grid. A @gpu function called from a kernel is a plain call there. Checked against loops on the
// CPU. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles it).
//
//   tslang --emit=exe gpu_call.ts -o gpu_call.exe     (or tslang --emit=jit gpu_call.ts)

function run() {
    const n = 100000;
    const a: number[] = [];
    const b: number[] = [];
    const c: number[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i);
        b.push(2 * i);
        c.push(0);
    }

    // a launch written as a call, before add is defined
    add(n, a, b, c);

    let wrong = 0;
    for (let i = 0; i < n; i++) if (c[i] != 3 * i) wrong++;
    print("add wrong =", wrong);
    assert(wrong == 0);
}

@gpu
function add(i: int, a: number[], b: number[], c: number[]) {
    c[i] = a[i] + b[i];
}

// a helper the kernel calls: a @gpu function called from a kernel is a plain call
@gpu
function twice(i: int, v: number): number {
    return v * 2;
}

@gpu
function scale(x: int, y: int, m: number[], w: int) {
    m[y * w + x] = twice(0, m[y * w + x]) + y;
}

function main() {
    run();

    const w = 300;
    const h = 20;
    const m: number[] = [];
    for (let i = 0; i < w * h; i++) m.push(i % 7);

    // a grid
    scale([w, h], m, w);

    let wrong = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x] != ((y * w + x) % 7) * 2 + y) wrong++;
    print("grid wrong =", wrong);
    assert(wrong == 0);

    // gpuLaunch still takes a @gpu function as it is
    const one: number[] = [0];
    gpuLaunch(add, 1, [5] as number[], [6] as number[], one);
    assert(one[0] == 11);

    print("call: ok");
}
