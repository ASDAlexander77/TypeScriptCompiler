// Calling an @npu function launches it on the NPU (docs/npu.md): scale(n, x, out, k) is npuLaunch(scale, n, x, out, k).
// Checked against loops on the CPU, on values an f16 holds exactly. Needs an NPU: run by hand (test/npu/CMakeLists.txt
// compiles such calls only). It prints `npu call: ok`.
//
//   tslang --emit=exe npu_call.ts -o npu_call.exe     (or tslang --emit=jit npu_call.ts; any -mm)

function run(n: int, x: f16[], out: f16[]) {
    // a launch written as a call, before scale is defined
    scale(n, x, out, 1.5);

    let wrong = 0;
    for (let i = 0; i < n; i++) if (out[i] != (i % 100) * 1.5) wrong++;
    print("scale wrong =", wrong);
    assert(wrong == 0);
}

@npu
function scale(i: int, x: f16[], out: f16[], k: number) {
    out[i] = x[i] * k;
}

// a branch, and an array read and written
@npu
function capped(i: int, x: f16[]) {
    if (x[i] > 100) {
        x[i] = 100;
    }
}

// a neighbour
@npu
function steps(i: int, x: f16[], out: Float16Array) {
    out[i] = i > 0 ? x[i] - x[i - 1] : 0;
}

function main() {
    const n: int = 10000;
    const x: f16[] = [];
    const out: f16[] = [];
    for (let i = 0; i < n; i++) {
        x.push(<f16>(i % 100));
        out.push(0);
    }

    run(n, x, out);

    // calls one after another: the first two are one group, and the one reading a neighbour
    // runs after it, each reading what the one before wrote
    const d = new Float16Array(n);
    scale(n, x, out, 2);
    capped(n, out);
    steps(n, out, d);

    let wrong = 0;
    for (let i = 0; i < n; i++) {
        const at = Math.min((i % 100) * 2, 100);
        const before = i > 0 ? Math.min(((i - 1) % 100) * 2, 100) : 0;
        if (out[i] != at || d[i] != at - before) wrong++;
    }
    print("group wrong =", wrong);
    assert(wrong == 0);

    // fewer elements than the array has: the rest kept
    scale(10, x, out, 0);
    assert(out[9] == 0 && out[10] == 20);

    // npuLaunch takes an @npu function as it is
    npuLaunch(scale, 4, x, out, 3);
    assert(out[3] == 9);

    print("npu call: ok");
}
