// A kernel reads the program's variables (docs/gpu.md): a number, an integer, a float, a boolean, an i64, each as
// it is at the launch. Checked: two numbers apart (their order), a variable changed between launches that do not
// wait (GpuArray, gpuBatch: each launch its own value), a helper and a method that read one, gpuReduce, gpuMin, a
// grid, a kernel of its own block, a barrier kernel, one that calls Math.random too, and the kernel on the CPU.
// Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on
// these). It prints:
//
//   variables: ok
//
//   tslang --emit=exe gpu_variables.ts -o gpu_variables.exe     (or tslang --emit=jit gpu_variables.ts)

let scale = 2.5;
let offset = 100;
let count: int = 3;
let on = true;
let half: float = 0.5;
let big: i64 = 5000000000;
const limit = 7;

@kernel
function all(i: int, a: number[]) {
    a[i] = i * scale + offset + count + (on ? 1000 : 0) + half + limit;
}

@kernel
function large(i: int, a: number[]) {
    a[i] = big + i;
}

function scaled(x: number): number {
    return x * scale;
}

@kernel
function viaHelper(i: int, a: number[]) {
    a[i] = scaled(i);
}

class Shifter {
    x: number = 0;

    shift() {
        this.x = this.x + offset;
    }
}

@kernel
function viaMethod(i: int, s: Shifter[]) {
    s[i].shift();
}

@kernel
function times(i: int): number {
    return i * scale;
}

@kernel
function grid(x: int, y: int, w: int, a: number[]) {
    a[y * w + x] = x * scale + y * offset;
}

@kernel({ block: 64 })
function blocked(i: int, a: number[]) {
    a[i] = i + offset;
}

@kernel
function blockSum(i: int, a: number[], sums: number[]) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    tile[t] = a[i] * scale;
    gpuBarrier();
    if (t == 0) {
        let sum: number = 0;
        for (let j = 0; j < 256; j++) sum += tile[j];
        sums[gpuBlockIndex()] = sum;
    }
}

@kernel
function noisy(i: int, a: number[]) {
    a[i] = offset + Math.random();
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 1000;
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(-1);

    gpuLaunch(all, n, a);
    let bad = 0;
    for (let i = 0; i < n; i++) {
        if (a[i] != i * 2.5 + 100 + 3 + 1000 + 0.5 + 7) bad++;
    }
    check("all " + bad + " " + a[1], bad == 0);

    // changed, the next launch sees the new values (the order of scale and offset: a swap would show here)
    scale = 3;
    offset = -1;
    on = false;
    gpuLaunch(all, n, a);
    bad = 0;
    for (let i = 0; i < n; i++) {
        if (a[i] != i * 3 - 1 + 3 + 0 + 0.5 + 7) bad++;
    }
    check("changed " + bad + " " + a[1], bad == 0);

    gpuLaunch(large, n, a);
    check("i64 " + a[2], a[2] == 5000000002);

    gpuLaunch(viaHelper, n, a);
    check("helper " + a[10], a[10] == 30);

    const shifters: Shifter[] = [];
    for (let i = 0; i < 10; i++) shifters.push(new Shifter());
    offset = 4;
    gpuLaunch(viaMethod, 10, shifters);
    check("method " + shifters[9].x, shifters[9].x == 4);

    // gpuReduce and gpuMin: 3 * (0 + 1 + ... + 999)
    check("reduce " + gpuReduce(times, n), gpuReduce(times, n) == 3 * 499500);
    scale = -2;
    check("min " + gpuMin(times, n), gpuMin(times, n) == -1998);

    const w = 50;
    const g: number[] = [];
    for (let i = 0; i < w * w; i++) g.push(-1);
    gpuLaunch(grid, [w, w], w, g);
    check("grid " + g[w * w - 1], g[w * w - 1] == 49 * -2 + 49 * 4);

    gpuLaunch(blocked, n, a);
    check("block " + a[999], a[999] == 1003);

    const ones: number[] = [];
    for (let i = 0; i < 512; i++) ones.push(1);
    const sums: number[] = [0, 0];
    gpuLaunch(blockSum, 512, ones, sums);
    check("barrier " + sums[0] + " " + sums[1], sums[0] == -512 && sums[1] == -512);

    gpuLaunch(noisy, n, a);
    check("random " + a[0], a[0] >= 4 && a[0] < 5 && a[0] != a[1]);

    // launches that do not wait: each takes its value at the launch
    const d = gpuArray<number>(n);
    offset = 10;
    gpuLaunch(blocked, n, d);
    const first = gpuRead(d);
    offset = 20;
    gpuLaunch(blocked, n, d);
    offset = 30;
    const second = gpuRead(d);
    gpuFree(d);
    check("async " + first[0] + " " + second[0], first[0] == 10 && second[0] == 20);

    const e: number[] = [];
    const f: number[] = [];
    for (let i = 0; i < n; i++) {
        e.push(-1);
        f.push(-1);
    }
    gpuBatch(() => {
        offset = 1;
        gpuLaunch(blocked, n, e);
        offset = 2;
        gpuLaunch(blocked, n, f);
    });
    check("batch " + e[0] + " " + f[0], e[0] == 1 && f[0] == 2);

    // the kernel on the CPU reads the variable itself
    const c: number[] = [-1];
    offset = 5;
    blocked(0, c);
    check("cpu " + c[0], c[0] == 5);

    print(wrong == 0 ? "variables: ok" : "variables: wrong " + wrong);
}
