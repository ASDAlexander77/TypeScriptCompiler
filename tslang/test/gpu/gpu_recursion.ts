// Functions that call themselves in kernels (docs/gpu.md, "Recursion"): one that makes objects, two that call each
// other, Math.random and the program's variable through one, a depth counted from a constant (the copies end by
// themselves), and numbers alone (the GPU's own calls). Each gives what the CPU gives. Needs a GPU and its driver,
// so it is not part of the test suite (test/gpu/compile/recursive_*.ts compile these). It prints:
//
//   recursion: ok
//
//   tslang --emit=exe gpu_recursion.ts -o gpu_recursion.exe     (or tslang --emit=jit gpu_recursion.ts)

class Box {
    constructor(public value: number) {}
}

// objects, as deep as the thread's index says
function deep(n: int): Box {
    return n <= 0 ? new Box(0.5) : new Box(deep(n - 1).value * 2 + 1);
}

// two that call each other
function even(n: int): Box {
    return n == 0 ? new Box(1) : odd(n - 1);
}

function odd(n: int): Box {
    return n == 0 ? new Box(0) : even(n - 1);
}

// a depth counted from a constant, as a ray tracer's bounces
const maxDepth = 5;

function bounce(v: Box, depth: int): Box {
    const here = new Box(v.value * 0.5 + depth);
    return depth >= maxDepth ? here : new Box(here.value + bounce(here, depth + 1).value * 0.25);
}

let step = 3;

function walk(n: int): number {
    return n <= 0 ? step : walk(n - 1) + 1;
}

function draw(n: int): number {
    return n <= 0 ? Math.random() : draw(n - 1);
}

// numbers alone
function fib(n: int): int {
    return n < 2 ? n : fib(n - 1) + fib(n - 2);
}

@kernel
function objects(i: int, out: number[]) {
    out[i] = deep(i % 12).value + even(i % 9).value * 100 + bounce(new Box(i), 0).value;
}

@kernel
function others(i: int, out: number[], drawn: number[]) {
    out[i] = walk(i % 7) + fib(i % 16);
    drawn[i] = draw(i % 4);
}

function main() {
    const n = 4096;
    let bad = 0;

    const out: number[] = [];
    out.length = n;
    gpuLaunch(objects, n, out);
    for (let i = 0; i < n; i++) {
        if (out[i] != deep(i % 12).value + even(i % 9).value * 100 + bounce(new Box(i), 0).value) bad++;
    }

    const counts: number[] = [];
    counts.length = n;
    const drawn: number[] = [];
    drawn.length = n;
    gpuLaunch(others, n, counts, drawn);
    let distinct = 0;
    for (let i = 0; i < n; i++) {
        if (counts[i] != walk(i % 7) + fib(i % 16)) bad++;
        if (!(drawn[i] >= 0 && drawn[i] < 1)) bad++;
        if (i > 0 && drawn[i] != drawn[0]) distinct++;
    }
    if (distinct == 0) bad++;

    // an arrow kernel, the variable changed since
    step = 10;
    const again: number[] = [];
    again.length = 64;
    gpuLaunch((i: int) => {
        again[i] = walk(i % 3) + deep(i % 5).value;
    }, 64);
    for (let i = 0; i < 64; i++) if (again[i] != walk(i % 3) + deep(i % 5).value) bad++;

    print(bad == 0 ? "recursion: ok" : "recursion: wrong " + bad);
}
