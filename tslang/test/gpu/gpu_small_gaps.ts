// `instanceof`, print of literal texts, and arrays of a constant length in kernels (docs/gpu.md): `s instanceof
// Square` of objects the launch gives and of objects the kernel makes, a subclass's object asked for its base, `==`
// of strings of literal texts, `print(i > 0 ? "yes" : "no")` in a kernel and in a function it calls, `[0, 0, 0, 0]`
// and `new Array<number>(16)` on a thread's stack (a window sorted per thread). Checked against the same code on the
// CPU. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on
// these). It prints two lines from the GPU, the same two from the CPU, then:
//
//   small gaps: ok
//
//   tslang --emit=exe gpu_small_gaps.ts -o gpu_small_gaps.exe     (or tslang --emit=jit gpu_small_gaps.ts)

class Shape {
    area(): number {
        return 0;
    }
}

class Square extends Shape {
    constructor(public side: number) {
        super();
    }
    area(): number {
        return this.side * this.side;
    }
}

class Circle extends Shape {
    constructor(public r: number) {
        super();
    }
    area(): number {
        return 3 * this.r * this.r;
    }
}

class Disc extends Circle {}

function shapeOf(i: int): Shape {
    return i % 3 == 0 ? new Square(i) : i % 3 == 1 ? new Circle(i) : new Shape();
}

function kindOf(s: Shape): int {
    return s instanceof Square ? 1 : s instanceof Disc ? 3 : s instanceof Circle ? 2 : 0;
}

@kernel
function kinds(i: int, shapes: Shape[], out: number[]) {
    const made = shapeOf(i);
    out[i] = kindOf(shapes[i]) * 10 + kindOf(made) + (shapes[i] instanceof Shape ? 100 : 0);
}

type State = "idle" | "busy" | "done";

function stateOf(i: int): State {
    return i % 3 == 0 ? "idle" : i % 3 == 1 ? "busy" : "done";
}

function report(i: int, state: State) {
    if (i == 4) print("thread", i, "is", state);
}

@kernel
function states(i: int, out: number[]) {
    const state = stateOf(i);
    report(i, state);
    if (i == 5) print("thread", i, i > 3 ? "late" : "early");
    out[i] = state == "busy" ? 1 : state == "done" ? 2 : 0;
}

// the median of the 9 values around i, sorted in an array of the thread's own
@kernel
function medians(i: int, xs: number[], out: number[]) {
    const window = new Array<number>(9);
    for (let k = 0; k < 9; k++) {
        const j = i + k - 4;
        window[k] = j < 0 ? xs[0] : j >= xs.length ? xs[xs.length - 1] : xs[j];
    }
    for (let a = 1; a < 9; a++) {
        const v = window[a];
        let b = a - 1;
        while (b >= 0 && window[b] > v) {
            window[b + 1] = window[b];
            b--;
        }
        window[b + 1] = v;
    }
    out[i] = window[4];
}

@kernel
function locals(i: int, out: number[]) {
    const weights = [1, 2, 3, 4];
    const seen: boolean[] = new Array(8);
    const counts = new Array<int>(4).fill(1);
    seen[i % 8] = true;
    counts[i % 4] += i;
    let sum = 0;
    for (let k = 0; k < weights.length; k++) sum += weights[k] * counts[k];
    let marked = 0;
    for (let k = 0; k < 8; k++) if (seen[k]) marked++;
    out[i] = sum * 10 + marked + (i == 0 ? 0 : 0);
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
    const xs: number[] = [];
    const shapes: Shape[] = [];
    for (let i = 0; i < n; i++) {
        xs.push((i * 7919) % 1000);
        shapes.push(i % 4 == 0 ? new Square(1) : i % 4 == 1 ? new Circle(1) : i % 4 == 2 ? new Disc(1) : new Shape());
    }

    for (const name of ["kinds", "states", "medians", "locals"]) {
        const gpu: number[] = [];
        const cpu: number[] = [];
        for (let i = 0; i < n; i++) {
            gpu.push(-1);
            cpu.push(-1);
        }
        if (name == "kinds") {
            gpuLaunch(kinds, n, shapes, gpu);
            for (let i = 0; i < n; i++) kinds(i, shapes, cpu);
        } else if (name == "states") {
            gpuLaunch(states, 8, gpu);
            for (let i = 0; i < 8; i++) states(i, cpu);
        } else if (name == "medians") {
            gpuLaunch(medians, n, xs, gpu);
            for (let i = 0; i < n; i++) medians(i, xs, cpu);
        } else {
            gpuLaunch(locals, n, gpu);
            for (let i = 0; i < n; i++) locals(i, cpu);
        }
        let bad = 0;
        for (let i = 0; i < n; i++) if (gpu[i] != cpu[i]) bad++;
        check(name + " " + bad + " " + gpu[7] + " " + cpu[7], bad == 0);
    }

    print(wrong == 0 ? "small gaps: ok" : "small gaps: wrong " + wrong);
}
