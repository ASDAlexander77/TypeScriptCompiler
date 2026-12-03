// Arrow functions as kernels (docs/gpu.md): `gpuLaunch((i: int) => { ... }, n)` with the variables it uses of the
// function it is written in (numbers, ints, floats, booleans, arrays, typed arrays, GpuArrays, class objects),
// gpuReduce, gpuMin and gpuMax of an arrow, a grid's (x, y) arrow, an arrow with arguments of its own, one with an
// expression body, one in a loop (a captured value changing between launches), and inside gpuBatch. Needs a GPU
// and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these). It
// prints:
//
//   arrows: ok
//
//   tslang --emit=exe gpu_arrows.ts -o gpu_arrows.exe     (or tslang --emit=jit gpu_arrows.ts)

class Body {
    x: number;
    v: number;
    constructor(x: number, v: number) {
        this.x = x;
        this.v = v;
    }
}

const gravity = 9.5;

function saxpy(n: int, scale: number, a: number[], b: number[]): number[] {
    const c: number[] = [];
    for (let i = 0; i < n; i++) c.push(0);
    gpuLaunch((i: int) => {
        c[i] = a[i] * scale + b[i];
    }, n);
    return c;
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 100000;
    const a: number[] = [];
    const b: number[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i);
        b.push(1);
    }

    // captures in a function of the program
    const c = saxpy(n, 2, a, b);
    check("saxpy " + c[0] + " " + c[n - 1], c[0] == 1 && c[n - 1] == 2 * (n - 1) + 1);

    // an expression body, an untyped index, an int and a boolean
    const ints: int[] = [];
    for (let i = 0; i < n; i++) ints.push(0);
    const offset: int = 7;
    const negate = true;
    gpuLaunch((i) => ints[i] = negate ? -(i + offset) : i + offset, n);
    check("expression body " + ints[0] + " " + ints[n - 1], ints[0] == -7 && ints[n - 1] == -(n - 1 + 7));

    // the program's variable and a float
    const f: float[] = [];
    for (let i = 0; i < 1000; i++) f.push(0);
    const half: float = 0.5;
    gpuLaunch((i: int) => {
        f[i] = half * i + gravity;
    }, 1000);
    check("float " + f[10], f[10] == 14.5);

    // gpuReduce, gpuMin, gpuMax of an arrow
    const dot = gpuReduce((i: int) => a[i] * b[i], n);
    check("reduce " + dot, dot == 4999950000);
    const least = gpuMin((i: int) => a[i] - 5, n);
    const most = gpuMax((i: int): number => a[i] * 2, n);
    check("min max " + least + " " + most, least == -5 && most == 2 * (n - 1));

    // a captured value changing between launches
    const acc: number[] = [0, 0, 0, 0];
    for (let step = 1; step <= 3; step++) {
        gpuLaunch((i: int) => {
            acc[i] = acc[i] + step;
        }, 4);
    }
    check("loop " + acc[0] + " " + acc[3], acc[0] == 6 && acc[3] == 6);

    // a grid
    const w = 64;
    const h = 32;
    const image: number[] = [];
    for (let i = 0; i < w * h; i++) image.push(0);
    gpuLaunch((x: int, y: int) => {
        image[y * w + x] = x + y * 1000;
    }, [w, h]);
    check("grid " + image[w * h - 1], image[5] == 5 && image[w * h - 1] == (w - 1) + (h - 1) * 1000);

    // an argument of its own as well as captures
    const out: number[] = [0, 0, 0];
    const k = 10;
    gpuLaunch((i: int, extra: number[]) => {
        out[i] = extra[i] + k;
    }, 3, [1, 2, 3]);
    check("argument " + out[2], out[0] == 11 && out[2] == 13);

    // a typed array, a GpuArray, class objects
    const typed = new Float32Array(16);
    gpuLaunch((i: int) => {
        typed[i] = i * 2;
    }, 16);
    check("typed array " + typed[15], typed[15] == 30);

    const onGpu = gpuArray<number>(8);
    gpuLaunch((i: int) => {
        onGpu[i] = i * i;
    }, 8);
    const back = gpuRead(onGpu);
    check("GpuArray " + back[7], back[7] == 49);
    gpuFree(onGpu);

    const bodies: Body[] = [new Body(0, 1), new Body(10, -1)];
    const dt = 0.5;
    gpuLaunch((i: int) => {
        bodies[i].x = bodies[i].x + bodies[i].v * dt;
    }, 2);
    check("objects " + bodies[0].x + " " + bodies[1].x, bodies[0].x == 0.5 && bodies[1].x == 9.5);

    // inside gpuBatch
    const twice: number[] = [1, 2, 3];
    gpuBatch(() => {
        gpuLaunch((i: int) => {
            twice[i] = twice[i] * 2;
        }, 3);
        gpuLaunch((i: int) => {
            twice[i] = twice[i] * 2;
        }, 3);
    });
    check("batch " + twice[2], twice[0] == 4 && twice[2] == 12);

    print(wrong == 0 ? "arrows: ok" : "arrows: wrong " + wrong);
}
