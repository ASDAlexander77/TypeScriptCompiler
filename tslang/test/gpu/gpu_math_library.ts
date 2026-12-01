// The GPU's Math library (docs/gpu.md): every function it has, run on the GPU over a spread of arguments, in numbers
// and in floats, against the CPU's results (the C library's, which a kernel's CPU run calls). Prints the worst error
// of each in ulps (units in the last place) and stops if one is over 4. Needs a GPU and its driver, so it is not part
// of the test suite (test/gpu/CMakeLists.txt compiles kernels on Math).
//
//   tslang --emit=exe gpu_math_library.ts -o gpu_math_library.exe     (or tslang --emit=jit gpu_math_library.ts)

// which: the function; y is the second argument of atan2 and pow
function apply(which: int, x: number, y: number): number {
    switch (which) {
        case 0: return Math.sin(x);
        case 1: return Math.cos(x);
        case 2: return Math.tan(x);
        case 3: return Math.asin(x);
        case 4: return Math.acos(x);
        case 5: return Math.atan(x);
        case 6: return Math.atan2(y, x);
        case 7: return Math.sinh(x);
        case 8: return Math.cosh(x);
        case 9: return Math.tanh(x);
        case 10: return Math.asinh(x);
        case 11: return Math.acosh(x);
        case 12: return Math.atanh(x);
        case 13: return Math.exp(x);
        case 14: return Math.expm1(x);
        case 15: return Math.log(x);
        case 16: return Math.log2(x);
        case 17: return Math.log10(x);
        case 18: return Math.log1p(x);
        case 19: return Math.pow(x, y);
        default: return Math.cbrt(x);
    }
}

// the same, in floats: each result goes straight back to a float, so the GPU uses the float functions
function applyFloat(which: int, x: float, y: float): float {
    let r: float = 0;
    switch (which) {
        case 0: r = Math.sin(x); break;
        case 1: r = Math.cos(x); break;
        case 2: r = Math.tan(x); break;
        case 3: r = Math.asin(x); break;
        case 4: r = Math.acos(x); break;
        case 5: r = Math.atan(x); break;
        case 6: r = Math.atan2(y, x); break;
        case 7: r = Math.sinh(x); break;
        case 8: r = Math.cosh(x); break;
        case 9: r = Math.tanh(x); break;
        case 10: r = Math.asinh(x); break;
        case 11: r = Math.acosh(x); break;
        case 12: r = Math.atanh(x); break;
        case 13: r = Math.exp(x); break;
        case 14: r = Math.expm1(x); break;
        case 15: r = Math.log(x); break;
        case 16: r = Math.log2(x); break;
        case 17: r = Math.log10(x); break;
        case 18: r = Math.log1p(x); break;
        case 19: r = Math.pow(x, y); break;
        default: r = Math.cbrt(x); break;
    }
    return r;
}

@kernel
function numbers(i: int, which: int, x: number[], y: number[], out: number[]) {
    out[i] = apply(which, x[i], y[i]);
}

@kernel
function floats(i: int, which: int, x: float[], y: float[], out: float[]) {
    out[i] = applyFloat(which, x[i], y[i]);
}

const names = ["sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
               "exp", "expm1", "log", "log2", "log10", "log1p", "pow", "cbrt"];

let seed = 12345;
function random(): number {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
}

// an argument for the function: a range where it is defined and its results finite
function argument(which: int, k: int): number {
    const r = random();
    switch (which) {
        case 3: case 4: case 12: return r * 2 - 1;
        case 7: case 8: return r * 60 - 30;
        case 11: return 1 + r * (k % 2 == 0 ? 10 : 1000);
        case 13: return r * 160 - 80;
        case 14: return r * 80 - 40;
        case 15: case 16: case 17: case 18: return k % 2 == 0 ? r * 4 : Math.pow(10, r * 60 - 30);
        case 19: return r * 10;
        default: return k % 2 == 0 ? r * 20 - 10 : (r * 2 - 1) * Math.pow(10, k % 7);
    }
}

// how far got is from want, in units of want's last place: epsilon times the power of two at or below want, and
// at least the smallest step of the format (a subnormal's)
function ulps(got: number, want: number, epsilon: number, smallest: number): number {
    if (got == want || (got != got && want != want)) return 0;
    const scale = Math.abs(want) > 1e-300 ? Math.abs(want) : 1e-300;
    const normal = Math.pow(2, Math.floor(Math.log2(scale))) * epsilon;
    const place = normal > smallest ? normal : smallest;
    return Math.abs(got - want) / place;
}

function main() {
    const n = 100000;
    let worstOverall: number = 0;
    for (let which = 0; which < names.length; which++) {
        const x: number[] = [];
        const y: number[] = [];
        const out: number[] = [];
        const xf: float[] = [];
        const yf: float[] = [];
        const outF: float[] = [];
        for (let k = 0; k < n; k++) {
            const a = argument(which, k);
            const b = which == 19 ? random() * 40 - 20 : random() * 20 - 10;
            x.push(a);
            y.push(b);
            out.push(0);
            xf.push(a);
            yf.push(b);
            outF.push(0);
        }

        gpuLaunch(numbers, n, which, x, y, out);
        gpuLaunch(floats, n, which, xf, yf, outF);

        let worst: number = 0;
        let worstF: number = 0;
        for (let k = 0; k < n; k++) {
            const u = ulps(out[k], apply(which, x[k], y[k]), Math.pow(2, -52), Math.pow(2, -1074));
            if (u > worst) worst = u;
            // the float function against the double one rounded to a float
            const want: float = apply(which, xf[k], yf[k]);
            const uf = ulps(outF[k], want, Math.pow(2, -23), Math.pow(2, -149));
            if (uf > worstF) worstF = uf;
        }

        print(names[which], "number:", Math.round(worst * 100) / 100, "ulp  float:", Math.round(worstF * 100) / 100, "ulp");
        if (worst > worstOverall) worstOverall = worst;
        if (worstF > worstOverall) worstOverall = worstF;
    }

    assert(worstOverall <= 4, "an error over 4 ulps");
    print("math library: ok");
}
