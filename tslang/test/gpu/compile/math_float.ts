// The GPU's Math library in a float kernel: each result goes straight back to a float, so the float functions run
// and the kernel has no 64-bit floats (the test fails on any .f64 in the PTX)
declare namespace Math {
    function sin(x: number): number;
    function cos(x: number): number;
    function tan(x: number): number;
    function asin(x: number): number;
    function acos(x: number): number;
    function atan(x: number): number;
    function atan2(y: number, x: number): number;
    function sinh(x: number): number;
    function cosh(x: number): number;
    function tanh(x: number): number;
    function asinh(x: number): number;
    function acosh(x: number): number;
    function atanh(x: number): number;
    function exp(x: number): number;
    function expm1(x: number): number;
    function log(x: number): number;
    function log2(x: number): number;
    function log10(x: number): number;
    function log1p(x: number): number;
    function pow(x: number, y: number): number;
    function cbrt(x: number): number;
}

@kernel
function k(i: int, x: float[], y: float[]) {
    const v: float = x[i];
    const sin: float = Math.sin(v);
    const cos: float = Math.cos(v);
    const tan: float = Math.tan(v);
    const asin: float = Math.asin(v);
    const acos: float = Math.acos(v);
    const atan: float = Math.atan(v);
    const sinh: float = Math.sinh(v);
    const cosh: float = Math.cosh(v);
    const tanh: float = Math.tanh(v);
    const asinh: float = Math.asinh(v);
    const acosh: float = Math.acosh(v);
    const atanh: float = Math.atanh(v);
    const exp: float = Math.exp(v);
    const expm1: float = Math.expm1(v);
    const log: float = Math.log(v);
    const log2: float = Math.log2(v);
    const log10: float = Math.log10(v);
    const log1p: float = Math.log1p(v);
    const cbrt: float = Math.cbrt(v);
    const atan2: float = Math.atan2(v, x[1]);
    const pow: float = Math.pow(v, 2);
    y[i] = sin + cos + tan + asin + acos + atan + sinh + cosh + tanh + asinh + acosh + atanh + exp + expm1 + log + log2 +
        log10 + log1p + cbrt + atan2 + pow;
}

function main() {
    const x: float[] = [0.5, 0.25];
    const y: float[] = [0, 0];
    gpuLaunch(k, 2, x, y);
}
