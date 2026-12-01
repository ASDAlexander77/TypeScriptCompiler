// Every function of the GPU's Math library (gpumath/), in a number kernel: the default library's declarations, as the
// test compiles with --no-default-lib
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
function k(i: int, x: number[], y: number[]) {
    const v = x[i];
    y[i] = Math.sin(v) + Math.cos(v) + Math.tan(v) + Math.asin(v) + Math.acos(v) + Math.atan(v) + Math.atan2(v, 2) +
        Math.sinh(v) + Math.cosh(v) + Math.tanh(v) + Math.asinh(v) + Math.acosh(v) + Math.atanh(v) + Math.exp(v) +
        Math.expm1(v) + Math.log(v) + Math.log2(v) + Math.log10(v) + Math.log1p(v) + Math.pow(v, 2.5) + Math.cbrt(v);
}

function main() {
    const x: number[] = [0.5, 0.25];
    const y: number[] = [0, 0];
    gpuLaunch(k, 2, x, y);
}
