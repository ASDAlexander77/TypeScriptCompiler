// the default library's declarations of the Math functions used here: the test compiles with --no-default-lib
declare namespace Math {
    function sqrt(x: number): number;
    function abs(x: number): number;
    function floor(x: number): number;
    function ceil(x: number): number;
    function trunc(x: number): number;
    function round(x: number): number;
    function sign(x: number): number;
    function fround(x: number): number;
}

@kernel
function k(i: int, x: number[], y: number[]) {
    const v = x[i];
    y[i] = Math.sqrt(Math.abs(v)) + Math.floor(v) + Math.ceil(v) + Math.trunc(v) + Math.round(v) + Math.sign(v) + Math.fround(v);
}

function main() {
    const x: number[] = [1.5, -2.5];
    const y: number[] = [0, 0];
    gpuLaunch(k, 2, x, y);
}
