// A function a kernel calls makes an array of a constant length (`new Array<number>(4)`): the same zeros as an
// array literal, so the GPU runs it too (gpu_helper_arrays.ts runs it).
function sumOfSquares(x: number): number {
    const t = new Array<number>(4);
    for (let j = 0; j < 4; j++) t[j] = x * j;
    let s: number = 0;
    for (let j = 0; j < 4; j++) s += t[j] * t[j];
    return s;
}

@kernel
function k(i: int, a: number[], out: number[]) {
    out[i] = sumOfSquares(a[i]);
}

function main() {
    const n = 1000;
    const a: number[] = [];
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i);
        out.push(0);
    }
    gpuLaunch(k, n, a, out);
    let bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != sumOfSquares(a[i])) bad++;
    print(bad == 0 ? "helper array: ok" : "helper array: wrong " + bad);
}
