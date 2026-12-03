// Arrays a kernel does not write whole: each is copied in (no GPU_ARRAY_WRITES_ALL, 0x400000: 4194312 with the
// elements' 8 bytes), as the elements it leaves keep their values. write_only.ts has the ones that are.
@kernel
function some(i: int, a: number[], out: number[]) {
    if (a[i] > 0) {
        out[i] = a[i];
    }
}

@kernel
function shifted(i: int, a: number[], out: number[]) {
    if (i + 1 < out.length) {
        out[i + 1] = a[i];
    }
}

@kernel
function accumulate(i: int, a: number[], out: number[]) {
    out[i] += a[i];
}

@kernel
function early(i: int, a: number[], out: number[]) {
    if (a[i] < 0) {
        return;
    }
    out[i] = a[i];
}

@kernel
function looped(i: int, a: number[], out: number[]) {
    for (let j = 0; j < a[i]; j++) {
        out[i] = j;
    }
}

// a grid's index the other way round, and one whose width is not a parameter
@kernel
function columns(x: int, y: int, w: int, out: number[]) {
    out[x * w + y] = x + y;
}

@kernel
function fixed(x: int, y: int, out: number[]) {
    out[y * 3 + x] = x + y;
}

function main() {
    const a: number[] = [1, -2, 3];
    const out: number[] = [0, 0, 0];
    gpuLaunch(some, 3, a, out);
    gpuLaunch(shifted, 3, a, out);
    gpuLaunch(accumulate, 3, a, out);
    gpuLaunch(early, 3, a, out);
    gpuLaunch(looped, 3, a, out);
    gpuLaunch(columns, [3, 1], 3, out);
    gpuLaunch(fixed, [3, 1], out);
}
