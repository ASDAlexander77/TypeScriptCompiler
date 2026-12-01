// gpuLaunch copies back only the arrays a kernel may write (docs/gpu.md): a written one must come back
// whichever way the kernel writes it (directly, conditionally, through a helper), and a read one is left as it
// was. Not in ctest: CI has no GPU.
function put(a: number[], i: int, v: number) {
    a[i] = v;
}

@kernel
function shuffle(i: int, src: number[], direct: number[], sometimes: number[], viaHelper: number[]) {
    direct[i] = src[i] * 2;
    if (i % 3 == 0) sometimes[i] = src[i] + 1;
    put(viaHelper, i, src[i] - 1);
}

function main() {
    const n = 3000;
    const src: number[] = []; const direct: number[] = []; const sometimes: number[] = []; const viaHelper: number[] = [];
    for (let i = 0; i < n; i++) { src.push(i); direct.push(-1); sometimes.push(-1); viaHelper.push(-1); }
    gpuLaunch(shuffle, n, src, direct, sometimes, viaHelper);
    let wrong = 0;
    for (let i = 0; i < n; i++) {
        if (src[i] != i) wrong++;
        if (direct[i] != 2 * i) wrong++;
        if (sometimes[i] != (i % 3 == 0 ? i + 1 : -1)) wrong++;
        if (viaHelper[i] != i - 1) wrong++;
    }
    print("wrong =", wrong);
    assert(wrong == 0);
}
