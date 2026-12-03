// A function only an arrow kernel and gpuMap's function call (no @kernel in the program) makes an array of a
// constant length: the GPU runs it too, as helper_array.ts's.
function spread(x: number): number {
    const t = new Array<number>(3);
    t[0] = x;
    t[1] = x * 2;
    t[2] = x * 3;
    return t[0] + t[1] + t[2];
}

function main() {
    const n = 1000;
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i);
    const out: number[] = [];
    out.length = n;
    gpuLaunch((i: int) => {
        out[i] = spread(a[i]);
    }, n);
    const mapped = gpuMap(a, (x) => spread(x) + 1);
    let bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != i * 6 || mapped[i] != i * 6 + 1) bad++;
    print(bad == 0 ? "arrow helper: ok" : "arrow helper: wrong " + bad);
}
