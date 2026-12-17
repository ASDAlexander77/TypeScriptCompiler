// an optional GpuArray as a condition: whether there is one (#1658)
@kernel
function twice(i: int, a: number[]) {
    a[i] = a[i] * 2;
}

function main() {
    let g: GpuArray<number> | undefined;
    print(g ? "has" : "none");
    g = gpuArray([1.0, 2.0]);
    if (g) {
        gpuLaunch(twice, 2, g);
        print(gpuRead(g)[1], !g);
        gpuFree(g);
    }

    let h: GpuArray<number> | null = null;
    print(!h);
    h = gpuArray([3.0]);
    if (h) print(gpuRead(h)[0]);
}
