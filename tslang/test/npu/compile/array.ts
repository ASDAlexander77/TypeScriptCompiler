// NpuArray: made from an array and of zeros, given to each kind of NPU call, written, read and freed
function zeros(n: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) a.push(<f16>0);
    return a;
}

function main() {
    const host = zeros(4);
    const d = npuArray(host);
    const z = npuArray(4);
    npuRun(z, (x, y) => x * y + 1, [d, 4], [host, 4]);
    npuMatMul(host, d, z, 2, 2, 2);
    let maybe: NpuArray | undefined = d;
    if (maybe) npuWrite(maybe, host);
    let none: NpuArray | null = null;
    if (none) npuRead(none, host);
    npuRead(z, host);
    print(npuRead(d).length, d.length, !maybe);
    npuFree(d);
}
