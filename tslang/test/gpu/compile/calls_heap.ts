// A function a kernel calls makes a string: the error names the way there and why (the CPU's heap).
function label(x: number): number {
    const s = "v" + x;
    return s.length;
}
@kernel
function k(i: int, a: number[], out: number[]) {
    out[i] = label(a[i]);
}
function main() {
    const a: number[] = [1, -1];
    const out: number[] = [0, 0];
    gpuLaunch(k, 2, a, out);
    print(out[0], out[1]);
}
