// A kernel reads a field that a test narrowed after a call: the CPU's check of that throws (#2678), which a GPU cannot:
// there it is a trap
type Shape = { size: number | null, kind: number | string };
function bump(a: number): number { return a > 3 ? a * 2 : a + 1; }
function clear(s: Shape, x: number) { if (x > 1) s.size = null; }

@kernel
function k(i: int, a: number[], n: number) {
    const s: Shape = { size: n, kind: 1 };
    if (s.size !== null) {
        const b = bump(n);
        clear(s, n - 2);
        a[i] = s.size + b;
    }
}

function main() {
    const d = gpuArray<number>(4);
    gpuLaunch(k, 4, d, 2);
    const r: number[] = [0, 0, 0, 0];
    gpuRead(d, r);
    assert(r[0] == 5 && r[3] == 5, "a narrowed field after a call");
    print("done.");
}
