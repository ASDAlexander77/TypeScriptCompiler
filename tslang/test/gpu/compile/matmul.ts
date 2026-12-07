// gpuMatMul (docs/gpu.md): c = a·b, a·bᵀ, aᵀ·b and c += a·b of floats, from plain arrays, a GpuArray and a typed
// array's view; kernels of their own per form, which call the generated kernels (gpumatmul.ll) with fused
// multiply-adds. Compiled only (test/gpu/CMakeLists.txt), with no default library: the TypedArray here is laid out as
// the default library's is (a shared store, first, count).
class TypedArray<T> {
    private store: Shared<T[]>;
    private first: int;
    private count: int;

    constructor(data: T[], first: int, count: int) {
        this.store = new Shared<T[]>(data);
        this.first = first;
        this.count = count;
    }

    public get length(): int {
        return this.count;
    }
}

function run(m: int, n: int, k: int) {
    const a: float[] = [];
    const b: float[] = [];
    const c: float[] = [];
    a.length = m * k;
    b.length = k * n;
    c.length = m * n;
    gpuMatMul(c, a, b, m, n, k);
    gpuMatMul(c, a, b, m, n, k, { transposeB: true });
    gpuMatMul(c, a, b, m, n, k, { transposeA: true, accumulate: true });
    gpuMatMul(c, a, b, m, n, k, { accumulate: true, transposeA: false });
    const g = gpuArray(a);
    gpuMatMul(c, g, b, m, n, k);
    const t = new TypedArray<f32>(c, 0, m * n);
    gpuMatMul(t, a, b, m, n, k);
}

function main() {
    run(65, 63, 129);
}
