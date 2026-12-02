// Typed arrays as kernel arguments (docs/gpu.md): a kernel's `Float32Array` is a float[] in it, and a launch, an
// @gpu call and a call on the CPU give it the typed array's view. Compiled only (test/gpu/CMakeLists.txt), with no
// default library: the TypedArray here is laid out as the default library's is (a shared store, first, count).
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

type Float32Array = TypedArray<f32>;

@kernel
function scale(i: int, x: Float32Array, by: float) {
    x[i] = x[i] * by;
}

@kernel
function addTo(i: int, from: float[], to: Float32Array) {
    to[i] = to[i] + from[i];
}

@gpu
function twice(i: int, x: Float32Array) {
    x[i] = x[i] * 2;
}

function main() {
    const data: float[] = [1, 2, 3, 4];
    const x = new TypedArray<f32>(data, 1, 2);
    gpuLaunch(scale, 2, x, 3);
    gpuLaunch(addTo, 2, x, x);
    twice(2, x);
    scale(0, x, 5);
    print(data[1]);
}
