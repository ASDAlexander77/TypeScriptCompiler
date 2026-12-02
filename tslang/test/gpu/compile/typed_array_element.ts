// a typed array of other elements than the kernel's array: an error (docs/gpu.md)
class TypedArray<T> {
    private store: Shared<T[]>;
    private first: int;
    private count: int;

    constructor(data: T[]) {
        this.store = new Shared<T[]>(data);
        this.first = 0;
        this.count = data.length;
    }
}

@kernel
function k(i: int, a: number[]) {
    a[i] = i;
}

function main() {
    const data: f32[] = [1];
    gpuLaunch(k, 1, new TypedArray<f32>(data));
}
