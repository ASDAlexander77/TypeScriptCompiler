// JavaScript's Atomics do not take a Uint8ClampedArray, nor does a kernel's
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

class ConvertingTypedArray<S> {
    private elements: TypedArray<S>;

    constructor(data: S[]) {
        this.elements = new TypedArray<S>(data);
    }
}

type Uint8ClampedArray = ConvertingTypedArray<u8>;

@kernel
function k(i: int, px: Uint8ClampedArray) {
    Atomics.add(px, i, 1);
}

function main() {
    const bytes: u8[] = [1];
    gpuLaunch(k, 1, new ConvertingTypedArray<u8>(bytes));
}
