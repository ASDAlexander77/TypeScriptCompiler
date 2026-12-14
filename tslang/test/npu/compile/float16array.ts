// npuRun and npuMatMul take Float16Arrays as they take f16[]s: each passed as its view, an f16[] of its own elements.
// Compiled only (test/npu/CMakeLists.txt), with no default library: the two classes here are laid out as the default
// library's are (and have the length the calls' checks read).
class TypedArray<T> {
    private store: Shared<T[]>;
    private first: int;
    private count: int;

    constructor(data: T[], first: int, count: int) {
        this.store = new Shared<T[]>(data);
        this.first = first;
        this.count = count;
    }

    get length(): int {
        return this.count;
    }
}

class ConvertingTypedArray<S> {
    private elements: TypedArray<S>;

    constructor(data: S[]) {
        this.elements = new TypedArray<S>(data, 0, data.length);
    }

    get length(): int {
        return this.elements.length;
    }
}

type Float16Array = ConvertingTypedArray<u16>;

function main() {
    const store: u16[] = [0, 0, 0, 0, 0, 0];
    const x = new ConvertingTypedArray<u16>(store);
    const w = new ConvertingTypedArray<u16>(store);
    const y: Float16Array = new ConvertingTypedArray<u16>(store);
    npuRun(y, (x, w) => npuRelu(npuMatMul(x, w)), [x, 2, 3], [w, 3, 2]);
    npuMatMul(y, x, w, 2, 2, 3);
}
