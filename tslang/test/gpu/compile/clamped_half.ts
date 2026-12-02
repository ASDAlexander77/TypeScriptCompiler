// Uint8ClampedArray and Float16Array as kernel arguments (docs/gpu.md), for every GPU: a Uint8ClampedArray is a u8[]
// in a kernel whose writes call the clamp (`=`, `+=`, `++`), a Float16Array an f16[] (a view of its u16 store,
// 2 | 0x80000 in the launch), and `f16 * 2` an f16 multiply. Compiled only (test/gpu/CMakeLists.txt), with no
// default library: the two classes here are laid out as the default library's are.
class TypedArray<T> {
    private store: Shared<T[]>;
    private first: int;
    private count: int;

    constructor(data: T[], first: int, count: int) {
        this.store = new Shared<T[]>(data);
        this.first = first;
        this.count = count;
    }
}

class ConvertingTypedArray<S> {
    private elements: TypedArray<S>;

    constructor(data: S[]) {
        this.elements = new TypedArray<S>(data, 0, data.length);
    }
}

type Uint8ClampedArray = ConvertingTypedArray<u8>;
type Float16Array = ConvertingTypedArray<u16>;

@kernel
function brighten(i: int, px: Uint8ClampedArray, by: number) {
    px[i] = px[i] * by;
    px[i] += 10;
    px[i]++;
}

@kernel
function half(i: int, h: Float16Array) {
    h[i] = h[i] * 2 + 0.5;
}

function main() {
    const bytes: u8[] = [1, 2, 3];
    const px = new ConvertingTypedArray<u8>(bytes);
    gpuLaunch(brighten, 3, px, 1.5);
    const bits: u16[] = [0, 15360];
    const h = new ConvertingTypedArray<u16>(bits);
    gpuLaunch(half, 2, h);
}
