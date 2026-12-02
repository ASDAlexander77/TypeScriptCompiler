// a kernel called on the CPU writes past the end of the typed array's view it is given: it is not grown (it is
// elements of another's store, as a subarray's are), the program stops, saying so (docs/gpu.md). Run under the JIT,
// with no GPU: nothing is launched. The TypedArray here is laid out as the default library's is.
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

@kernel
function past(i: int, a: TypedArray<f32>) {
    a[i + 1] = 99;
}

function main() {
    const data: f32[] = [0, 1, 2, 3, 4];
    const middle = new TypedArray<f32>(data, 1, 2);
    past(0, middle);
    print("inside: data[2] =", data[2]);
    past(1, middle);
    print("not reached: data[3] =", data[3]);
}
