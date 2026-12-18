// a class is made where its constructor can't be reached: an error (it was made, and its constructor not called, #1760)
class Single<T> {
    private constructor(readonly v: T) {
    }
}

function main() {
    const s = new Single<number>(1);
    print(s.v);
}
