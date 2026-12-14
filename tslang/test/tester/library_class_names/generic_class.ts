// a program's generic class named as one of the default library's (#1417): an error, not the library's class
class TypedArray<T> {
    constructor(public a: T[], public b: int, public c: int) {}
}

function main() {
    const t = new TypedArray<f32>([1, 2], 1, 2);
    print(t.b, t.c);
}
